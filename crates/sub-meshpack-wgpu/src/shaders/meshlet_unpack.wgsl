// Portable WebGPU compute shader for SubMeshPack Tier 2 GPU Meshlets.
//
// Strictly compatible with baseline WebGPU (`naga::valid::Capabilities::empty()`):
// - zero shader extensions (no f16, no u16 storage buffers, no subgroups, no mesh shaders)
// - pure coalesced u32 word loads
// - 1 workgroup (`@workgroup_size(64, 1, 1)`) = 1 meshlet (<= 64 verts, <= 126 tris)
// - self-contained GPU frustum + normal-cone backface culling before decompression
// - crack-free global-grid position reconstruction + optional 10-bit octahedral normals
// - atomic compaction into `DrawIndexedIndirectArgs` + flat `dst_indices`

struct MeshletDesc {
    bound_sphere: vec4<f32>,
    normal_cone: vec4<f32>,
    base_qpos_x: u32,
    base_qpos_y: u32,
    base_qpos_z: u32,
    packed_meta: u32,
    payload_word_off: u32,
    vertex_out_off: u32,
    index_out_off: u32,
    payload_words: u32,
};

struct MeshletCullParams {
    frustum_planes: array<vec4<f32>, 6>,
    camera_pos: vec4<f32>,
    view_dir: vec4<f32>,
    grid_min: vec4<f32>,
    grid_step: vec4<f32>,
    meshlet_count: u32,
    has_normals: u32,
    vertex_stride_u32: u32,
    dispatch_row_stride: u32,
    cull_flags: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

struct DrawIndexedIndirectArgs {
    index_count: atomic<u32>,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

@group(0) @binding(0) var<uniform> params: MeshletCullParams;
@group(0) @binding(1) var<storage, read> meshlets: array<MeshletDesc>;
@group(0) @binding(2) var<storage, read> payload: array<u32>;
@group(0) @binding(3) var<storage, read_write> dst_vertices: array<u32>;
@group(0) @binding(4) var<storage, read_write> dst_indices: array<u32>;
@group(0) @binding(5) var<storage, read_write> draw_indirect: DrawIndexedIndirectArgs;

var<workgroup> wg_visible: u32;
var<workgroup> wg_idx_base: u32;

fn read_bits(base_word: u32, bit_off: u32, bit_count: u32) -> u32 {
    if (bit_count == 0u) {
        return 0u;
    }
    let w_idx = base_word + (bit_off >> 5u);
    let b_off = bit_off & 31u;
    let mask = (1u << bit_count) - 1u;
    var val = payload[w_idx] >> b_off;
    if (b_off + bit_count > 32u) {
        let hi_shift = 32u - b_off;
        val = val | (payload[w_idx + 1u] << hi_shift);
    }
    return val & mask;
}

fn read_u8_from_payload(base_word: u32, byte_off: u32) -> u32 {
    let w = payload[base_word + (byte_off >> 2u)];
    let shift = (byte_off & 3u) * 8u;
    return (w >> shift) & 0xffu;
}

@compute @workgroup_size(64, 1, 1)
fn meshlet_cull_and_unpack(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let meshlet_idx = wg_id.y * params.dispatch_row_stride + wg_id.x;
    if (meshlet_idx >= params.meshlet_count) {
        return;
    }

    let lid = local_id.x;
    let desc = meshlets[meshlet_idx];
    let pm = desc.packed_meta;
    let bx = pm & 31u;
    let by = (pm >> 5u) & 31u;
    let bz = (pm >> 10u) & 31u;
    let desc_has_normals = (pm >> 15u) & 1u;
    let vcount = (pm >> 16u) & 127u;
    let tcount = (pm >> 23u) & 255u;

    if (lid == 0u) {
        let do_frustum = (params.cull_flags & 1u) != 0u;
        let do_cone = (params.cull_flags & 2u) != 0u;
        let flip_winding = (params.cull_flags & 4u) != 0u;
        let is_ortho = (params.cull_flags & 8u) != 0u;
        let any_cull = do_frustum || do_cone;

        var visible = 1u;
        let sphere = desc.bound_sphere;

        if (do_frustum) {
            // Frustum cull against 6 planes: dot(plane.xyz, center) + plane.w >= -radius.
            for (var p = 0u; p < 6u; p = p + 1u) {
                let plane = params.frustum_planes[p];
                if (dot(plane.xyz, sphere.xyz) + plane.w < -sphere.w) {
                    visible = 0u;
                }
            }
        }

        if (visible != 0u && do_cone) {
            let cone = desc.normal_cone;
            if (cone.w < 1.0) {
                let cone_axis = select(cone.xyz, -cone.xyz, flip_winding);
                if (is_ortho) {
                    // Orthographic backface normal-cone cull along constant view_dir:
                    // cull iff dot(view_dir, cone_axis) >= cone.w * length(view_dir).
                    let vdir = params.view_dir.xyz;
                    let vlen = length(vdir);
                    if (vlen > 1e-20 && dot(vdir, cone_axis) >= cone.w * vlen) {
                        visible = 0u;
                    }
                } else {
                    // Conservative perspective-safe backface normal-cone cull:
                    // cull iff dist > sphere.w && dot(sphere.xyz - camera_pos.xyz, cone_axis) >= cone.w * dist + sphere.w.
                    let to_center = sphere.xyz - params.camera_pos.xyz;
                    let dist = length(to_center);
                    if (dist > sphere.w && dot(to_center, cone_axis) >= cone.w * dist + sphere.w) {
                        visible = 0u;
                    }
                }
            }
        }

        wg_visible = visible;
        if (visible != 0u) {
            let out_idx_base = atomicAdd(&draw_indirect.index_count, tcount * 3u);
            // When unculled, keep deterministic meshlet order (`desc.index_out_off`) while still
            // accumulating `draw_indirect.index_count == total_indices`; when any culling is enabled,
            // compact visible triangles densely at `out_idx_base`.
            wg_idx_base = select(desc.index_out_off, out_idx_base, any_cull);
        }
    }

    workgroupBarrier();

    if (wg_visible == 0u) {
        return;
    }

    let bits_per_vert = bx + by + bz;
    let pos_words = (vcount * bits_per_vert + 31u) >> 5u;
    let norm_word_off = desc.payload_word_off + pos_words;
    let idx_word_off = norm_word_off + select(0u, vcount, desc_has_normals != 0u);

    // Section A (+ optional Section B): decode <= 64 vertices in parallel (1 thread per vertex).
    if (lid < vcount) {
        let bit_base = lid * bits_per_vert;
        let dx = read_bits(desc.payload_word_off, bit_base, bx);
        let dy = read_bits(desc.payload_word_off, bit_base + bx, by);
        let dz = read_bits(desc.payload_word_off, bit_base + bx + by, bz);

        let qx = desc.base_qpos_x + dx;
        let qy = desc.base_qpos_y + dy;
        let qz = desc.base_qpos_z + dz;

        let px = params.grid_min.x + f32(qx) * params.grid_step.x;
        let py = params.grid_min.y + f32(qy) * params.grid_step.y;
        let pz = params.grid_min.z + f32(qz) * params.grid_step.z;

        let dst_v = (desc.vertex_out_off + lid) * params.vertex_stride_u32;
        dst_vertices[dst_v] = bitcast<u32>(px);
        dst_vertices[dst_v + 1u] = bitcast<u32>(py);
        dst_vertices[dst_v + 2u] = bitcast<u32>(pz);

        if (params.has_normals != 0u) {
            if (desc_has_normals != 0u) {
                let packed_n = payload[norm_word_off + lid];
                let nqx = bitcast<i32>(packed_n << 16u) >> 16u;
                let nqy = bitcast<i32>(packed_n) >> 16u;
                let inv_m = params.grid_min.w;
                let x0 = f32(nqx) * inv_m;
                let y0 = f32(nqy) * inv_m;
                let nz = 1.0 - abs(x0) - abs(y0);
                let t = max(-nz, 0.0);
                let nx = x0 + select(t, -t, x0 >= 0.0);
                let ny = y0 + select(t, -t, y0 >= 0.0);
                let len_sq = nx * nx + ny * ny + nz * nz;
                let inv_len = inverseSqrt(max(len_sq, 1e-20));
                dst_vertices[dst_v + 3u] = bitcast<u32>(nx * inv_len);
                dst_vertices[dst_v + 4u] = bitcast<u32>(ny * inv_len);
                dst_vertices[dst_v + 5u] = bitcast<u32>(nz * inv_len);
            } else {
                dst_vertices[dst_v + 3u] = bitcast<u32>(0.0);
                dst_vertices[dst_v + 4u] = bitcast<u32>(1.0);
                dst_vertices[dst_v + 5u] = bitcast<u32>(0.0);
            }
        }
    }

    // Section C: decode <= 126 local u8 triangle indices into flat u32 output indices.
    let idx_base = wg_idx_base;
    for (var t = lid; t < tcount; t = t + 64u) {
        let byte_off = t * 3u;
        let i0 = read_u8_from_payload(idx_word_off, byte_off);
        let i1 = read_u8_from_payload(idx_word_off, byte_off + 1u);
        let i2 = read_u8_from_payload(idx_word_off, byte_off + 2u);
        let out_off = idx_base + byte_off;
        dst_indices[out_off] = desc.vertex_out_off + i0;
        dst_indices[out_off + 1u] = desc.vertex_out_off + i1;
        dst_indices[out_off + 2u] = desc.vertex_out_off + i2;
    }
}
