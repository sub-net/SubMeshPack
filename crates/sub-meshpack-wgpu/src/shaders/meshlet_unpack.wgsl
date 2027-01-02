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

fn dequant_pos(base: f32, q: u32, step: f32) -> f32 {
    let qf = f32(q);
    // Split multiplication when `q * step` can overflow f32::MAX.
    let qtr = (qf * 0.25) * step;
    let split = clamp(
        (((base + qtr) + qtr) + qtr) + qtr,
        -3.4028234663852886e+38,
        3.4028234663852886e+38,
    );
    return select(base + qf * step, split, step > 5.1920705e+33);
}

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
                    // Exact conservative perspective-safe backface normal-cone cull over sphere (C, R)
                    // and normal cone (axis, theta) with sin(theta) = max(cone.w, 0):
                    // min_{||u||<=1, angle(n,axis)<=theta} dot(v + R*u, n) = dist * cos(alpha + theta) - R.
                    let to_center = sphere.xyz - params.camera_pos.xyz;
                    let dist = length(to_center);
                    if (dist > sphere.w && dist > 1e-30) {
                        let v_hat = to_center / dist;
                        let sin_t = max(cone.w, 0.0);
                        let cos_alpha = dot(v_hat, cone_axis);
                        if (cos_alpha >= sin_t) {
                            let sin_alpha = length(cross(v_hat, cone_axis));
                            let cos_t = sqrt(max(0.0, 1.0 - sin_t * sin_t));
                            if ((cos_alpha * cos_t - sin_alpha * sin_t) * dist >= sphere.w) {
                                visible = 0u;
                            }
                        }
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

        let px = dequant_pos(params.grid_min.x, qx, params.grid_step.x);
        let py = dequant_pos(params.grid_min.y, qy, params.grid_step.y);
        let pz = dequant_pos(params.grid_min.z, qz, params.grid_step.z);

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

    // Section C: decode <= 126 local u8 triangle indices via word-level u32 loads
    // (1 load when `byte_off % 4 < 2`, 2 loads only when crossing a u32 boundary),
    // with defense-in-depth clamp to `[0, vcount - 1]`.
    let idx_base = wg_idx_base;
    let max_v = max(vcount, 1u) - 1u;
    for (var t = lid; t < tcount; t = t + 64u) {
        let byte_off = t * 3u;
        let w_idx = idx_word_off + (byte_off >> 2u);
        let b_off = byte_off & 3u;
        let shift = b_off * 8u;
        var packed = payload[w_idx] >> shift;
        if (b_off >= 2u) {
            packed = packed | (payload[w_idx + 1u] << (32u - shift));
        }
        let i0 = min(packed & 0xffu, max_v);
        let i1 = min((packed >> 8u) & 0xffu, max_v);
        let i2 = min((packed >> 16u) & 0xffu, max_v);
        let out_off = idx_base + byte_off;
        dst_indices[out_off] = desc.vertex_out_off + i0;
        dst_indices[out_off + 1u] = desc.vertex_out_off + i1;
        dst_indices[out_off + 2u] = desc.vertex_out_off + i2;
    }
}
