// Portable WebGPU compute shaders for SubMeshPack (SMP4) Tier 1 GPU vertex unpack.
//
// Strictly compatible with baseline WebGPU (`naga::valid::Capabilities::empty()`):
// - zero shader extensions (no f16, no u16 storage buffers, no subgroups)
// - pure coalesced u32 word loads
// - 256 threads/workgroup with 2D dispatch grid support (>16.7M vertices)
// - writes directly into caller's interleaved VERTEX | STORAGE `array<u32>` VBO
//   at configurable `(vertex_stride_u32, attr_offset_u32)`.

struct UnpackParams {
    vertex_count: u32,
    vertex_stride_u32: u32,
    attr_offset_u32: u32,
    ncomp: u32,

    src_offset_u32: u32,
    aux_offset_f32: u32,
    channel_stride_u32: u32,
    dispatch_row_stride: u32,

    qmask: u32,
    decorr: u32,
    palette_len: u32,
    _pad0: u32,

    mins: vec4<f32>,
    scales: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: UnpackParams;
@group(0) @binding(1) var<storage, read> src_words: array<u32>;
@group(0) @binding(2) var<storage, read> palette_f32: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst_vbo: array<u32>;

fn dequant_f32(base: f32, q: u32, scale: f32) -> f32 {
    let qf = f32(q);
    // Split multiplication when `q * scale` can overflow f32::MAX (e.g. `max - min > f32::MAX`).
    let qtr = (qf * 0.25) * scale;
    let split = clamp(
        (((base + qtr) + qtr) + qtr) + qtr,
        -3.4028234663852886e+38,
        3.4028234663852886e+38,
    );
    return select(base + qf * scale, split, scale > 5.1920705e+33);
}

@compute @workgroup_size(256)
fn unpack_quant16(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.y * params.dispatch_row_stride + gid.x;
    if (v >= params.vertex_count) {
        return;
    }

    let word_idx = v >> 1u;
    let shift = (v & 1u) * 16u;
    let base_src = params.src_offset_u32;
    let ch_stride = params.channel_stride_u32;
    let dst_base = v * params.vertex_stride_u32 + params.attr_offset_u32;

    let q0 = (src_words[base_src + word_idx] >> shift) & 0xffffu;
    dst_vbo[dst_base] = bitcast<u32>(dequant_f32(params.mins.x, q0, params.scales.x));

    if (params.ncomp == 1u) {
        return;
    }

    var q1 = (src_words[base_src + ch_stride + word_idx] >> shift) & 0xffffu;
    if (params.ncomp == 2u) {
        dst_vbo[dst_base + 1u] = bitcast<u32>(dequant_f32(params.mins.y, q1, params.scales.y));
        return;
    }

    var q2 = (src_words[base_src + ch_stride * 2u + word_idx] >> shift) & 0xffffu;
    if (params.decorr != 0u) {
        q1 = (q1 + q0) & params.qmask;
        q2 = (q2 + q0) & params.qmask;
    }
    dst_vbo[dst_base + 1u] = bitcast<u32>(dequant_f32(params.mins.y, q1, params.scales.y));
    dst_vbo[dst_base + 2u] = bitcast<u32>(dequant_f32(params.mins.z, q2, params.scales.z));

    if (params.ncomp >= 4u) {
        let q3 = (src_words[base_src + ch_stride * 3u + word_idx] >> shift) & 0xffffu;
        dst_vbo[dst_base + 3u] = bitcast<u32>(dequant_f32(params.mins.w, q3, params.scales.w));
    }
}

@compute @workgroup_size(256)
fn unpack_oct_normal(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.y * params.dispatch_row_stride + gid.x;
    if (v >= params.vertex_count) {
        return;
    }

    let packed = src_words[params.src_offset_u32 + v];
    let qx = bitcast<i32>(packed << 16u) >> 16u;
    let qy = bitcast<i32>(packed) >> 16u;

    let inv_m = params.mins.x;
    let x0 = f32(qx) * inv_m;
    let y0 = f32(qy) * inv_m;
    let z = 1.0 - abs(x0) - abs(y0);
    let t = max(-z, 0.0);
    let x = x0 + select(t, -t, x0 >= 0.0);
    let y = y0 + select(t, -t, y0 >= 0.0);

    let len_sq = x * x + y * y + z * z;
    let inv_len = inverseSqrt(max(len_sq, 1e-20));

    let dst_base = v * params.vertex_stride_u32 + params.attr_offset_u32;
    dst_vbo[dst_base] = bitcast<u32>(x * inv_len);
    dst_vbo[dst_base + 1u] = bitcast<u32>(y * inv_len);
    dst_vbo[dst_base + 2u] = bitcast<u32>(z * inv_len);
}

@compute @workgroup_size(256)
fn unpack_palette_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.y * params.dispatch_row_stride + gid.x;
    if (v >= params.vertex_count || params.palette_len == 0u) {
        return;
    }

    let word_idx = v >> 1u;
    let shift = (v & 1u) * 16u;
    let raw_id = (src_words[params.src_offset_u32 + word_idx] >> shift) & 0xffffu;
    let pal_id = min(raw_id, params.palette_len - 1u);

    let pal_base = params.aux_offset_f32 + pal_id * params.ncomp;
    let dst_base = v * params.vertex_stride_u32 + params.attr_offset_u32;
    for (var c = 0u; c < params.ncomp; c = c + 1u) {
        dst_vbo[dst_base + c] = bitcast<u32>(palette_f32[pal_base + c]);
    }
}

@compute @workgroup_size(256)
fn unpack_raw_words(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.y * params.dispatch_row_stride + gid.x;
    if (v >= params.vertex_count) {
        return;
    }

    let words_per_vert = params.channel_stride_u32;
    let src_base = params.src_offset_u32 + v * words_per_vert;
    let dst_base = v * params.vertex_stride_u32 + params.attr_offset_u32;
    for (var w = 0u; w < words_per_vert; w = w + 1u) {
        dst_vbo[dst_base + w] = src_words[src_base + w];
    }
}
