//! Optional SIMD attribute and integer decode kernels (`feature = "simd"`).
//!
//! Every entry point validates `ncomp` and slice lengths with checked arithmetic
//! before invoking any `unsafe` architecture intrinsic, dispatches via runtime
//! CPU feature detection under `std` (or compile-time `target_feature` under
//! `no_std`), and falls back cleanly to portable scalar code for tails and
//! unsupported targets.

#![allow(clippy::too_many_arguments)]

pub(crate) fn crc32c(data: &[u8]) -> Option<u32> {
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(feature = "std")]
        let supported = std::is_x86_feature_detected!("sse4.2");
        #[cfg(not(feature = "std"))]
        let supported = cfg!(target_feature = "sse4.2");
        if supported {
            // SAFETY: SSE4.2 is available. All loads use exact-size slices.
            return Some(unsafe { crc32c_x86(data) });
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        #[cfg(feature = "std")]
        let supported = std::arch::is_aarch64_feature_detected!("crc");
        #[cfg(not(feature = "std"))]
        let supported = cfg!(target_feature = "crc");
        if supported {
            // SAFETY: CRC is available. All loads use exact-size slices.
            return Some(unsafe { crc32c_arm(data) });
        }
    }
    let _ = data;
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn crc32c_x86(data: &[u8]) -> u32 {
    use core::arch::x86_64::*;
    let (mut crc, data) = if data.len() >= 1024 && has_crc_fold() {
        // SAFETY: VPCLMULQDQ and AVX-512F checked above, SSE4.2 by caller.
        (
            u64::from(unsafe { crc32c_blocks(data) }),
            &data[data.len() & !1023..],
        )
    } else {
        (u64::from(u32::MAX), data)
    };
    let mut chunks = data.chunks_exact(8);
    for chunk in chunks.by_ref() {
        crc = _mm_crc32_u64(crc, u64::from_le_bytes(chunk.try_into().unwrap()));
    }
    let mut crc = crc as u32;
    let mut tail = chunks.remainder();
    if let Some((word, rest)) = tail.split_first_chunk::<4>() {
        crc = _mm_crc32_u32(crc, u32::from_le_bytes(*word));
        tail = rest;
    }
    for &b in tail {
        crc = _mm_crc32_u8(crc, b);
    }
    !crc
}

// Fold four independent CRC chains for long buffers. SMP4's 28-byte
// header stays on the short SSE4.2 path.
#[cfg(target_arch = "x86_64")]
fn has_crc_fold() -> bool {
    #[cfg(feature = "std")]
    {
        std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("vpclmulqdq")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(all(
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        ))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn crc32c_blocks(data: &[u8]) -> u32 {
    use core::arch::x86_64::_mm_crc32_u64;
    // In reflected order, moving a bit left by i reverses i CRC steps.
    // The final CRC instruction performs 64 steps after multiplication.
    const fn factor(bytes: usize) -> u64 {
        let mut x = 1u32;
        let mut bits = (bytes - 8) * 8;
        while bits > 0 {
            x = (x >> 1) ^ (0x82f6_3b78 & 0u32.wrapping_sub(x & 1));
            bits -= 1;
        }
        x as u64
    }
    const K: [u64; 8] = [factor(768), 0, factor(512), 0, factor(256), 0, 0, 0];
    let mut crc = u64::from(u32::MAX);
    for block in data.chunks_exact(1024) {
        let (mut b, mut c, mut d) = (0, 0, 0);
        for i in (0..256).step_by(8) {
            let word = |j| u64::from_le_bytes(block[j..j + 8].try_into().unwrap());
            crc = _mm_crc32_u64(crc, word(i));
            b = _mm_crc32_u64(b, word(i + 256));
            c = _mm_crc32_u64(c, word(i + 512));
            d = _mm_crc32_u64(d, word(i + 768));
        }
        let mut lanes = [crc, 0, b, 0, c, 0, 0, 0];
        // SAFETY: feature checks precede dispatch. Both arrays span exactly
        // 64 bytes. Each 32x32 carry-less product fits in its low qword.
        unsafe {
            core::arch::asm!(
                "vmovdqu64 zmm0, [{lanes}]",
                "vpclmulqdq zmm0, zmm0, [{k}], 0",
                "vmovdqu64 [{lanes}], zmm0",
                lanes = in(reg) lanes.as_mut_ptr(), k = in(reg) K.as_ptr(),
                out("zmm0") _, options(nostack, preserves_flags)
            );
        }
        crc = _mm_crc32_u64(0, lanes[0] ^ lanes[2] ^ lanes[4]) ^ d;
    }
    crc as u32
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn crc32c_arm(data: &[u8]) -> u32 {
    use core::arch::aarch64::*;
    let mut crc = u32::MAX;
    let mut chunks = data.chunks_exact(8);
    for chunk in chunks.by_ref() {
        crc = __crc32cd(crc, u64::from_le_bytes(chunk.try_into().unwrap()));
    }
    for &b in chunks.remainder() {
        crc = __crc32cb(crc, b);
    }
    !crc
}

/// Transpose four independent byte planes and decode signed zigzag residuals.
/// Chunking keeps the following causal predictor's scratch in L1.
pub(crate) fn unzigzag4(src: [&[u8]; 4], out: &mut [[u8; 4]]) {
    let n = out.len();
    assert!(src.iter().all(|s| s.len() >= n));
    // 16-tuple blocks expose four contiguous loads to the vectorizer.
    // NEON can store the interleave directly with ST4.
    #[cfg(target_arch = "x86_64")]
    let wide = n >= 16 && has_byte_permute();
    #[cfg(target_arch = "x86_64")]
    if wide {
        // SAFETY: all four planes cover n bytes and the destination has n
        // four-byte tuples. Only complete groups of 16 are processed.
        unsafe { unzigzag4_vbmi(src, out) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let wide = false;
    if !wide {
        for (k, dst) in out.chunks_exact_mut(16).enumerate() {
            let i = k * 16;
            let block = src.map(|p| &p[i..i + 16]);
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            {
                use core::arch::aarch64::*;
                // SAFETY: the four inputs each contain 16 bytes, and dst
                // has room for 16 interleaved four-byte tuples.
                unsafe {
                    let [a, b, c, d] = block.map(|s| {
                        let z = vld1q_u8(s.as_ptr());
                        let sign = vsubq_u8(vdupq_n_u8(0), vandq_u8(z, vdupq_n_u8(1)));
                        veorq_u8(vshrq_n_u8::<1>(z), sign)
                    });
                    vst4q_u8(dst.as_mut_ptr().cast(), uint8x16x4_t(a, b, c, d));
                }
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                use core::arch::wasm32::*;
                // SAFETY: each load covers one input block. The stores
                // partition dst into four disjoint 16-byte segments.
                unsafe {
                    let [a, b, c, d] = block.map(|s| {
                        let z = v128_load(s.as_ptr().cast());
                        v128_xor(u8x16_shr(z, 1), i8x16_neg(v128_and(z, u8x16_splat(1))))
                    });
                    let dst = dst.as_mut_ptr().cast::<v128>();
                    let low = |a, b| {
                        i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(
                            a, b,
                        )
                    };
                    let high = |a, b| {
                        i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                            a, b,
                        )
                    };
                    for (j, (ab, cd)) in [(low(a, b), low(c, d)), (high(a, b), high(c, d))]
                        .into_iter()
                        .enumerate()
                    {
                        v128_store(
                            dst.add(2 * j),
                            i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(ab, cd),
                        );
                        v128_store(
                            dst.add(2 * j + 1),
                            i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(ab, cd),
                        );
                    }
                }
            }
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            {
                use core::arch::x86_64::*;
                // SAFETY: x86-64 SSE2, with four complete unaligned
                // 16-byte inputs and 64 writable bytes in dst.
                unsafe {
                    let [a, b, c, d] = block.map(|s| {
                        let z = _mm_loadu_si128(s.as_ptr().cast());
                        let sign =
                            _mm_sub_epi8(_mm_setzero_si128(), _mm_and_si128(z, _mm_set1_epi8(1)));
                        _mm_xor_si128(
                            _mm_and_si128(_mm_srli_epi16::<1>(z), _mm_set1_epi8(127)),
                            sign,
                        )
                    });
                    let dst = dst.as_mut_ptr().cast::<__m128i>();
                    for (j, (ab, cd)) in [
                        (_mm_unpacklo_epi8(a, b), _mm_unpacklo_epi8(c, d)),
                        (_mm_unpackhi_epi8(a, b), _mm_unpackhi_epi8(c, d)),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        _mm_storeu_si128(dst.add(2 * j), _mm_unpacklo_epi16(ab, cd));
                        _mm_storeu_si128(dst.add(2 * j + 1), _mm_unpackhi_epi16(ab, cd));
                    }
                }
            }
            #[cfg(not(any(
                all(target_arch = "x86_64", target_feature = "sse2"),
                all(target_arch = "aarch64", target_feature = "neon"),
                all(target_arch = "wasm32", target_feature = "simd128")
            )))]
            for (j, tuple) in dst.iter_mut().enumerate() {
                *tuple = core::array::from_fn(|c| {
                    let z = block[c][j];
                    (z >> 1) ^ 0u8.wrapping_sub(z & 1)
                });
            }
        }
    }
    let done = n & !15;
    for i in done..n {
        out[i] = core::array::from_fn(|c| {
            let z = src[c][i];
            (z >> 1) ^ 0u8.wrapping_sub(z & 1)
        });
    }
}

#[cfg(target_arch = "x86_64")]
fn has_byte_permute() -> bool {
    #[cfg(feature = "std")]
    {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512vbmi")
            && std::is_x86_feature_detected!("gfni")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(all(
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx512vbmi",
            target_feature = "gfni"
        ))
    }
}

#[cfg(target_arch = "x86_64")]
unsafe fn unzigzag4_vbmi(src: [&[u8]; 4], out: &mut [[u8; 4]]) {
    // GFNI row i = bit 0 XOR bit i+1, with just bit 0 for row 7.
    // The affine instruction numbers rows from the high byte of each qword.
    const MATRIX: u64 = 0x0305_0911_2141_8101;
    const ORDER: [u8; 64] = {
        let mut order = [0; 64];
        let mut i = 0;
        while i < 64 {
            order[i] = ((i % 4) * 16 + i / 4) as u8;
            i += 1;
        }
        order
    };
    let [a, b, c, d] = src;
    for (k, dst) in out.chunks_exact_mut(16).enumerate() {
        let i = k * 16;
        // SAFETY: caller checked features and lengths. Each load is 16 bytes
        // at i..i+16, the store covers exactly dst. Rust 1.87 predates the
        // stable AVX-512 intrinsics. No aligned memory accesses are required.
        unsafe {
            core::arch::asm!(
                "vmovdqu8 xmm0, [{a} + {i}]",
                "vinserti32x4 zmm0, zmm0, [{b} + {i}], 1",
                "vinserti32x4 zmm0, zmm0, [{c} + {i}], 2",
                "vinserti32x4 zmm0, zmm0, [{d} + {i}], 3",
                "vmovdqu8 zmm1, [{order}]",
                "vpermb zmm0, zmm1, zmm0",
                "vpbroadcastq zmm1, {matrix}",
                "vgf2p8affineqb zmm0, zmm0, zmm1, 0",
                "vmovdqu8 [{dst}], zmm0",
                a = in(reg) a.as_ptr(), b = in(reg) b.as_ptr(),
                c = in(reg) c.as_ptr(), d = in(reg) d.as_ptr(),
                i = in(reg) i, order = in(reg) ORDER.as_ptr(),
                matrix = in(reg) MATRIX, dst = in(reg) dst.as_mut_ptr(),
                out("zmm0") _, out("zmm1") _, options(nostack, preserves_flags)
            );
        }
    }
}

/// Control byte -> total data bytes for 4 StreamVByte `u32` integers (`4..=16`).
static SVB_LEN_LUT: [u8; 256] = {
    let mut lut = [0u8; 256];
    let mut c = 0usize;
    while c < 256 {
        let l0 = (c & 3) + 1;
        let l1 = ((c >> 2) & 3) + 1;
        let l2 = ((c >> 4) & 3) + 1;
        let l3 = ((c >> 6) & 3) + 1;
        lut[c] = (l0 + l1 + l2 + l3) as u8;
        c += 1;
    }
    lut
};

/// Control byte -> 16-byte byte-shuffle mask for StreamVByte `u32` decoding.
///
/// Unused upper bytes of each 32-bit lane are set to `0x80`, which zeroes the
/// lane byte in x86 SSSE3 `pshufb`, AArch64 NEON `vqtbl1q_u8`, and WASM
/// `i8x16.swizzle`.
#[allow(dead_code)]
static SVB_SHUF_LUT: [[u8; 16]; 256] = {
    let mut lut = [[0x80u8; 16]; 256];
    let mut c = 0usize;
    while c < 256 {
        let mut src = 0u8;
        let mut lane = 0usize;
        while lane < 4 {
            let len = ((c >> (lane * 2)) & 3) + 1;
            let mut b = 0usize;
            while b < len {
                lut[c][lane * 4 + b] = src;
                src += 1;
                b += 1;
            }
            lane += 1;
        }
        c += 1;
    }
    lut
};

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx2() -> bool {
    #[cfg(target_feature = "avx2")]
    {
        true
    }
    #[cfg(all(not(target_feature = "avx2"), feature = "std"))]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(all(not(target_feature = "avx2"), not(feature = "std")))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_ssse3() -> bool {
    #[cfg(target_feature = "ssse3")]
    {
        true
    }
    #[cfg(all(not(target_feature = "ssse3"), feature = "std"))]
    {
        std::is_x86_feature_detected!("ssse3")
    }
    #[cfg(all(not(target_feature = "ssse3"), not(feature = "std")))]
    {
        false
    }
}

// ---------------------------------------------------------------------------
// 1. dequantize_interleave (SoA u16 -> AoS f32 bytes, with inline decorr)
// ---------------------------------------------------------------------------

/// Dequantize SoA `u16` channels into interleaved little-endian `f32` bytes,
/// optionally reversing RGB channel decorrelation (`c1 += c0`, `c2 += c0` mod
/// `mask + 1`) inline when `decorr && ncomp >= 3`.
pub(crate) fn dequantize_interleave(
    chans: [&[u16]; 4],
    mins: &[f32; 4],
    scales: &[f32; 4],
    ncomp: usize,
    count: usize,
    mask: u16,
    decorr: bool,
    out: &mut [u8],
) {
    assert!((1..=4).contains(&ncomp));
    assert_eq!(Some(out.len()), count.checked_mul(ncomp * 4));
    for ch in chans.iter().take(ncomp) {
        assert!(ch.len() >= count);
    }
    if count == 0 || !(1..=4).contains(&ncomp) {
        return;
    }

    let mut done = 0usize;

    #[cfg(target_arch = "x86_64")]
    if has_avx2() && count >= 8 {
        // SAFETY: AVX2 availability verified above; slice bounds checked
        // inside `dequantize_interleave_avx2`.
        done = unsafe {
            dequantize_interleave_avx2(chans, mins, scales, ncomp, count, mask, decorr, out)
        };
    }

    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon"
    ))]
    if count >= 4 {
        // SAFETY: NEON is enabled via target_feature; slice bounds checked
        // inside `dequantize_interleave_neon`.
        done = unsafe {
            dequantize_interleave_neon(chans, mins, scales, ncomp, count, mask, decorr, out)
        };
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if count >= 4 {
        // SAFETY: simd128 is enabled via target_feature; slice bounds checked
        // inside `dequantize_interleave_wasm`.
        done = unsafe {
            dequantize_interleave_wasm(chans, mins, scales, ncomp, count, mask, decorr, out)
        };
    }

    if done < count {
        dequantize_interleave_scalar(
            [
                &chans[0][done.min(chans[0].len())..],
                &chans[1][done.min(chans[1].len())..],
                &chans[2][done.min(chans[2].len())..],
                &chans[3][done.min(chans[3].len())..],
            ],
            mins,
            scales,
            ncomp,
            count - done,
            mask,
            decorr,
            &mut out[done * ncomp * 4..],
        );
    }
}

pub(crate) fn dequantize_interleave_scalar(
    chans: [&[u16]; 4],
    mins: &[f32; 4],
    scales: &[f32; 4],
    ncomp: usize,
    count: usize,
    mask: u16,
    decorr: bool,
    out: &mut [u8],
) {
    match ncomp {
        3 => {
            let (m0, m1, m2) = (mins[0], mins[1], mins[2]);
            let (s0, s1, s2) = (scales[0], scales[1], scales[2]);
            let (c0, c1, c2) = (&chans[0][..count], &chans[1][..count], &chans[2][..count]);
            if decorr {
                for (((&q0, &q1), &q2), dst) in c0
                    .iter()
                    .zip(c1.iter())
                    .zip(c2.iter())
                    .zip(out.chunks_exact_mut(12))
                {
                    let g = q1.wrapping_add(q0) & mask;
                    let b = q2.wrapping_add(q0) & mask;
                    dst[0..4].copy_from_slice(&(m0 + (q0 as f32) * s0).to_le_bytes());
                    dst[4..8].copy_from_slice(&(m1 + (g as f32) * s1).to_le_bytes());
                    dst[8..12].copy_from_slice(&(m2 + (b as f32) * s2).to_le_bytes());
                }
            } else {
                for (((&q0, &q1), &q2), dst) in c0
                    .iter()
                    .zip(c1.iter())
                    .zip(c2.iter())
                    .zip(out.chunks_exact_mut(12))
                {
                    dst[0..4].copy_from_slice(&(m0 + (q0 as f32) * s0).to_le_bytes());
                    dst[4..8].copy_from_slice(&(m1 + (q1 as f32) * s1).to_le_bytes());
                    dst[8..12].copy_from_slice(&(m2 + (q2 as f32) * s2).to_le_bytes());
                }
            }
        }
        2 => {
            let (m0, m1) = (mins[0], mins[1]);
            let (s0, s1) = (scales[0], scales[1]);
            let (c0, c1) = (&chans[0][..count], &chans[1][..count]);
            for ((&q0, &q1), dst) in c0.iter().zip(c1.iter()).zip(out.chunks_exact_mut(8)) {
                dst[0..4].copy_from_slice(&(m0 + (q0 as f32) * s0).to_le_bytes());
                dst[4..8].copy_from_slice(&(m1 + (q1 as f32) * s1).to_le_bytes());
            }
        }
        4 => {
            let (m0, m1, m2, m3) = (mins[0], mins[1], mins[2], mins[3]);
            let (s0, s1, s2, s3) = (scales[0], scales[1], scales[2], scales[3]);
            let (c0, c1, c2, c3) = (
                &chans[0][..count],
                &chans[1][..count],
                &chans[2][..count],
                &chans[3][..count],
            );
            if decorr {
                for ((((&q0, &q1), &q2), &q3), dst) in c0
                    .iter()
                    .zip(c1.iter())
                    .zip(c2.iter())
                    .zip(c3.iter())
                    .zip(out.chunks_exact_mut(16))
                {
                    let g = q1.wrapping_add(q0) & mask;
                    let b = q2.wrapping_add(q0) & mask;
                    dst[0..4].copy_from_slice(&(m0 + (q0 as f32) * s0).to_le_bytes());
                    dst[4..8].copy_from_slice(&(m1 + (g as f32) * s1).to_le_bytes());
                    dst[8..12].copy_from_slice(&(m2 + (b as f32) * s2).to_le_bytes());
                    dst[12..16].copy_from_slice(&(m3 + (q3 as f32) * s3).to_le_bytes());
                }
            } else {
                for ((((&q0, &q1), &q2), &q3), dst) in c0
                    .iter()
                    .zip(c1.iter())
                    .zip(c2.iter())
                    .zip(c3.iter())
                    .zip(out.chunks_exact_mut(16))
                {
                    dst[0..4].copy_from_slice(&(m0 + (q0 as f32) * s0).to_le_bytes());
                    dst[4..8].copy_from_slice(&(m1 + (q1 as f32) * s1).to_le_bytes());
                    dst[8..12].copy_from_slice(&(m2 + (q2 as f32) * s2).to_le_bytes());
                    dst[12..16].copy_from_slice(&(m3 + (q3 as f32) * s3).to_le_bytes());
                }
            }
        }
        _ => {
            let (m0, s0) = (mins[0], scales[0]);
            for (&q0, dst) in chans[0][..count].iter().zip(out.chunks_exact_mut(4)) {
                dst.copy_from_slice(&(m0 + (q0 as f32) * s0).to_le_bytes());
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store_soa3_avx2(
    f0: core::arch::x86_64::__m256,
    f1: core::arch::x86_64::__m256,
    f2: core::arch::x86_64::__m256,
    dst: *mut u8,
) {
    use core::arch::x86_64::*;

    let idx_a = _mm256_setr_epi32(0, 0, 0, 1, 1, 1, 2, 2);
    let idx_b = _mm256_setr_epi32(2, 3, 3, 3, 4, 4, 4, 5);
    let idx_c = _mm256_setr_epi32(5, 5, 6, 6, 6, 7, 7, 7);

    let px0 = _mm256_permutevar8x32_ps(f0, idx_a);
    let py0 = _mm256_permutevar8x32_ps(f1, idx_a);
    let pz0 = _mm256_permutevar8x32_ps(f2, idx_a);
    let out0 = _mm256_blend_ps::<0x24>(_mm256_blend_ps::<0x92>(px0, py0), pz0);

    let pz1 = _mm256_permutevar8x32_ps(f2, idx_b);
    let px1 = _mm256_permutevar8x32_ps(f0, idx_b);
    let py1 = _mm256_permutevar8x32_ps(f1, idx_b);
    let out1 = _mm256_blend_ps::<0x24>(_mm256_blend_ps::<0x92>(pz1, px1), py1);

    let py2 = _mm256_permutevar8x32_ps(f1, idx_c);
    let pz2 = _mm256_permutevar8x32_ps(f2, idx_c);
    let px2 = _mm256_permutevar8x32_ps(f0, idx_c);
    let out2 = _mm256_blend_ps::<0x24>(_mm256_blend_ps::<0x92>(py2, pz2), px2);

    // SAFETY: Caller guarantees `dst` has at least 96 writable bytes.
    unsafe {
        _mm256_storeu_ps(dst as *mut f32, out0);
        _mm256_storeu_ps(dst.add(32) as *mut f32, out1);
        _mm256_storeu_ps(dst.add(64) as *mut f32, out2);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dequantize_interleave_avx2(
    chans: [&[u16]; 4],
    mins: &[f32; 4],
    scales: &[f32; 4],
    ncomp: usize,
    count: usize,
    mask: u16,
    decorr: bool,
    out: &mut [u8],
) -> usize {
    use core::arch::x86_64::*;

    if !(1..=4).contains(&ncomp) {
        return 0;
    }
    let vec_end = count & !7;
    let Some(req_out) = vec_end.checked_mul(ncomp).and_then(|v| v.checked_mul(4)) else {
        return 0;
    };
    if vec_end == 0 || out.len() < req_out {
        return 0;
    }
    for ch in chans.iter().take(ncomp) {
        if ch.len() < vec_end {
            return 0;
        }
    }

    let vm0 = _mm256_set1_ps(mins[0]);
    let vs0 = _mm256_set1_ps(scales[0]);
    let vmask = _mm_set1_epi16(mask as i16);

    match ncomp {
        3 => {
            let vm1 = _mm256_set1_ps(mins[1]);
            let vs1 = _mm256_set1_ps(scales[1]);
            let vm2 = _mm256_set1_ps(mins[2]);
            let vs2 = _mm256_set1_ps(scales[2]);
            let p0 = chans[0].as_ptr();
            let p1 = chans[1].as_ptr();
            let p2 = chans[2].as_ptr();
            let dst_base = out.as_mut_ptr();
            let mut k = 0usize;
            while k < vec_end {
                // SAFETY: `k + 8 <= vec_end <= chans[c].len()` and `(k + 8) * 12 <= out.len()`.
                unsafe {
                    let v0 = _mm_loadu_si128(p0.add(k) as *const __m128i);
                    let mut v1 = _mm_loadu_si128(p1.add(k) as *const __m128i);
                    let mut v2 = _mm_loadu_si128(p2.add(k) as *const __m128i);
                    if decorr {
                        v1 = _mm_and_si128(_mm_add_epi16(v1, v0), vmask);
                        v2 = _mm_and_si128(_mm_add_epi16(v2, v0), vmask);
                    }
                    let f0 = _mm256_add_ps(
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(v0)), vs0),
                        vm0,
                    );
                    let f1 = _mm256_add_ps(
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(v1)), vs1),
                        vm1,
                    );
                    let f2 = _mm256_add_ps(
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(v2)), vs2),
                        vm2,
                    );
                    store_soa3_avx2(f0, f1, f2, dst_base.add(k * 12));
                }
                k += 8;
            }
        }
        2 => {
            let vm1 = _mm256_set1_ps(mins[1]);
            let vs1 = _mm256_set1_ps(scales[1]);
            let p0 = chans[0].as_ptr();
            let p1 = chans[1].as_ptr();
            let dst_base = out.as_mut_ptr();
            let mut k = 0usize;
            while k < vec_end {
                // SAFETY: `k + 8 <= vec_end <= chans[c].len()` and `(k + 8) * 8 <= out.len()`.
                unsafe {
                    let v0 = _mm_loadu_si128(p0.add(k) as *const __m128i);
                    let v1 = _mm_loadu_si128(p1.add(k) as *const __m128i);
                    let f0 = _mm256_add_ps(
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(v0)), vs0),
                        vm0,
                    );
                    let f1 = _mm256_add_ps(
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(v1)), vs1),
                        vm1,
                    );
                    let lo = _mm256_unpacklo_ps(f0, f1);
                    let hi = _mm256_unpackhi_ps(f0, f1);
                    let out0 = _mm256_permute2f128_ps::<0x20>(lo, hi);
                    let out1 = _mm256_permute2f128_ps::<0x31>(lo, hi);
                    let dst = dst_base.add(k * 8);
                    _mm256_storeu_ps(dst as *mut f32, out0);
                    _mm256_storeu_ps(dst.add(32) as *mut f32, out1);
                }
                k += 8;
            }
        }
        4 => {
            let vm1 = _mm256_set1_ps(mins[1]);
            let vs1 = _mm256_set1_ps(scales[1]);
            let vm2 = _mm256_set1_ps(mins[2]);
            let vs2 = _mm256_set1_ps(scales[2]);
            let vm3 = _mm256_set1_ps(mins[3]);
            let vs3 = _mm256_set1_ps(scales[3]);
            let p0 = chans[0].as_ptr();
            let p1 = chans[1].as_ptr();
            let p2 = chans[2].as_ptr();
            let p3 = chans[3].as_ptr();
            let dst_base = out.as_mut_ptr();
            let mut k = 0usize;
            while k < vec_end {
                // SAFETY: `k + 8 <= vec_end <= chans[c].len()` and `(k + 8) * 16 <= out.len()`.
                unsafe {
                    let v0 = _mm_loadu_si128(p0.add(k) as *const __m128i);
                    let mut v1 = _mm_loadu_si128(p1.add(k) as *const __m128i);
                    let mut v2 = _mm_loadu_si128(p2.add(k) as *const __m128i);
                    let v3 = _mm_loadu_si128(p3.add(k) as *const __m128i);
                    if decorr {
                        v1 = _mm_and_si128(_mm_add_epi16(v1, v0), vmask);
                        v2 = _mm_and_si128(_mm_add_epi16(v2, v0), vmask);
                    }
                    let f0 = _mm256_add_ps(
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(v0)), vs0),
                        vm0,
                    );
                    let f1 = _mm256_add_ps(
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(v1)), vs1),
                        vm1,
                    );
                    let f2 = _mm256_add_ps(
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(v2)), vs2),
                        vm2,
                    );
                    let f3 = _mm256_add_ps(
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(v3)), vs3),
                        vm3,
                    );
                    let t0 = _mm256_unpacklo_ps(f0, f1);
                    let t1 = _mm256_unpackhi_ps(f0, f1);
                    let t2 = _mm256_unpacklo_ps(f2, f3);
                    let t3 = _mm256_unpackhi_ps(f2, f3);
                    let u0 = _mm256_shuffle_ps::<0x44>(t0, t2);
                    let u1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
                    let u2 = _mm256_shuffle_ps::<0x44>(t1, t3);
                    let u3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
                    let out0 = _mm256_permute2f128_ps::<0x20>(u0, u1);
                    let out1 = _mm256_permute2f128_ps::<0x20>(u2, u3);
                    let out2 = _mm256_permute2f128_ps::<0x31>(u0, u1);
                    let out3 = _mm256_permute2f128_ps::<0x31>(u2, u3);
                    let dst = dst_base.add(k * 16);
                    _mm256_storeu_ps(dst as *mut f32, out0);
                    _mm256_storeu_ps(dst.add(32) as *mut f32, out1);
                    _mm256_storeu_ps(dst.add(64) as *mut f32, out2);
                    _mm256_storeu_ps(dst.add(96) as *mut f32, out3);
                }
                k += 8;
            }
        }
        1 => {
            let p0 = chans[0].as_ptr();
            let dst_base = out.as_mut_ptr();
            let mut k = 0usize;
            while k < vec_end {
                // SAFETY: `k + 8 <= vec_end <= chans[0].len()` and `(k + 8) * 4 <= out.len()`.
                unsafe {
                    let v0 = _mm_loadu_si128(p0.add(k) as *const __m128i);
                    let f0 = _mm256_add_ps(
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(v0)), vs0),
                        vm0,
                    );
                    _mm256_storeu_ps(dst_base.add(k * 4) as *mut f32, f0);
                }
                k += 8;
            }
        }
        _ => return 0,
    }
    vec_end
}

/// Dequantize AoS `&[[u16; N]]` directly into interleaved little-endian `f32` bytes,
/// eliminating AoS->SoA->AoS transposes on x86_64 AVX2 (`N = 1, 2, 3 (!decorr), 4`).
pub(crate) fn dequantize_aos<const N: usize>(
    q: &[[u16; N]],
    mins: &[f32; 4],
    scales: &[f32; 4],
    mask: u16,
    decorr: bool,
    out: &mut [u8],
) {
    let count = q.len();
    assert!((1..=4).contains(&N));
    assert_eq!(Some(out.len()), count.checked_mul(N * 4));
    if count == 0 || !(1..=4).contains(&N) {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if has_avx2() && !(N == 3 && decorr) {
        // SAFETY: AVX2 availability verified above; bounds checked inside `dequantize_aos_avx2`.
        let done = unsafe { dequantize_aos_avx2::<N>(q, mins, scales, mask, decorr, out) };
        if done < count {
            dequantize_aos_scalar::<N>(
                &q[done..],
                mins,
                scales,
                mask,
                decorr,
                &mut out[done * N * 4..],
            );
        }
        return;
    }

    // Fallback (NEON, WASM simd128, x86_64 without AVX2, or rare `N == 3 && decorr`):
    // reuse chunked SoA SIMD path on targets with SIMD, or direct scalar otherwise.
    #[cfg(any(
        target_arch = "x86_64",
        all(
            target_arch = "aarch64",
            target_endian = "little",
            target_feature = "neon"
        ),
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    {
        let mut bufs = [[0u16; 128]; 4];
        let mut offset = 0usize;
        while offset < count {
            let len = (count - offset).min(128);
            for (k, v) in q[offset..offset + len].iter().enumerate() {
                for c in 0..N {
                    bufs[c][k] = v[c];
                }
            }
            dequantize_interleave(
                [
                    &bufs[0][..len],
                    &bufs[1][..len],
                    &bufs[2][..len],
                    &bufs[3][..len],
                ],
                mins,
                scales,
                N,
                len,
                mask,
                decorr,
                &mut out[offset * N * 4..(offset + len) * N * 4],
            );
            offset += len;
        }
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        all(
            target_arch = "aarch64",
            target_endian = "little",
            target_feature = "neon"
        ),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        dequantize_aos_scalar::<N>(q, mins, scales, mask, decorr, out);
    }
}

#[allow(dead_code)]
pub(crate) fn dequantize_aos_scalar<const N: usize>(
    q: &[[u16; N]],
    mins: &[f32; 4],
    scales: &[f32; 4],
    mask: u16,
    decorr: bool,
    out: &mut [u8],
) {
    let stride = N * 4;
    if decorr && N >= 3 {
        for (v, dst) in q.iter().zip(out.chunks_exact_mut(stride)) {
            let q0 = v[0];
            let q1 = v[1].wrapping_add(q0) & mask;
            let q2 = v[2].wrapping_add(q0) & mask;
            dst[0..4].copy_from_slice(&(mins[0] + (q0 as f32) * scales[0]).to_le_bytes());
            dst[4..8].copy_from_slice(&(mins[1] + (q1 as f32) * scales[1]).to_le_bytes());
            dst[8..12].copy_from_slice(&(mins[2] + (q2 as f32) * scales[2]).to_le_bytes());
            if N == 4 {
                dst[12..16].copy_from_slice(&(mins[3] + (v[3] as f32) * scales[3]).to_le_bytes());
            }
        }
    } else {
        for (v, dst) in q.iter().zip(out.chunks_exact_mut(stride)) {
            for c in 0..N {
                dst[c * 4..c * 4 + 4]
                    .copy_from_slice(&(mins[c] + (v[c] as f32) * scales[c]).to_le_bytes());
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dequantize_aos_avx2<const N: usize>(
    q: &[[u16; N]],
    mins: &[f32; 4],
    scales: &[f32; 4],
    mask: u16,
    decorr: bool,
    out: &mut [u8],
) -> usize {
    use core::arch::x86_64::*;

    let count = q.len();
    let Some(req_out) = count.checked_mul(N).and_then(|v| v.checked_mul(4)) else {
        return 0;
    };
    if count == 0 || out.len() < req_out {
        return 0;
    }

    let src = q.as_ptr().cast::<u16>();
    let dst = out.as_mut_ptr();

    match N {
        3 => {
            if decorr {
                return 0;
            }
            let vec_end = count & !7;
            if vec_end == 0 {
                return 0;
            }
            let (m0, m1, m2) = (mins[0], mins[1], mins[2]);
            let (s0, s1, s2) = (scales[0], scales[1], scales[2]);
            let vm0 = _mm256_setr_ps(m0, m1, m2, m0, m1, m2, m0, m1);
            let vs0 = _mm256_setr_ps(s0, s1, s2, s0, s1, s2, s0, s1);
            let vm1 = _mm256_setr_ps(m2, m0, m1, m2, m0, m1, m2, m0);
            let vs1 = _mm256_setr_ps(s2, s0, s1, s2, s0, s1, s2, s0);
            let vm2 = _mm256_setr_ps(m1, m2, m0, m1, m2, m0, m1, m2);
            let vs2 = _mm256_setr_ps(s1, s2, s0, s1, s2, s0, s1, s2);
            let mut k = 0usize;
            while k < vec_end {
                // SAFETY: `(k + 8) * 3 <= count * 3` `u16`s and `(k + 8) * 12 <= out.len()` bytes.
                unsafe {
                    let s_ptr = src.add(k * 3);
                    let d_ptr = dst.add(k * 12);
                    let v0 = _mm_loadu_si128(s_ptr as *const __m128i);
                    let v1 = _mm_loadu_si128(s_ptr.add(8) as *const __m128i);
                    let v2 = _mm_loadu_si128(s_ptr.add(16) as *const __m128i);
                    let f0 = _mm256_add_ps(
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(v0)), vs0),
                        vm0,
                    );
                    let f1 = _mm256_add_ps(
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(v1)), vs1),
                        vm1,
                    );
                    let f2 = _mm256_add_ps(
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(v2)), vs2),
                        vm2,
                    );
                    _mm256_storeu_ps(d_ptr as *mut f32, f0);
                    _mm256_storeu_ps(d_ptr.add(32) as *mut f32, f1);
                    _mm256_storeu_ps(d_ptr.add(64) as *mut f32, f2);
                }
                k += 8;
            }
            vec_end
        }
        4 => {
            let vec_end = count & !1;
            if vec_end == 0 {
                return 0;
            }
            let vm = _mm256_setr_ps(
                mins[0], mins[1], mins[2], mins[3], mins[0], mins[1], mins[2], mins[3],
            );
            let vs = _mm256_setr_ps(
                scales[0], scales[1], scales[2], scales[3], scales[0], scales[1], scales[2],
                scales[3],
            );
            if decorr {
                let shuf_r = _mm_setr_epi8(-1, -1, 0, 1, 0, 1, -1, -1, -1, -1, 8, 9, 8, 9, -1, -1);
                let m = mask as i16;
                let vmask_rgb = _mm_setr_epi16(-1, m, m, -1, -1, m, m, -1);
                let mut k = 0usize;
                while k < vec_end {
                    // SAFETY: `(k + 2) * 4 <= count * 4` `u16`s and `(k + 2) * 16 <= out.len()`.
                    unsafe {
                        let v = _mm_loadu_si128(src.add(k * 4) as *const __m128i);
                        let r_bcast = _mm_shuffle_epi8(v, shuf_r);
                        let v = _mm_and_si128(_mm_add_epi16(v, r_bcast), vmask_rgb);
                        let f = _mm256_add_ps(
                            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(v)), vs),
                            vm,
                        );
                        _mm256_storeu_ps(dst.add(k * 16) as *mut f32, f);
                    }
                    k += 2;
                }
            } else {
                let mut k = 0usize;
                while k < vec_end {
                    // SAFETY: `(k + 2) * 4 <= count * 4` `u16`s and `(k + 2) * 16 <= out.len()`.
                    unsafe {
                        let v = _mm_loadu_si128(src.add(k * 4) as *const __m128i);
                        let f = _mm256_add_ps(
                            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(v)), vs),
                            vm,
                        );
                        _mm256_storeu_ps(dst.add(k * 16) as *mut f32, f);
                    }
                    k += 2;
                }
            }
            vec_end
        }
        2 => {
            let vec_end = count & !3;
            if vec_end == 0 {
                return 0;
            }
            let vm = _mm256_setr_ps(
                mins[0], mins[1], mins[0], mins[1], mins[0], mins[1], mins[0], mins[1],
            );
            let vs = _mm256_setr_ps(
                scales[0], scales[1], scales[0], scales[1], scales[0], scales[1], scales[0],
                scales[1],
            );
            let mut k = 0usize;
            while k < vec_end {
                // SAFETY: `(k + 4) * 2 <= count * 2` `u16`s and `(k + 4) * 8 <= out.len()`.
                unsafe {
                    let v = _mm_loadu_si128(src.add(k * 2) as *const __m128i);
                    let f = _mm256_add_ps(
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(v)), vs),
                        vm,
                    );
                    _mm256_storeu_ps(dst.add(k * 8) as *mut f32, f);
                }
                k += 4;
            }
            vec_end
        }
        1 => {
            let vec_end = count & !7;
            if vec_end == 0 {
                return 0;
            }
            let vm = _mm256_set1_ps(mins[0]);
            let vs = _mm256_set1_ps(scales[0]);
            let mut k = 0usize;
            while k < vec_end {
                // SAFETY: `k + 8 <= count` `u16`s and `(k + 8) * 4 <= out.len()`.
                unsafe {
                    let v = _mm_loadu_si128(src.add(k) as *const __m128i);
                    let f = _mm256_add_ps(
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(v)), vs),
                        vm,
                    );
                    _mm256_storeu_ps(dst.add(k * 4) as *mut f32, f);
                }
                k += 8;
            }
            vec_end
        }
        _ => 0,
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
#[target_feature(enable = "neon")]
unsafe fn dequantize_interleave_neon(
    chans: [&[u16]; 4],
    mins: &[f32; 4],
    scales: &[f32; 4],
    ncomp: usize,
    count: usize,
    mask: u16,
    decorr: bool,
    out: &mut [u8],
) -> usize {
    use core::arch::aarch64::*;

    if !(1..=4).contains(&ncomp) {
        return 0;
    }
    let vec_end = count & !3;
    let Some(req_out) = vec_end.checked_mul(ncomp).and_then(|v| v.checked_mul(4)) else {
        return 0;
    };
    if vec_end == 0 || out.len() < req_out {
        return 0;
    }
    for ch in chans.iter().take(ncomp) {
        if ch.len() < vec_end {
            return 0;
        }
    }

    let vm0 = vdupq_n_f32(mins[0]);
    let vs0 = vdupq_n_f32(scales[0]);
    let vmask = vdup_n_u16(mask);

    match ncomp {
        3 => {
            let vm1 = vdupq_n_f32(mins[1]);
            let vs1 = vdupq_n_f32(scales[1]);
            let vm2 = vdupq_n_f32(mins[2]);
            let vs2 = vdupq_n_f32(scales[2]);
            let p0 = chans[0].as_ptr();
            let p1 = chans[1].as_ptr();
            let p2 = chans[2].as_ptr();
            let mut k = 0usize;
            while k < vec_end {
                let mut tmp = [0.0f32; 12];
                // SAFETY: `k + 4 <= vec_end <= chans[c].len()` and `tmp` holds 12 aligned f32s.
                unsafe {
                    let v0 = vld1_u16(p0.add(k));
                    let mut v1 = vld1_u16(p1.add(k));
                    let mut v2 = vld1_u16(p2.add(k));
                    if decorr {
                        v1 = vand_u16(vadd_u16(v1, v0), vmask);
                        v2 = vand_u16(vadd_u16(v2, v0), vmask);
                    }
                    let f0 = vaddq_f32(vm0, vmulq_f32(vcvtq_f32_u32(vmovl_u16(v0)), vs0));
                    let f1 = vaddq_f32(vm1, vmulq_f32(vcvtq_f32_u32(vmovl_u16(v1)), vs1));
                    let f2 = vaddq_f32(vm2, vmulq_f32(vcvtq_f32_u32(vmovl_u16(v2)), vs2));
                    vst3q_f32(tmp.as_mut_ptr(), float32x4x3_t(f0, f1, f2));
                    core::ptr::copy_nonoverlapping(
                        tmp.as_ptr() as *const u8,
                        out.as_mut_ptr().add(k * 12),
                        48,
                    );
                }
                k += 4;
            }
        }
        2 => {
            let vm1 = vdupq_n_f32(mins[1]);
            let vs1 = vdupq_n_f32(scales[1]);
            let p0 = chans[0].as_ptr();
            let p1 = chans[1].as_ptr();
            let mut k = 0usize;
            while k < vec_end {
                let mut tmp = [0.0f32; 8];
                // SAFETY: `k + 4 <= vec_end <= chans[c].len()` and `tmp` holds 8 aligned f32s.
                unsafe {
                    let v0 = vld1_u16(p0.add(k));
                    let v1 = vld1_u16(p1.add(k));
                    let f0 = vaddq_f32(vm0, vmulq_f32(vcvtq_f32_u32(vmovl_u16(v0)), vs0));
                    let f1 = vaddq_f32(vm1, vmulq_f32(vcvtq_f32_u32(vmovl_u16(v1)), vs1));
                    vst2q_f32(tmp.as_mut_ptr(), float32x4x2_t(f0, f1));
                    core::ptr::copy_nonoverlapping(
                        tmp.as_ptr() as *const u8,
                        out.as_mut_ptr().add(k * 8),
                        32,
                    );
                }
                k += 4;
            }
        }
        4 => {
            let vm1 = vdupq_n_f32(mins[1]);
            let vs1 = vdupq_n_f32(scales[1]);
            let vm2 = vdupq_n_f32(mins[2]);
            let vs2 = vdupq_n_f32(scales[2]);
            let vm3 = vdupq_n_f32(mins[3]);
            let vs3 = vdupq_n_f32(scales[3]);
            let p0 = chans[0].as_ptr();
            let p1 = chans[1].as_ptr();
            let p2 = chans[2].as_ptr();
            let p3 = chans[3].as_ptr();
            let mut k = 0usize;
            while k < vec_end {
                let mut tmp = [0.0f32; 16];
                // SAFETY: `k + 4 <= vec_end <= chans[c].len()` and `tmp` holds 16 aligned f32s.
                unsafe {
                    let v0 = vld1_u16(p0.add(k));
                    let mut v1 = vld1_u16(p1.add(k));
                    let mut v2 = vld1_u16(p2.add(k));
                    let v3 = vld1_u16(p3.add(k));
                    if decorr {
                        v1 = vand_u16(vadd_u16(v1, v0), vmask);
                        v2 = vand_u16(vadd_u16(v2, v0), vmask);
                    }
                    let f0 = vaddq_f32(vm0, vmulq_f32(vcvtq_f32_u32(vmovl_u16(v0)), vs0));
                    let f1 = vaddq_f32(vm1, vmulq_f32(vcvtq_f32_u32(vmovl_u16(v1)), vs1));
                    let f2 = vaddq_f32(vm2, vmulq_f32(vcvtq_f32_u32(vmovl_u16(v2)), vs2));
                    let f3 = vaddq_f32(vm3, vmulq_f32(vcvtq_f32_u32(vmovl_u16(v3)), vs3));
                    vst4q_f32(tmp.as_mut_ptr(), float32x4x4_t(f0, f1, f2, f3));
                    core::ptr::copy_nonoverlapping(
                        tmp.as_ptr() as *const u8,
                        out.as_mut_ptr().add(k * 16),
                        64,
                    );
                }
                k += 4;
            }
        }
        1 => {
            let p0 = chans[0].as_ptr();
            let mut k = 0usize;
            while k < vec_end {
                let mut tmp = [0.0f32; 4];
                // SAFETY: `k + 4 <= vec_end <= chans[0].len()`.
                unsafe {
                    let v0 = vld1_u16(p0.add(k));
                    let f0 = vaddq_f32(vm0, vmulq_f32(vcvtq_f32_u32(vmovl_u16(v0)), vs0));
                    vst1q_f32(tmp.as_mut_ptr(), f0);
                    core::ptr::copy_nonoverlapping(
                        tmp.as_ptr() as *const u8,
                        out.as_mut_ptr().add(k * 4),
                        16,
                    );
                }
                k += 4;
            }
        }
        _ => return 0,
    }
    vec_end
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
unsafe fn store_soa3_wasm(
    f0: core::arch::wasm32::v128,
    f1: core::arch::wasm32::v128,
    f2: core::arch::wasm32::v128,
    dst: *mut u8,
) {
    use core::arch::wasm32::*;
    let xy01 = u32x4_shuffle::<0, 4, 1, 5>(f0, f1);
    let out0 = u32x4_shuffle::<0, 1, 4, 2>(xy01, f2);
    let yz1 = u32x4_shuffle::<1, 5, 2, 6>(f1, f2);
    let x2y2 = u32x4_shuffle::<2, 6, 3, 7>(f0, f1);
    let out1 = u32x4_shuffle::<0, 1, 4, 5>(yz1, x2y2);
    let out2 = u32x4_shuffle::<6, 2, 3, 7>(x2y2, f2);
    // SAFETY: Caller guarantees `dst` has at least 48 writable bytes.
    unsafe {
        v128_store(dst as *mut v128, out0);
        v128_store(dst.add(16) as *mut v128, out1);
        v128_store(dst.add(32) as *mut v128, out2);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn dequantize_interleave_wasm(
    chans: [&[u16]; 4],
    mins: &[f32; 4],
    scales: &[f32; 4],
    ncomp: usize,
    count: usize,
    mask: u16,
    decorr: bool,
    out: &mut [u8],
) -> usize {
    use core::arch::wasm32::*;

    if !(1..=4).contains(&ncomp) {
        return 0;
    }
    let vec_end = count & !3;
    let Some(req_out) = vec_end.checked_mul(ncomp).and_then(|v| v.checked_mul(4)) else {
        return 0;
    };
    if vec_end == 0 || out.len() < req_out {
        return 0;
    }
    for ch in chans.iter().take(ncomp) {
        if ch.len() < vec_end {
            return 0;
        }
    }

    let vm0 = f32x4_splat(mins[0]);
    let vs0 = f32x4_splat(scales[0]);
    let vmask = u16x8_splat(mask);

    match ncomp {
        3 => {
            let vm1 = f32x4_splat(mins[1]);
            let vs1 = f32x4_splat(scales[1]);
            let vm2 = f32x4_splat(mins[2]);
            let vs2 = f32x4_splat(scales[2]);
            let p0 = chans[0].as_ptr();
            let p1 = chans[1].as_ptr();
            let p2 = chans[2].as_ptr();
            let dst_base = out.as_mut_ptr();
            let mut k = 0usize;
            while k < vec_end {
                // SAFETY: `k + 4 <= vec_end <= chans[c].len()` and `(k + 4) * 12 <= out.len()`.
                unsafe {
                    let v0 = v128_load64_zero(p0.add(k) as *const u64);
                    let mut v1 = v128_load64_zero(p1.add(k) as *const u64);
                    let mut v2 = v128_load64_zero(p2.add(k) as *const u64);
                    if decorr {
                        v1 = v128_and(u16x8_add(v1, v0), vmask);
                        v2 = v128_and(u16x8_add(v2, v0), vmask);
                    }
                    let f0 = f32x4_add(
                        vm0,
                        f32x4_mul(f32x4_convert_u32x4(u32x4_extend_low_u16x8(v0)), vs0),
                    );
                    let f1 = f32x4_add(
                        vm1,
                        f32x4_mul(f32x4_convert_u32x4(u32x4_extend_low_u16x8(v1)), vs1),
                    );
                    let f2 = f32x4_add(
                        vm2,
                        f32x4_mul(f32x4_convert_u32x4(u32x4_extend_low_u16x8(v2)), vs2),
                    );
                    store_soa3_wasm(f0, f1, f2, dst_base.add(k * 12));
                }
                k += 4;
            }
        }
        2 => {
            let vm1 = f32x4_splat(mins[1]);
            let vs1 = f32x4_splat(scales[1]);
            let p0 = chans[0].as_ptr();
            let p1 = chans[1].as_ptr();
            let dst_base = out.as_mut_ptr();
            let mut k = 0usize;
            while k < vec_end {
                // SAFETY: `k + 4 <= vec_end <= chans[c].len()` and `(k + 4) * 8 <= out.len()`.
                unsafe {
                    let v0 = v128_load64_zero(p0.add(k) as *const u64);
                    let v1 = v128_load64_zero(p1.add(k) as *const u64);
                    let f0 = f32x4_add(
                        vm0,
                        f32x4_mul(f32x4_convert_u32x4(u32x4_extend_low_u16x8(v0)), vs0),
                    );
                    let f1 = f32x4_add(
                        vm1,
                        f32x4_mul(f32x4_convert_u32x4(u32x4_extend_low_u16x8(v1)), vs1),
                    );
                    let out0 = u32x4_shuffle::<0, 4, 1, 5>(f0, f1);
                    let out1 = u32x4_shuffle::<2, 6, 3, 7>(f0, f1);
                    let dst = dst_base.add(k * 8);
                    v128_store(dst as *mut v128, out0);
                    v128_store(dst.add(16) as *mut v128, out1);
                }
                k += 4;
            }
        }
        4 => {
            let vm1 = f32x4_splat(mins[1]);
            let vs1 = f32x4_splat(scales[1]);
            let vm2 = f32x4_splat(mins[2]);
            let vs2 = f32x4_splat(scales[2]);
            let vm3 = f32x4_splat(mins[3]);
            let vs3 = f32x4_splat(scales[3]);
            let p0 = chans[0].as_ptr();
            let p1 = chans[1].as_ptr();
            let p2 = chans[2].as_ptr();
            let p3 = chans[3].as_ptr();
            let dst_base = out.as_mut_ptr();
            let mut k = 0usize;
            while k < vec_end {
                // SAFETY: `k + 4 <= vec_end <= chans[c].len()` and `(k + 4) * 16 <= out.len()`.
                unsafe {
                    let v0 = v128_load64_zero(p0.add(k) as *const u64);
                    let mut v1 = v128_load64_zero(p1.add(k) as *const u64);
                    let mut v2 = v128_load64_zero(p2.add(k) as *const u64);
                    let v3 = v128_load64_zero(p3.add(k) as *const u64);
                    if decorr {
                        v1 = v128_and(u16x8_add(v1, v0), vmask);
                        v2 = v128_and(u16x8_add(v2, v0), vmask);
                    }
                    let f0 = f32x4_add(
                        vm0,
                        f32x4_mul(f32x4_convert_u32x4(u32x4_extend_low_u16x8(v0)), vs0),
                    );
                    let f1 = f32x4_add(
                        vm1,
                        f32x4_mul(f32x4_convert_u32x4(u32x4_extend_low_u16x8(v1)), vs1),
                    );
                    let f2 = f32x4_add(
                        vm2,
                        f32x4_mul(f32x4_convert_u32x4(u32x4_extend_low_u16x8(v2)), vs2),
                    );
                    let f3 = f32x4_add(
                        vm3,
                        f32x4_mul(f32x4_convert_u32x4(u32x4_extend_low_u16x8(v3)), vs3),
                    );
                    let t0 = u32x4_shuffle::<0, 4, 1, 5>(f0, f1);
                    let t1 = u32x4_shuffle::<2, 6, 3, 7>(f0, f1);
                    let t2 = u32x4_shuffle::<0, 4, 1, 5>(f2, f3);
                    let t3 = u32x4_shuffle::<2, 6, 3, 7>(f2, f3);
                    let out0 = u32x4_shuffle::<0, 1, 4, 5>(t0, t2);
                    let out1 = u32x4_shuffle::<2, 3, 6, 7>(t0, t2);
                    let out2 = u32x4_shuffle::<0, 1, 4, 5>(t1, t3);
                    let out3 = u32x4_shuffle::<2, 3, 6, 7>(t1, t3);
                    let dst = dst_base.add(k * 16);
                    v128_store(dst as *mut v128, out0);
                    v128_store(dst.add(16) as *mut v128, out1);
                    v128_store(dst.add(32) as *mut v128, out2);
                    v128_store(dst.add(48) as *mut v128, out3);
                }
                k += 4;
            }
        }
        1 => {
            let p0 = chans[0].as_ptr();
            let dst_base = out.as_mut_ptr();
            let mut k = 0usize;
            while k < vec_end {
                // SAFETY: `k + 4 <= vec_end <= chans[0].len()` and `(k + 4) * 4 <= out.len()`.
                unsafe {
                    let v0 = v128_load64_zero(p0.add(k) as *const u64);
                    let f0 = f32x4_add(
                        vm0,
                        f32x4_mul(f32x4_convert_u32x4(u32x4_extend_low_u16x8(v0)), vs0),
                    );
                    v128_store(dst_base.add(k * 4) as *mut v128, f0);
                }
                k += 4;
            }
        }
        _ => return 0,
    }
    vec_end
}

// ---------------------------------------------------------------------------
// 2. oct_decode_unit (SoA i16 octahedral coords -> AoS unit f32x3 bytes)
// ---------------------------------------------------------------------------

/// Decode octahedral quantized normal pairs `(qx, qy)` into interleaved
/// little-endian unit `f32x3` bytes (`out.len() == qx.len() * 12`).
pub(crate) fn oct_decode_unit(qx: &[i16], qy: &[i16], inv_m: f32, out: &mut [u8]) {
    let count = qx.len();
    assert_eq!(qy.len(), count);
    assert_eq!(Some(out.len()), count.checked_mul(12));
    if count == 0 {
        return;
    }

    let mut done = 0usize;

    #[cfg(target_arch = "x86_64")]
    if has_avx2() && count >= 8 {
        // SAFETY: AVX2 availability verified above; slice bounds checked
        // inside `oct_decode_unit_avx2`.
        done = unsafe { oct_decode_unit_avx2(qx, qy, inv_m, out) };
    }

    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon"
    ))]
    if count >= 4 {
        // SAFETY: NEON is enabled via target_feature; slice bounds checked
        // inside `oct_decode_unit_neon`.
        done = unsafe { oct_decode_unit_neon(qx, qy, inv_m, out) };
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if count >= 4 {
        // SAFETY: simd128 is enabled via target_feature; slice bounds checked
        // inside `oct_decode_unit_wasm`.
        done = unsafe { oct_decode_unit_wasm(qx, qy, inv_m, out) };
    }

    if done < count {
        oct_decode_unit_scalar(&qx[done..], &qy[done..], inv_m, &mut out[done * 12..]);
    }
}

pub(crate) fn oct_decode_unit_scalar(qx: &[i16], qy: &[i16], inv_m: f32, out: &mut [u8]) {
    for ((&x_q, &y_q), dst) in qx.iter().zip(qy.iter()).zip(out.chunks_exact_mut(12)) {
        let (x, y, z) =
            crate::attr_codec::oct_decode_unit_one(i32::from(x_q), i32::from(y_q), inv_m);
        dst[0..4].copy_from_slice(&x.to_le_bytes());
        dst[4..8].copy_from_slice(&y.to_le_bytes());
        dst[8..12].copy_from_slice(&z.to_le_bytes());
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn oct_decode_unit_avx2(qx: &[i16], qy: &[i16], inv_m: f32, out: &mut [u8]) -> usize {
    use core::arch::x86_64::*;

    let count = qx.len().min(qy.len());
    let vec_end = count & !7;
    let Some(req_out) = vec_end.checked_mul(12) else {
        return 0;
    };
    if vec_end == 0 || out.len() < req_out {
        return 0;
    }

    let vinv_m = _mm256_set1_ps(inv_m);
    let vone = _mm256_set1_ps(1.0);
    let vzero = _mm256_setzero_ps();
    let vhalf = _mm256_set1_ps(0.5);
    let vthree_halves = _mm256_set1_ps(1.5);
    let vsign = _mm256_set1_ps(-0.0);

    let px = qx.as_ptr();
    let py = qy.as_ptr();
    let dst_base = out.as_mut_ptr();
    let mut k = 0usize;
    while k < vec_end {
        // SAFETY: `k + 8 <= vec_end <= qx.len(), qy.len()` and `(k + 8) * 12 <= out.len()`.
        unsafe {
            let ix = _mm256_cvtepi16_epi32(_mm_loadu_si128(px.add(k) as *const __m128i));
            let iy = _mm256_cvtepi16_epi32(_mm_loadu_si128(py.add(k) as *const __m128i));
            let mut x = _mm256_mul_ps(_mm256_cvtepi32_ps(ix), vinv_m);
            let mut y = _mm256_mul_ps(_mm256_cvtepi32_ps(iy), vinv_m);
            let abs_x = _mm256_andnot_ps(vsign, x);
            let abs_y = _mm256_andnot_ps(vsign, y);
            let z = _mm256_sub_ps(_mm256_sub_ps(vone, abs_x), abs_y);
            let t = _mm256_max_ps(vzero, _mm256_sub_ps(vzero, z));
            x = _mm256_sub_ps(x, _mm256_or_ps(t, _mm256_and_ps(x, vsign)));
            y = _mm256_sub_ps(y, _mm256_or_ps(t, _mm256_and_ps(y, vsign)));
            let len2 = _mm256_add_ps(
                _mm256_add_ps(_mm256_mul_ps(x, x), _mm256_mul_ps(y, y)),
                _mm256_mul_ps(z, z),
            );
            let r0 = _mm256_rsqrt_ps(len2);
            let r = _mm256_mul_ps(
                r0,
                _mm256_sub_ps(
                    vthree_halves,
                    _mm256_mul_ps(_mm256_mul_ps(vhalf, len2), _mm256_mul_ps(r0, r0)),
                ),
            );
            let nx = _mm256_mul_ps(x, r);
            let ny = _mm256_mul_ps(y, r);
            let nz = _mm256_mul_ps(z, r);
            store_soa3_avx2(nx, ny, nz, dst_base.add(k * 12));
        }
        k += 8;
    }
    vec_end
}

/// Decode AoS octahedral normal pairs `&[[i16; 2]]` directly into interleaved
/// little-endian unit `f32x3` bytes (`out.len() == pairs.len() * 12`).
pub(crate) fn oct_decode_unit_pairs(pairs: &[[i16; 2]], inv_m: f32, out: &mut [u8]) {
    let count = pairs.len();
    assert_eq!(Some(out.len()), count.checked_mul(12));
    if count == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if has_avx2() && count >= 8 {
        // SAFETY: AVX2 availability verified above; bounds checked inside `oct_decode_unit_pairs_avx2`.
        let done = unsafe { oct_decode_unit_pairs_avx2(pairs, inv_m, out) };
        if done < count {
            oct_decode_unit_pairs_scalar(&pairs[done..], inv_m, &mut out[done * 12..]);
        }
        return;
    }

    #[cfg(any(
        all(
            target_arch = "aarch64",
            target_endian = "little",
            target_feature = "neon"
        ),
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    {
        let mut bx = [0i16; 128];
        let mut by = [0i16; 128];
        let mut offset = 0usize;
        while offset < count {
            let len = (count - offset).min(128);
            for (k, &[xq, yq]) in pairs[offset..offset + len].iter().enumerate() {
                bx[k] = xq;
                by[k] = yq;
            }
            oct_decode_unit(
                &bx[..len],
                &by[..len],
                inv_m,
                &mut out[offset * 12..(offset + len) * 12],
            );
            offset += len;
        }
    }
    #[cfg(not(any(
        all(
            target_arch = "aarch64",
            target_endian = "little",
            target_feature = "neon"
        ),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        oct_decode_unit_pairs_scalar(pairs, inv_m, out);
    }
}

#[allow(dead_code)]
pub(crate) fn oct_decode_unit_pairs_scalar(pairs: &[[i16; 2]], inv_m: f32, out: &mut [u8]) {
    for (&[x_q, y_q], dst) in pairs.iter().zip(out.chunks_exact_mut(12)) {
        let (x, y, z) =
            crate::attr_codec::oct_decode_unit_one(i32::from(x_q), i32::from(y_q), inv_m);
        dst[0..4].copy_from_slice(&x.to_le_bytes());
        dst[4..8].copy_from_slice(&y.to_le_bytes());
        dst[8..12].copy_from_slice(&z.to_le_bytes());
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn oct_decode_unit_pairs_avx2(pairs: &[[i16; 2]], inv_m: f32, out: &mut [u8]) -> usize {
    use core::arch::x86_64::*;

    let count = pairs.len();
    let vec_end = count & !7;
    let Some(req_out) = vec_end.checked_mul(12) else {
        return 0;
    };
    if vec_end == 0 || out.len() < req_out {
        return 0;
    }

    let vinv_m = _mm256_set1_ps(inv_m);
    let vone = _mm256_set1_ps(1.0);
    let vzero = _mm256_setzero_ps();
    let vhalf = _mm256_set1_ps(0.5);
    let vthree_halves = _mm256_set1_ps(1.5);
    let vsign = _mm256_set1_ps(-0.0);

    let src = pairs.as_ptr().cast::<u8>();
    let dst_base = out.as_mut_ptr();
    let mut k = 0usize;
    while k < vec_end {
        // SAFETY: `(k + 8) * 4 <= vec_end * 4 <= pairs.len() * 4` and `(k + 8) * 12 <= out.len()`.
        unsafe {
            let v = _mm256_loadu_si256(src.add(k * 4) as *const __m256i);
            let ix = _mm256_srai_epi32::<16>(_mm256_slli_epi32::<16>(v));
            let iy = _mm256_srai_epi32::<16>(v);
            let mut x = _mm256_mul_ps(_mm256_cvtepi32_ps(ix), vinv_m);
            let mut y = _mm256_mul_ps(_mm256_cvtepi32_ps(iy), vinv_m);
            let abs_x = _mm256_andnot_ps(vsign, x);
            let abs_y = _mm256_andnot_ps(vsign, y);
            let z = _mm256_sub_ps(_mm256_sub_ps(vone, abs_x), abs_y);
            let t = _mm256_max_ps(vzero, _mm256_sub_ps(vzero, z));
            x = _mm256_sub_ps(x, _mm256_or_ps(t, _mm256_and_ps(x, vsign)));
            y = _mm256_sub_ps(y, _mm256_or_ps(t, _mm256_and_ps(y, vsign)));
            let len2 = _mm256_add_ps(
                _mm256_add_ps(_mm256_mul_ps(x, x), _mm256_mul_ps(y, y)),
                _mm256_mul_ps(z, z),
            );
            let r0 = _mm256_rsqrt_ps(len2);
            let r = _mm256_mul_ps(
                r0,
                _mm256_sub_ps(
                    vthree_halves,
                    _mm256_mul_ps(_mm256_mul_ps(vhalf, len2), _mm256_mul_ps(r0, r0)),
                ),
            );
            let nx = _mm256_mul_ps(x, r);
            let ny = _mm256_mul_ps(y, r);
            let nz = _mm256_mul_ps(z, r);
            store_soa3_avx2(nx, ny, nz, dst_base.add(k * 12));
        }
        k += 8;
    }
    vec_end
}

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
#[target_feature(enable = "neon")]
unsafe fn oct_decode_unit_neon(qx: &[i16], qy: &[i16], inv_m: f32, out: &mut [u8]) -> usize {
    use core::arch::aarch64::*;

    let count = qx.len().min(qy.len());
    let vec_end = count & !3;
    let Some(req_out) = vec_end.checked_mul(12) else {
        return 0;
    };
    if vec_end == 0 || out.len() < req_out {
        return 0;
    }

    let vinv_m = vdupq_n_f32(inv_m);
    let vone = vdupq_n_f32(1.0);
    let vzero = vdupq_n_f32(0.0);
    let vsign = vdupq_n_u32(0x8000_0000);

    let px = qx.as_ptr();
    let py = qy.as_ptr();
    let mut k = 0usize;
    while k < vec_end {
        let mut tmp = [0.0f32; 12];
        // SAFETY: `k + 4 <= vec_end <= qx.len(), qy.len()` and `(k + 4) * 12 <= out.len()`.
        unsafe {
            let ix = vmovl_s16(vld1_s16(px.add(k)));
            let iy = vmovl_s16(vld1_s16(py.add(k)));
            let mut x = vmulq_f32(vcvtq_f32_s32(ix), vinv_m);
            let mut y = vmulq_f32(vcvtq_f32_s32(iy), vinv_m);
            let z = vsubq_f32(vsubq_f32(vone, vabsq_f32(x)), vabsq_f32(y));
            let t = vmaxq_f32(vzero, vnegq_f32(z));
            let tu = vreinterpretq_u32_f32(t);
            let dx =
                vreinterpretq_f32_u32(vorrq_u32(tu, vandq_u32(vreinterpretq_u32_f32(x), vsign)));
            let dy =
                vreinterpretq_f32_u32(vorrq_u32(tu, vandq_u32(vreinterpretq_u32_f32(y), vsign)));
            x = vsubq_f32(x, dx);
            y = vsubq_f32(y, dy);
            let len2 = vaddq_f32(vaddq_f32(vmulq_f32(x, x), vmulq_f32(y, y)), vmulq_f32(z, z));
            let mut r = vrsqrteq_f32(len2);
            r = vmulq_f32(r, vrsqrtsq_f32(vmulq_f32(len2, r), r));
            r = vmulq_f32(r, vrsqrtsq_f32(vmulq_f32(len2, r), r));
            let nx = vmulq_f32(x, r);
            let ny = vmulq_f32(y, r);
            let nz = vmulq_f32(z, r);
            vst3q_f32(tmp.as_mut_ptr(), float32x4x3_t(nx, ny, nz));
            core::ptr::copy_nonoverlapping(
                tmp.as_ptr() as *const u8,
                out.as_mut_ptr().add(k * 12),
                48,
            );
        }
        k += 4;
    }
    vec_end
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn oct_decode_unit_wasm(qx: &[i16], qy: &[i16], inv_m: f32, out: &mut [u8]) -> usize {
    use core::arch::wasm32::*;

    let count = qx.len().min(qy.len());
    let vec_end = count & !3;
    let Some(req_out) = vec_end.checked_mul(12) else {
        return 0;
    };
    if vec_end == 0 || out.len() < req_out {
        return 0;
    }

    let vinv_m = f32x4_splat(inv_m);
    let vone = f32x4_splat(1.0);
    let vzero = f32x4_splat(0.0);
    let vhalf = f32x4_splat(0.5);
    let vthree_halves = f32x4_splat(1.5);
    let vsign = u32x4_splat(0x8000_0000);
    let vmagic = u32x4_splat(0x5f37_5a86);

    let px = qx.as_ptr();
    let py = qy.as_ptr();
    let dst_base = out.as_mut_ptr();
    let mut k = 0usize;
    while k < vec_end {
        // SAFETY: `k + 4 <= vec_end <= qx.len(), qy.len()` and `(k + 4) * 12 <= out.len()`.
        unsafe {
            let ix = i32x4_extend_low_i16x8(v128_load64_zero(px.add(k) as *const u64));
            let iy = i32x4_extend_low_i16x8(v128_load64_zero(py.add(k) as *const u64));
            let mut x = f32x4_mul(f32x4_convert_i32x4(ix), vinv_m);
            let mut y = f32x4_mul(f32x4_convert_i32x4(iy), vinv_m);
            let z = f32x4_sub(f32x4_sub(vone, f32x4_abs(x)), f32x4_abs(y));
            let t = f32x4_pmax(vzero, f32x4_neg(z));
            x = f32x4_sub(x, v128_or(t, v128_and(x, vsign)));
            y = f32x4_sub(y, v128_or(t, v128_and(y, vsign)));
            let len2 = f32x4_add(f32x4_add(f32x4_mul(x, x), f32x4_mul(y, y)), f32x4_mul(z, z));
            let x2 = f32x4_mul(vhalf, len2);
            let mut r = u32x4_sub(vmagic, u32x4_shr(len2, 1));
            r = f32x4_mul(r, f32x4_sub(vthree_halves, f32x4_mul(x2, f32x4_mul(r, r))));
            r = f32x4_mul(r, f32x4_sub(vthree_halves, f32x4_mul(x2, f32x4_mul(r, r))));
            let nx = f32x4_mul(x, r);
            let ny = f32x4_mul(y, r);
            let nz = f32x4_mul(z, r);
            store_soa3_wasm(nx, ny, nz, dst_base.add(k * 12));
        }
        k += 4;
    }
    vec_end
}

// ---------------------------------------------------------------------------
// 3. stream_vbyte_decode_u32 (SSSE3 pshufb / NEON vqtbl1q_u8 / WASM swizzle)
// ---------------------------------------------------------------------------

/// Decode as many 4-element StreamVByte `u32` groups as safely fit within
/// 16-byte SIMD loads from `payload`. Returns `(groups_decoded, bytes_consumed)`.
/// Any remaining groups (`groups_decoded..ctrl.len()`) are handled by the
/// caller's scalar tail loop.
pub(crate) fn stream_vbyte_decode_u32(
    ctrl: &[u8],
    payload: &[u8],
    out: &mut [u32],
) -> (usize, usize) {
    let max_groups = ctrl.len().min(out.len() / 4);
    if max_groups == 0 || payload.len() < 16 {
        return (0, 0);
    }

    #[cfg(target_arch = "x86_64")]
    if has_ssse3() {
        // SAFETY: SSSE3 availability verified above; slice bounds checked
        // inside `stream_vbyte_decode_u32_ssse3`.
        return unsafe { stream_vbyte_decode_u32_ssse3(&ctrl[..max_groups], payload, out) };
    }

    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon"
    ))]
    {
        // SAFETY: NEON is enabled via target_feature; slice bounds checked
        // inside `stream_vbyte_decode_u32_neon`.
        return unsafe { stream_vbyte_decode_u32_neon(&ctrl[..max_groups], payload, out) };
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        // SAFETY: simd128 is enabled via target_feature; slice bounds checked
        // inside `stream_vbyte_decode_u32_wasm`.
        return unsafe { stream_vbyte_decode_u32_wasm(&ctrl[..max_groups], payload, out) };
    }

    #[allow(unreachable_code)]
    (0, 0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn stream_vbyte_decode_u32_ssse3(
    ctrl: &[u8],
    payload: &[u8],
    out: &mut [u32],
) -> (usize, usize) {
    use core::arch::x86_64::*;

    let max_groups = ctrl.len().min(out.len() / 4);
    let plen = payload.len();
    let pbase = payload.as_ptr();
    let obase = out.as_mut_ptr();
    let mut pos = 0usize;
    let mut g = 0usize;
    while g < max_groups && pos + 16 <= plen {
        let c = ctrl[g] as usize;
        let len = usize::from(SVB_LEN_LUT[c]);
        // SAFETY: `pos + 16 <= plen` and `(g + 1) * 4 <= out.len()`.
        unsafe {
            let raw = _mm_loadu_si128(pbase.add(pos) as *const __m128i);
            let shuf = _mm_loadu_si128(SVB_SHUF_LUT[c].as_ptr() as *const __m128i);
            let vals = _mm_shuffle_epi8(raw, shuf);
            _mm_storeu_si128(obase.add(g * 4) as *mut __m128i, vals);
        }
        pos += len;
        g += 1;
    }
    (g, pos)
}

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
#[target_feature(enable = "neon")]
unsafe fn stream_vbyte_decode_u32_neon(
    ctrl: &[u8],
    payload: &[u8],
    out: &mut [u32],
) -> (usize, usize) {
    use core::arch::aarch64::*;

    let max_groups = ctrl.len().min(out.len() / 4);
    let plen = payload.len();
    let pbase = payload.as_ptr();
    let obase = out.as_mut_ptr();
    let mut pos = 0usize;
    let mut g = 0usize;
    while g < max_groups && pos + 16 <= plen {
        let c = ctrl[g] as usize;
        let len = usize::from(SVB_LEN_LUT[c]);
        // SAFETY: `pos + 16 <= plen` and `(g + 1) * 4 <= out.len()`.
        unsafe {
            let raw = vld1q_u8(pbase.add(pos));
            let shuf = vld1q_u8(SVB_SHUF_LUT[c].as_ptr());
            let vals = vqtbl1q_u8(raw, shuf);
            vst1q_u32(obase.add(g * 4), vreinterpretq_u32_u8(vals));
        }
        pos += len;
        g += 1;
    }
    (g, pos)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn stream_vbyte_decode_u32_wasm(
    ctrl: &[u8],
    payload: &[u8],
    out: &mut [u32],
) -> (usize, usize) {
    use core::arch::wasm32::*;

    let max_groups = ctrl.len().min(out.len() / 4);
    let plen = payload.len();
    let pbase = payload.as_ptr();
    let obase = out.as_mut_ptr();
    let mut pos = 0usize;
    let mut g = 0usize;
    while g < max_groups && pos + 16 <= plen {
        let c = ctrl[g] as usize;
        let len = usize::from(SVB_LEN_LUT[c]);
        // SAFETY: `pos + 16 <= plen` and `(g + 1) * 4 <= out.len()`.
        unsafe {
            let raw = v128_load(pbase.add(pos) as *const v128);
            let shuf = v128_load(SVB_SHUF_LUT[c].as_ptr() as *const v128);
            let vals = i8x16_swizzle(raw, shuf);
            v128_store(obase.add(g * 4) as *mut v128, vals);
        }
        pos += len;
        g += 1;
    }
    (g, pos)
}

// ---------------------------------------------------------------------------
// 4. prefix_sum_u16_wrapping (AVX2 / NEON / WASM simd128)
// ---------------------------------------------------------------------------

/// Widen and unzigzag one byte plane directly into a wrapping prefix
/// scan. No intermediate residual buffer is needed.
#[cfg(target_arch = "x86_64")]
pub(crate) fn prefix_bytes(src: &[u8], init: u16, dst: &mut [u16]) -> Option<u16> {
    assert_eq!(src.len(), dst.len());
    #[cfg(feature = "std")]
    let supported = std::is_x86_feature_detected!("sse4.1");
    #[cfg(not(feature = "std"))]
    let supported = cfg!(target_feature = "sse4.1");
    if !supported || src.len() < 8 {
        return None;
    }
    // SAFETY: SSE4.1 checked above, input and output lengths match.
    Some(unsafe { prefix_bytes_sse41(src, init, dst) })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn prefix_bytes_sse41(src: &[u8], init: u16, dst: &mut [u16]) -> u16 {
    use core::arch::x86_64::*;
    let mut carry = _mm_set1_epi16(init as i16);
    for (s, d) in src.chunks_exact(8).zip(dst.chunks_exact_mut(8)) {
        // SAFETY: s contains exactly eight bytes and d eight u16 values.
        unsafe {
            let z = _mm_cvtepu8_epi16(_mm_loadl_epi64(s.as_ptr().cast()));
            let sign = _mm_srai_epi16::<15>(_mm_slli_epi16::<15>(z));
            let mut v = _mm_xor_si128(sign, _mm_srli_epi16::<1>(z));
            v = _mm_add_epi16(v, _mm_slli_si128::<2>(v));
            v = _mm_add_epi16(v, _mm_slli_si128::<4>(v));
            v = _mm_add_epi16(v, _mm_slli_si128::<8>(v));
            _mm_storeu_si128(d.as_mut_ptr().cast(), _mm_add_epi16(v, carry));
            carry = _mm_add_epi16(carry, _mm_shuffle_epi8(v, _mm_set1_epi16(0x0f0e)));
        }
    }
    let mut acc = _mm_extract_epi16::<0>(carry) as u16;
    let tail = src.len() & !7;
    for (&z, d) in src[tail..].iter().zip(&mut dst[tail..]) {
        acc = acc.wrapping_add(crate::int_codec::unzigzag_u32(u32::from(z)) as u16);
        *d = acc;
    }
    acc
}

/// In-place wrapping inclusive prefix sum over `u16` values starting from `init`:
/// `vals[0] = init.wrapping_add(vals[0])`, `vals[i] = vals[i - 1].wrapping_add(vals[i])`.
/// Returns the final running sum (`init` if `vals.is_empty()`).
pub(crate) fn prefix_sum_u16_wrapping(vals: &mut [u16], init: u16) -> u16 {
    if vals.is_empty() {
        return init;
    }

    let mut done = 0usize;
    let mut acc = init;

    #[cfg(target_arch = "x86_64")]
    if has_avx2() && vals.len() >= 16 {
        // SAFETY: AVX2 availability verified above; slice bounds checked
        // inside `prefix_sum_u16_wrapping_avx2`.
        (done, acc) = unsafe { prefix_sum_u16_wrapping_avx2(vals, init) };
    }

    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon"
    ))]
    if vals.len() >= 8 {
        // SAFETY: NEON is enabled via target_feature; slice bounds checked
        // inside `prefix_sum_u16_wrapping_neon`.
        (done, acc) = unsafe { prefix_sum_u16_wrapping_neon(vals, init) };
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if vals.len() >= 8 {
        // SAFETY: simd128 is enabled via target_feature; slice bounds checked
        // inside `prefix_sum_u16_wrapping_wasm`.
        (done, acc) = unsafe { prefix_sum_u16_wrapping_wasm(vals, init) };
    }

    if done < vals.len() {
        acc = prefix_sum_u16_wrapping_scalar(&mut vals[done..], acc);
    }
    acc
}

pub(crate) fn prefix_sum_u16_wrapping_scalar(vals: &mut [u16], mut acc: u16) -> u16 {
    for slot in vals {
        acc = acc.wrapping_add(*slot);
        *slot = acc;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn prefix_sum_u16_wrapping_avx2(vals: &mut [u16], init: u16) -> (usize, u16) {
    use core::arch::x86_64::*;

    let vec_end = vals.len() & !15;
    if vec_end == 0 {
        return (0, init);
    }

    let shuf_last_128 = _mm_setr_epi8(
        14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15,
    );
    let zero = _mm256_setzero_si256();
    let mut carry = _mm256_set1_epi16(init as i16);
    let ptr = vals.as_mut_ptr();
    let mut k = 0usize;
    while k < vec_end {
        // SAFETY: `k + 16 <= vec_end <= vals.len()`, so `ptr.add(k)` is valid for
        // unaligned 32-byte loads and stores within `vals`.
        unsafe {
            let mut v = _mm256_loadu_si256(ptr.add(k) as *const __m256i);
            v = _mm256_add_epi16(v, _mm256_slli_si256::<2>(v));
            v = _mm256_add_epi16(v, _mm256_slli_si256::<4>(v));
            v = _mm256_add_epi16(v, _mm256_slli_si256::<8>(v));
            // Propagate low-128 total (lane 7) into all 8 u16 lanes of high-128.
            let lo_total = _mm_shuffle_epi8(_mm256_castsi256_si128(v), shuf_last_128);
            let hi_carry = _mm256_inserti128_si256::<1>(zero, lo_total);
            let v_full = _mm256_add_epi16(v, hi_carry);
            // Total of all 16 elements (lane 15 of v_full), independent of `carry`.
            let total_128 = _mm_shuffle_epi8(_mm256_extracti128_si256::<1>(v_full), shuf_last_128);
            let total_256 = _mm256_broadcastsi128_si256(total_128);
            let out_v = _mm256_add_epi16(v_full, carry);
            _mm256_storeu_si256(ptr.add(k) as *mut __m256i, out_v);
            carry = _mm256_add_epi16(carry, total_256);
        }
        k += 16;
    }
    let final_acc = _mm_extract_epi16::<0>(_mm256_castsi256_si128(carry)) as u16;
    (vec_end, final_acc)
}

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
#[target_feature(enable = "neon")]
unsafe fn prefix_sum_u16_wrapping_neon(vals: &mut [u16], init: u16) -> (usize, u16) {
    use core::arch::aarch64::*;

    let vec_end = vals.len() & !7;
    if vec_end == 0 {
        return (0, init);
    }

    let zero = vdupq_n_u16(0);
    let mut carry = vdupq_n_u16(init);
    let ptr = vals.as_mut_ptr();
    let mut k = 0usize;
    while k < vec_end {
        // SAFETY: `k + 8 <= vec_end <= vals.len()`, so `ptr.add(k)` is valid for
        // 16-byte loads and stores within `vals`.
        unsafe {
            let mut v = vld1q_u16(ptr.add(k));
            v = vaddq_u16(v, vextq_u16::<7>(zero, v));
            v = vaddq_u16(v, vextq_u16::<6>(zero, v));
            v = vaddq_u16(v, vextq_u16::<4>(zero, v));
            let out_v = vaddq_u16(v, carry);
            vst1q_u16(ptr.add(k), out_v);
            let total = vdupq_laneq_u16::<7>(v);
            carry = vaddq_u16(carry, total);
        }
        k += 8;
    }
    let final_acc = vgetq_lane_u16::<0>(carry);
    (vec_end, final_acc)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn prefix_sum_u16_wrapping_wasm(vals: &mut [u16], init: u16) -> (usize, u16) {
    use core::arch::wasm32::*;

    let vec_end = vals.len() & !7;
    if vec_end == 0 {
        return (0, init);
    }

    let zero = i16x8_splat(0);
    let mut carry = u16x8_splat(init);
    let ptr = vals.as_mut_ptr();
    let mut k = 0usize;
    while k < vec_end {
        // SAFETY: `k + 8 <= vec_end <= vals.len()`, so `ptr.add(k)` is valid for
        // 16-byte unaligned loads and stores within `vals`.
        unsafe {
            let mut v = v128_load(ptr.add(k) as *const v128);
            v = i16x8_add(v, i16x8_shuffle::<8, 0, 1, 2, 3, 4, 5, 6>(v, zero));
            v = i16x8_add(v, i16x8_shuffle::<8, 8, 0, 1, 2, 3, 4, 5>(v, zero));
            v = i16x8_add(v, i16x8_shuffle::<8, 8, 8, 8, 0, 1, 2, 3>(v, zero));
            let out_v = i16x8_add(v, carry);
            v128_store(ptr.add(k) as *mut v128, out_v);
            let total = i16x8_shuffle::<7, 7, 7, 7, 7, 7, 7, 7>(v, v);
            carry = i16x8_add(carry, total);
        }
        k += 8;
    }
    let final_acc = u16x8_extract_lane::<0>(carry);
    (vec_end, final_acc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    #[test]
    fn unzigzag4_simd_parity() {
        let data: Vec<u8> = (0..=1024).map(|i| (i * 197 + i / 256) as u8).collect();
        let src = [&data[1..], &data[257..], &data[513..], &data[769..]];
        for len in [0, 1, 15, 16, 17, 127, 255, 256] {
            let mut out = vec![[0u8; 4]; len];
            unzigzag4(src, &mut out);
            for (i, tuple) in out.iter().enumerate() {
                for c in 0..4 {
                    assert_eq!(
                        tuple[c],
                        crate::int_codec::unzigzag_u32(u32::from(src[c][i])) as u8
                    );
                }
            }
        }
    }

    #[test]
    fn dequantize_interleave_simd_matches_scalar_all_lengths_and_modes() {
        let mins = [-3.25f32, 0.5, -12.75, 1.0];
        let maxs = [4.75f32, 9.5, 20.25, 2.0];

        for quant_bits in [12u8, 14, 16] {
            let qmax = (1u32 << quant_bits) - 1;
            let mask = qmax as u16;
            let mut scales = [0.0f32; 4];
            for c in 0..4 {
                scales[c] = (((maxs[c] as f64) - (mins[c] as f64)) / (qmax as f64)) as f32;
            }

            for ncomp in 1..=4usize {
                let decorr_modes: &[bool] = if ncomp >= 3 { &[false, true] } else { &[false] };
                for &decorr in decorr_modes {
                    for count in 0..=131usize {
                        let c0: Vec<u16> = (0..count)
                            .map(|k| ((k.wrapping_mul(317).wrapping_add(13)) as u16) & mask)
                            .collect();
                        let c1: Vec<u16> = (0..count)
                            .map(|k| ((k.wrapping_mul(521).wrapping_add(7)) as u16) & mask)
                            .collect();
                        let c2: Vec<u16> = (0..count)
                            .map(|k| ((k.wrapping_mul(997).wrapping_add(29)) as u16) & mask)
                            .collect();
                        let c3: Vec<u16> = (0..count)
                            .map(|k| ((k.wrapping_mul(131).wrapping_add(3)) as u16) & mask)
                            .collect();
                        let chans = [c0.as_slice(), c1.as_slice(), c2.as_slice(), c3.as_slice()];

                        let mut got = vec![0u8; count * ncomp * 4];
                        let mut expected = vec![0u8; count * ncomp * 4];
                        dequantize_interleave(
                            chans, &mins, &scales, ncomp, count, mask, decorr, &mut got,
                        );
                        dequantize_interleave_scalar(
                            chans,
                            &mins,
                            &scales,
                            ncomp,
                            count,
                            mask,
                            decorr,
                            &mut expected,
                        );
                        assert_eq!(
                            got, expected,
                            "dequantize mismatch: bits={quant_bits} ncomp={ncomp} decorr={decorr} count={count}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn oct_decode_unit_simd_matches_scalar_all_lengths_and_quadrants() {
        for oct_bits in [8u8, 10] {
            let m = (1i32 << (oct_bits - 1)) - 1;
            let inv_m = 1.0f32 / (m as f32);

            for count in 0..=131usize {
                let mut qx = Vec::with_capacity(count);
                let mut qy = Vec::with_capacity(count);
                for k in 0..count {
                    // Cover all 4 quadrants, fold seams (|x|+|y| > 1), poles, and zero coords.
                    let (x, y) = match k % 9 {
                        0 => (0, 0),
                        1 => (m, 0),
                        2 => (-m, 0),
                        3 => (0, m),
                        4 => (0, -m),
                        5 => (m, m),
                        6 => (m, -m),
                        7 => (-m, m),
                        _ => {
                            let sx = if (k & 1) == 0 { 1 } else { -1 };
                            let sy = if (k & 2) == 0 { 1 } else { -1 };
                            let ax = ((k * 37) as i32) % (m + 1);
                            let ay = ((k * 53 + 11) as i32) % (m + 1);
                            (sx * ax, sy * ay)
                        }
                    };
                    qx.push(x as i16);
                    qy.push(y as i16);
                }

                let mut got = vec![0u8; count * 12];
                let mut expected = vec![0u8; count * 12];
                oct_decode_unit(&qx, &qy, inv_m, &mut got);
                oct_decode_unit_scalar(&qx, &qy, inv_m, &mut expected);

                for (idx, (g, e)) in got
                    .chunks_exact(4)
                    .zip(expected.chunks_exact(4))
                    .enumerate()
                {
                    let gf = f32::from_le_bytes(g.try_into().unwrap());
                    let ef = f32::from_le_bytes(e.try_into().unwrap());
                    assert!(
                        (gf - ef).abs() < 1e-5,
                        "oct mismatch bits={oct_bits} count={count} elem={idx}: simd={gf} scalar={ef}"
                    );
                }
            }
        }
    }

    #[test]
    fn stream_vbyte_decode_u32_simd_matches_scalar_all_ctrl_and_lengths() {
        // Test all 256 control byte combinations first.
        let mut all_vals = Vec::with_capacity(256 * 4);
        for c in 0..256usize {
            for lane in 0..4usize {
                let code = (c >> (lane * 2)) & 3;
                let v: u32 = match code {
                    0 => ((c + lane * 17) & 0xFF) as u32,
                    1 => 0x0100 | (((c * 13 + lane) & 0xFEFF) as u32),
                    2 => 0x0012_0000 | (((c * 257 + lane) & 0xFFFF) as u32),
                    _ => 0x89AB_0000 | (((c * 521 + lane) & 0xFFFF) as u32),
                };
                all_vals.push(v);
            }
        }

        // Verify exact parity across lengths 0..=131 (plus full 1024-value all-ctrl stream).
        for count in (0..=131usize).chain(core::iter::once(all_vals.len())) {
            let vals = &all_vals[..count];
            let full_groups = count / 4;
            let mut ctrl = vec![0u8; full_groups];
            let mut payload = Vec::new();
            for g in 0..full_groups {
                let mut cb = 0u8;
                for lane in 0..4 {
                    let v = vals[g * 4 + lane];
                    let code: u8 = if v <= 0xFF {
                        0
                    } else if v <= 0xFFFF {
                        1
                    } else if v <= 0x00FF_FFFF {
                        2
                    } else {
                        3
                    };
                    cb |= code << (lane * 2);
                    let bytes = v.to_le_bytes();
                    payload.extend_from_slice(&bytes[..=usize::from(code)]);
                }
                ctrl[g] = cb;
            }

            let mut out = vec![0u32; full_groups * 4];
            let (done_groups, consumed) = stream_vbyte_decode_u32(&ctrl, &payload, &mut out);
            assert!(done_groups <= full_groups);
            assert!(consumed <= payload.len());
            assert_eq!(&out[..done_groups * 4], &vals[..done_groups * 4]);

            // Verify consumed byte count matches sum of SVB_LEN_LUT for done_groups.
            let expect_consumed: usize = ctrl[..done_groups]
                .iter()
                .map(|&c| usize::from(SVB_LEN_LUT[c as usize]))
                .sum();
            assert_eq!(consumed, expect_consumed);

            // On x86_64/aarch64/wasm32+simd128 with long streams, confirm SIMD actually ran.
            #[cfg(all(target_arch = "x86_64", feature = "std"))]
            if count == all_vals.len() && std::is_x86_feature_detected!("ssse3") {
                assert!(done_groups >= 250);
            }
        }
    }

    #[test]
    fn prefix_sum_u16_wrapping_simd_matches_scalar_all_lengths() {
        for init in [0u16, 1, 0x00FF, 0x7FFF, 0x8000, 0xFFFE, 0xFFFF] {
            for len in 0..=260usize {
                for pat in 0..4usize {
                    let input: Vec<u16> = (0..len)
                        .map(|k| match pat {
                            0 => ((k.wrapping_mul(1313).wrapping_add(73)) ^ (k << 5)) as u16,
                            1 => u16::MAX,
                            2 => {
                                if (k & 1) == 0 {
                                    0x7FFF
                                } else {
                                    0x8001
                                }
                            }
                            _ => (k as u16).wrapping_mul(257).wrapping_add(init),
                        })
                        .collect();

                    let mut got = input.clone();
                    let mut expected = input;
                    let got_acc = prefix_sum_u16_wrapping(&mut got, init);
                    let exp_acc = prefix_sum_u16_wrapping_scalar(&mut expected, init);
                    assert_eq!(
                        got, expected,
                        "prefix_sum_u16_wrapping mismatch init={init:#x} len={len} pat={pat}"
                    );
                    assert_eq!(
                        got_acc, exp_acc,
                        "prefix_sum_u16_wrapping acc mismatch init={init:#x} len={len} pat={pat}"
                    );
                }
            }
        }
    }

    #[test]
    fn dequantize_aos_simd_matches_scalar_all_modes_and_lengths() {
        let mins = [-12.5f32, 0.25, 100.0, -0.5];
        let scales = [0.00125f32, 0.0005, 0.0025, 0.000125];
        for &mask in &[0xFFFFu16, 0x3FFFu16, 0x0FFFu16] {
            for count in [0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 35, 67] {
                // N = 1
                let q1: Vec<[u16; 1]> = (0..count)
                    .map(|k| [((k * 317 + 19) as u16) & mask])
                    .collect();
                let mut got = vec![0u8; count * 4];
                let mut exp = vec![0u8; count * 4];
                dequantize_aos::<1>(&q1, &mins, &scales, mask, false, &mut got);
                dequantize_aos_scalar::<1>(&q1, &mins, &scales, mask, false, &mut exp);
                assert_eq!(got, exp, "dequantize_aos N=1 count={count} mask={mask:#x}");

                // N = 2
                let q2: Vec<[u16; 2]> = (0..count)
                    .map(|k| {
                        [
                            ((k * 317 + 19) as u16) & mask,
                            ((k * 733 + 5) as u16) & mask,
                        ]
                    })
                    .collect();
                let mut got = vec![0u8; count * 8];
                let mut exp = vec![0u8; count * 8];
                dequantize_aos::<2>(&q2, &mins, &scales, mask, false, &mut got);
                dequantize_aos_scalar::<2>(&q2, &mins, &scales, mask, false, &mut exp);
                assert_eq!(got, exp, "dequantize_aos N=2 count={count} mask={mask:#x}");

                // N = 3 (plain and decorr)
                let q3: Vec<[u16; 3]> = (0..count)
                    .map(|k| {
                        [
                            ((k * 317 + 19) as u16) & mask,
                            ((k * 733 + 5) as u16) & mask,
                            ((k * 1013 + 71) as u16) & mask,
                        ]
                    })
                    .collect();
                for decorr in [false, true] {
                    let mut got = vec![0u8; count * 12];
                    let mut exp = vec![0u8; count * 12];
                    dequantize_aos::<3>(&q3, &mins, &scales, mask, decorr, &mut got);
                    dequantize_aos_scalar::<3>(&q3, &mins, &scales, mask, decorr, &mut exp);
                    assert_eq!(
                        got, exp,
                        "dequantize_aos N=3 decorr={decorr} count={count} mask={mask:#x}"
                    );
                }

                // N = 4 (plain and decorr)
                let q4: Vec<[u16; 4]> = (0..count)
                    .map(|k| {
                        [
                            ((k * 317 + 19) as u16) & mask,
                            ((k * 733 + 5) as u16) & mask,
                            ((k * 1013 + 71) as u16) & mask,
                            ((k * 521 + 3) as u16) & mask,
                        ]
                    })
                    .collect();
                for decorr in [false, true] {
                    let mut got = vec![0u8; count * 16];
                    let mut exp = vec![0u8; count * 16];
                    dequantize_aos::<4>(&q4, &mins, &scales, mask, decorr, &mut got);
                    dequantize_aos_scalar::<4>(&q4, &mins, &scales, mask, decorr, &mut exp);
                    assert_eq!(
                        got, exp,
                        "dequantize_aos N=4 decorr={decorr} count={count} mask={mask:#x}"
                    );
                }
            }
        }
    }

    #[test]
    fn oct_decode_unit_pairs_simd_matches_scalar() {
        for &m in &[127i16, 511i16] {
            let inv_m = 1.0f32 / (m as f32);
            for count in [0usize, 1, 3, 4, 7, 8, 9, 15, 16, 17, 35, 131] {
                let pairs: Vec<[i16; 2]> = (0..count)
                    .map(|k| {
                        let a = ((k as i32 * 97) % (2 * i32::from(m) + 1)) - i32::from(m);
                        let b = ((k as i32 * 193 + 17) % (2 * i32::from(m) + 1)) - i32::from(m);
                        [a as i16, b as i16]
                    })
                    .collect();
                let mut got = vec![0u8; count * 12];
                let mut exp = vec![0u8; count * 12];
                oct_decode_unit_pairs(&pairs, inv_m, &mut got);
                oct_decode_unit_pairs_scalar(&pairs, inv_m, &mut exp);
                for (i, (g, e)) in got.chunks_exact(4).zip(exp.chunks_exact(4)).enumerate() {
                    let gf = f32::from_le_bytes(g.try_into().unwrap());
                    let ef = f32::from_le_bytes(e.try_into().unwrap());
                    assert!(
                        (gf - ef).abs() <= 1e-5,
                        "oct_decode_unit_pairs mismatch m={m} count={count} f={i}: {gf} vs {ef}"
                    );
                }
            }
        }
    }
}
