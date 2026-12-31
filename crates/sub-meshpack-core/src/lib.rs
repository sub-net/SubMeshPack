//! SubMeshPack (SMP4): `#![no_std]` + `alloc` GLB mesh + scene codec.
//!
//! Pairs Recoil decoder-adaptive interleaved rANS (`arxiv:2306.12141`,
//! `arxiv:1402.3392`), meshlet generalized triangle-strip index coding
//! (`arxiv:2404.06359`), selectable `12..=16`-bit position quantization with
//! optional crack-free global-grid bounds, selectable 8-bit (`oct8`) or 10-bit
//! (`oct10`) octahedral unit normals, and lossless integer attributes.

#![no_std]
#![cfg_attr(not(feature = "simd"), forbid(unsafe_code))]
#![cfg_attr(feature = "simd", deny(unsafe_op_in_unsafe_fn))]
extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

pub mod attr_codec;
pub mod codec;
pub mod glb;
pub mod glb_out;
pub mod gpu_meshlet;
pub mod index_codec;
pub mod int_codec;
pub mod json;
pub mod rans;
#[cfg(feature = "simd")]
pub mod simd;

pub use attr_codec::{AttrEncodeOptions, GlobalGridAabb, NormalPrecision};
pub use codec::{
    compare_quant, crc32c, decode, decode_gpu_meshlets, decode_quantized, decode_smp_header,
    decode_smp_prim_buffers, decode_smp_prim_buffers_at, decode_with_scene, encode,
    encode_gpu_meshlets, encode_with_options, index_prim_offsets, read_header, DecodedMesh,
    DecodedPrimBuffers, EncodeOptions, HeaderInfo, QuantError, QuantizedAttr, QuantizedAttrData,
    QuantizedMesh, QuantizedPrim, SmpHeader, FLAG_GLOBAL_GRID, FLAG_GPU_MESHLETS, FLAG_HAS_SCENE,
    FLAG_RECOIL_SPLITS, FLAG_SCENE_JSON_COMPRESSED, HEADER_LEN, MAGIC, MAX_DECODE_BYTES, VERSION,
};
#[cfg(feature = "std")]
pub use codec::{decode_phase_stats, DecodePhaseStats};
pub use glb::{parse_glb, AttrStream, GlbMesh, PrimBinding, PrimMesh, SceneSkeleton, SceneStats};
pub use glb_out::write_glb;
pub use gpu_meshlet::{
    build_gpu_meshlets, build_gpu_meshlets_with_grid, cull_meshlet, decode_gpu_meshlet_pack,
    decode_gpu_meshlets_cpu, encode_gpu_meshlet_pack, validate_gpu_meshlet_pack, GpuMeshletDesc,
    GpuMeshletPack, GPU_MESHLET_MAX_TRIS, GPU_MESHLET_MAX_VERTS,
};
pub use index_codec::IndexMode;
pub use rans::RecoilConfig;

/// Pack a GLB into an SMP4 stream with default options (mesh + full scene skeleton).
pub fn pack_glb(glb: &[u8]) -> Result<alloc::vec::Vec<u8>, &'static str> {
    pack_glb_with_options(glb, &EncodeOptions::default())
}

/// Pack a GLB into an SMP4 stream with explicit [`EncodeOptions`].
pub fn pack_glb_with_options(
    glb: &[u8],
    opts: &EncodeOptions,
) -> Result<alloc::vec::Vec<u8>, &'static str> {
    let mesh = parse_glb(glb)?;
    encode_with_options(&mesh, opts)
}

/// Unpack an SMP4 stream into a glTF 2.0 GLB (preserving full scene when present).
pub fn unpack_glb(smp: &[u8]) -> Result<alloc::vec::Vec<u8>, &'static str> {
    let decoded = decode_with_scene(smp)?;
    write_glb(&decoded)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;
    use alloc::string::String;
    use alloc::vec;
    use alloc::vec::Vec;

    fn make_glb(json: &str, bin: &[u8]) -> Vec<u8> {
        let jbytes = json.as_bytes();
        let jpad = (4 - (jbytes.len() % 4)) % 4;
        let bpad = (4 - (bin.len() % 4)) % 4;
        let jlen = jbytes.len() + jpad;
        let blen = bin.len() + bpad;
        let total = 12 + 8 + jlen + 8 + blen;
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(jlen as u32).to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(jbytes);
        out.extend(core::iter::repeat_n(b' ', jpad));
        out.extend_from_slice(&(blen as u32).to_le_bytes());
        out.extend_from_slice(b"BIN\0");
        out.extend_from_slice(bin);
        out.extend(core::iter::repeat_n(0u8, bpad));
        out
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn make_mesh_from_prims(prims: Vec<PrimMesh>) -> GlbMesh {
        GlbMesh {
            file_bytes: 0,
            json_bytes: 0,
            bin_bytes: 0,
            image_bytes: 0,
            mesh_bytes: 0,
            other_view_bytes: 0,
            scene_stats: SceneStats::default(),
            prims,
            scene: None,
        }
    }

    fn stamp_header_crc(hdr: &mut [u8]) {
        let c = crc32c(&hdr[0..28]);
        hdr[28..32].copy_from_slice(&c.to_le_bytes());
    }

    #[test]
    fn crc32c_known_vector() {
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
    }

    #[test]
    fn reject_malformed_smp4_headers() {
        // Too short / wrong magic (including old SMP1 and SMP3).
        assert_eq!(decode(b"SMP1\x02\x01\0\0\0\0").unwrap_err(), "magic");
        let mut old_smp3 = vec![0u8; HEADER_LEN];
        old_smp3[0..4].copy_from_slice(b"SMP3");
        assert_eq!(read_header(&old_smp3).unwrap_err(), "magic");
        assert_eq!(read_header(b"SMP4").unwrap_err(), "magic");

        // Valid magic, bad CRC32C.
        let mut hdr = vec![0u8; HEADER_LEN];
        hdr[0..4].copy_from_slice(MAGIC);
        hdr[4] = VERSION;
        hdr[6] = 16;
        hdr[7] = 10;
        stamp_header_crc(&mut hdr);
        assert!(read_header(&hdr).is_ok());

        hdr[28] ^= 0x01;
        assert_eq!(read_header(&hdr).unwrap_err(), "header crc");
        hdr[28] ^= 0x01;

        // Bad version.
        hdr[4] = 99;
        stamp_header_crc(&mut hdr);
        assert_eq!(read_header(&hdr).unwrap_err(), "version");
        hdr[4] = VERSION;

        // Bad flags.
        hdr[5] = 0x80;
        stamp_header_crc(&mut hdr);
        assert_eq!(read_header(&hdr).unwrap_err(), "flags");

        // SCENE_JSON_COMPRESSED without HAS_SCENE.
        hdr[5] = FLAG_SCENE_JSON_COMPRESSED;
        stamp_header_crc(&mut hdr);
        assert_eq!(read_header(&hdr).unwrap_err(), "flags");
        hdr[5] = 0;

        // Bad pos_bits and normal_bits.
        hdr[6] = 11;
        stamp_header_crc(&mut hdr);
        assert_eq!(read_header(&hdr).unwrap_err(), "pos bits");
        hdr[6] = 17;
        stamp_header_crc(&mut hdr);
        assert_eq!(read_header(&hdr).unwrap_err(), "pos bits");
        hdr[6] = 16;

        hdr[7] = 9;
        stamp_header_crc(&mut hdr);
        assert_eq!(read_header(&hdr).unwrap_err(), "normal bits");
        hdr[7] = 10;

        // scene_len > 0 without HAS_SCENE.
        hdr[20..28].copy_from_slice(&1u64.to_le_bytes());
        stamp_header_crc(&mut hdr);
        assert_eq!(read_header(&hdr).unwrap_err(), "scene len");

        // Length overflow.
        hdr[5] = FLAG_HAS_SCENE;
        hdr[12..20].copy_from_slice(&u64::MAX.to_le_bytes());
        stamp_header_crc(&mut hdr);
        assert_eq!(read_header(&hdr).unwrap_err(), "smp len");

        // Crafted nprims = u32::MAX with 0 mesh bytes must reject before allocating.
        hdr[5] = 0;
        hdr[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        hdr[12..20].copy_from_slice(&0u64.to_le_bytes());
        hdr[20..28].copy_from_slice(&0u64.to_le_bytes());
        stamp_header_crc(&mut hdr);
        assert_eq!(decode(&hdr).unwrap_err(), "nprims");
    }

    #[test]
    fn json_utf8_surrogates_depth_and_roundtrip_write() {
        let src = r#"{"name":"café 日本語 \u00e9 \uD83D\uDE80 🚀","n":5126,"f":1.25,"z":-0.0,"ok":true,"nil":null}"#;
        let parsed = json::parse_json(src.as_bytes()).expect("valid utf8 json");
        assert_eq!(
            parsed.get("name").and_then(json::Json::as_str),
            Some("café 日本語 é 🚀 🚀")
        );

        let mut serialized = String::new();
        json::write_json(&parsed, &mut serialized);
        assert!(serialized.contains("\"n\":5126"));
        assert!(!serialized.contains("5126.0"));
        assert!(serialized.contains("\"z\":0"));
        let reparsed = json::parse_json(serialized.as_bytes()).expect("reparse written json");
        assert_eq!(
            reparsed.get("name").and_then(json::Json::as_str),
            Some("café 日本語 é 🚀 🚀")
        );
        assert_eq!(reparsed.get("n").and_then(json::Json::as_u32), Some(5126));

        assert_eq!(json::parse_json(b"\"\xff\"").unwrap_err(), "utf8");
        assert_eq!(
            json::parse_json(br#""\uD800""#).unwrap_err(),
            "bad surrogate"
        );
        assert_eq!(
            json::parse_json(br#""\uDC00""#).unwrap_err(),
            "bad surrogate"
        );

        let mut deep_arr = String::new();
        for _ in 0..65 {
            deep_arr.push('[');
        }
        for _ in 0..65 {
            deep_arr.push(']');
        }
        assert_eq!(
            json::parse_json(deep_arr.as_bytes()).unwrap_err(),
            "json depth"
        );
    }

    #[test]
    fn typed_integer_attributes_and_zero_count_and_non_finite() {
        let pos = f32_bytes(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        let joints: Vec<u8> = vec![0, 1, 2, 0, 1, 2, 0, 0, 2, 0, 1, 3];
        let weights: Vec<u8> = [
            65535u16, 0, 0, 0, 32768, 32767, 0, 0, 16384, 16384, 32767, 0,
        ]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
        let colors: Vec<u8> = vec![255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255];
        let idx = vec![0u8, 1, 2];

        let mesh = make_mesh_from_prims(vec![PrimMesh {
            vertex_count: 3,
            index_count: 3,
            index_comp_type: 5121,
            mode: 4,
            attrs: vec![
                AttrStream {
                    name: String::from("POSITION"),
                    comp_type: 5126,
                    ncomp: 3,
                    normalized: false,
                    count: 3,
                    bytes: pos,
                },
                AttrStream {
                    name: String::from("JOINTS_0"),
                    comp_type: 5121,
                    ncomp: 4,
                    normalized: false,
                    count: 3,
                    bytes: joints.clone(),
                },
                AttrStream {
                    name: String::from("WEIGHTS_0"),
                    comp_type: 5123,
                    ncomp: 4,
                    normalized: true,
                    count: 3,
                    bytes: weights.clone(),
                },
                AttrStream {
                    name: String::from("COLOR_0"),
                    comp_type: 5121,
                    ncomp: 4,
                    normalized: true,
                    count: 3,
                    bytes: colors.clone(),
                },
            ],
            indices: idx.clone(),
        }]);

        let smp = encode(&mesh).expect("encode skinned");
        let dec = decode(&smp).expect("decode skinned");
        let err = compare_quant(&mesh, &dec).expect("compare");
        assert!(err.counts_ok);
        assert!(err.indices_ok);
        assert!(err.int_attrs_ok);
        assert_eq!(dec.prims[0].attrs[1].bytes, joints);
        assert_eq!(dec.prims[0].attrs[2].bytes, weights);
        assert!(dec.prims[0].attrs[2].normalized);
        assert_eq!(dec.prims[0].attrs[3].bytes, colors);

        // Non-finite f32 rejected.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let bad_mesh = make_mesh_from_prims(vec![PrimMesh {
                vertex_count: 1,
                index_count: 0,
                index_comp_type: 0,
                mode: 4,
                attrs: vec![AttrStream {
                    name: String::from("POSITION"),
                    comp_type: 5126,
                    ncomp: 3,
                    normalized: false,
                    count: 1,
                    bytes: f32_bytes(&[0.0, bad, 1.0]),
                }],
                indices: Vec::new(),
            }]);
            assert_eq!(encode(&bad_mesh).unwrap_err(), "non-finite attr");
        }

        // Out-of-range vertex index rejected.
        let bad_idx_mesh = make_mesh_from_prims(vec![PrimMesh {
            vertex_count: 3,
            index_count: 3,
            index_comp_type: 5121,
            mode: 4,
            attrs: vec![AttrStream {
                name: String::from("POSITION"),
                comp_type: 5126,
                ncomp: 3,
                normalized: false,
                count: 3,
                bytes: f32_bytes(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
            }],
            indices: vec![0, 1, 5],
        }]);
        assert_eq!(encode(&bad_idx_mesh).unwrap_err(), "idx range");

        // count == 0 round-trips cleanly.
        let empty = make_mesh_from_prims(vec![PrimMesh {
            vertex_count: 0,
            index_count: 0,
            index_comp_type: 0,
            mode: 4,
            attrs: vec![AttrStream {
                name: String::from("POSITION"),
                comp_type: 5126,
                ncomp: 3,
                normalized: false,
                count: 0,
                bytes: Vec::new(),
            }],
            indices: Vec::new(),
        }]);
        let smp_e = encode(&empty).expect("encode count=0");
        let dec_e = decode(&smp_e).expect("decode count=0");
        assert_eq!(dec_e.prims[0].vertex_count, 0);
        assert!(dec_e.prims[0].attrs[0].bytes.is_empty());
    }

    #[test]
    fn octahedral_normal_accuracy_oct10_and_oct8() {
        let mut pos = Vec::new();
        let mut norm = Vec::new();
        let mut idx = Vec::new();
        let rings = 8usize;
        let segs = 16usize;
        for r in 0..=rings {
            let v = r as f32 / rings as f32;
            let phi = v * core::f32::consts::PI;
            let sin_p = phi.sin();
            let cos_p = phi.cos();
            for s in 0..segs {
                let theta = (s as f32 / segs as f32) * 2.0 * core::f32::consts::PI;
                let nx = sin_p * theta.cos();
                let ny = cos_p;
                let nz = sin_p * theta.sin();
                pos.extend_from_slice(&[nx, ny, nz]);
                norm.extend_from_slice(&[nx, ny, nz]);
            }
        }
        let vcount = ((rings + 1) * segs) as u32;
        for r in 0..rings {
            for s in 0..segs {
                let a = (r * segs + s) as u16;
                let b = (r * segs + (s + 1) % segs) as u16;
                let c = ((r + 1) * segs + s) as u16;
                let d = ((r + 1) * segs + (s + 1) % segs) as u16;
                for v in [a, c, b, b, c, d] {
                    idx.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        let mesh = make_mesh_from_prims(vec![PrimMesh {
            vertex_count: vcount,
            index_count: (rings * segs * 6) as u32,
            index_comp_type: 5123,
            mode: 4,
            attrs: vec![
                AttrStream {
                    name: String::from("POSITION"),
                    comp_type: 5126,
                    ncomp: 3,
                    normalized: false,
                    count: vcount,
                    bytes: f32_bytes(&pos),
                },
                AttrStream {
                    name: String::from("NORMAL"),
                    comp_type: 5126,
                    ncomp: 3,
                    normalized: false,
                    count: vcount,
                    bytes: f32_bytes(&norm),
                },
            ],
            indices: idx,
        }]);

        // oct10 + default pos_bits=16
        let smp10 = encode(&mesh).expect("encode sphere oct10");
        let hdr10 = read_header(&smp10).expect("hdr10");
        assert_eq!(hdr10.pos_bits, 16);
        assert_eq!(hdr10.normal_bits, 10);
        let dec10 = decode(&smp10).expect("decode sphere oct10");
        let err10 = compare_quant(&mesh, &dec10).expect("compare oct10");
        assert!(err10.counts_ok && err10.indices_ok && err10.int_attrs_ok);
        assert!(
            err10.max_normal_deg <= 0.2,
            "oct10 max_normal_deg = {}",
            err10.max_normal_deg
        );
        assert!(err10.max_pos_m < 1e-4, "max_pos_m = {}", err10.max_pos_m);

        // oct8 + pos_bits=14 + meshlets
        let opts8 = EncodeOptions {
            pos_bits: 14,
            normal_precision: NormalPrecision::Bits8,
            index_mode: IndexMode::Meshlets,
            global_grid: true,
            recoil: RecoilConfig::splits(4),
            compress_scene_json: true,
        };
        let smp8 = encode_with_options(&mesh, &opts8).expect("encode sphere oct8");
        let hdr8 = read_header(&smp8).expect("hdr8");
        assert_eq!(hdr8.pos_bits, 14);
        assert_eq!(hdr8.normal_bits, 8);
        assert!(hdr8.global_grid());
        assert!(hdr8.recoil_splits());
        let dec8 = decode(&smp8).expect("decode sphere oct8");
        let err8 = compare_quant(&mesh, &dec8).expect("compare oct8");
        assert!(err8.counts_ok && err8.indices_ok && err8.int_attrs_ok);
        assert!(
            err8.max_normal_deg <= 0.8,
            "oct8 max_normal_deg = {}",
            err8.max_normal_deg
        );
        assert!(
            err8.max_pos_m < 5e-4,
            "pos14 max_pos_m = {}",
            err8.max_pos_m
        );
    }

    #[test]
    fn global_grid_crack_free_and_random_access_prim_decode() {
        // Two adjacent primitives sharing seam vertices (1.0, 0.0, 0.0) and (1.0, 1.0, 0.0).
        let p0 = PrimMesh {
            vertex_count: 4,
            index_count: 6,
            index_comp_type: 5123,
            mode: 4,
            attrs: vec![AttrStream {
                name: String::from("POSITION"),
                comp_type: 5126,
                ncomp: 3,
                normalized: false,
                count: 4,
                bytes: f32_bytes(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0]),
            }],
            indices: [0u16, 1, 2, 0, 2, 3]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        };
        let p1 = PrimMesh {
            vertex_count: 4,
            index_count: 6,
            index_comp_type: 5123,
            mode: 4,
            attrs: vec![AttrStream {
                name: String::from("POSITION"),
                comp_type: 5126,
                ncomp: 3,
                normalized: false,
                count: 4,
                bytes: f32_bytes(&[1.0, 0.0, 0.0, 3.3, 0.0, 0.0, 3.3, 2.7, 0.0, 1.0, 1.0, 0.0]),
            }],
            indices: [0u16, 1, 2, 0, 2, 3]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        };

        let mesh = make_mesh_from_prims(vec![p0, p1]);
        let opts = EncodeOptions {
            pos_bits: 14,
            normal_precision: NormalPrecision::Bits8,
            index_mode: IndexMode::Meshlets,
            global_grid: true,
            ..EncodeOptions::default()
        };
        let smp = encode_with_options(&mesh, &opts).expect("encode global grid");

        // Random-access single-primitive decode matches full decode bit-for-bit.
        let full = decode(&smp).expect("full decode");
        let prim0 = decode_smp_prim_buffers(&smp, 0).expect("prim 0");
        let prim1 = decode_smp_prim_buffers(&smp, 1).expect("prim 1");
        assert!(decode_smp_prim_buffers(&smp, 2).is_err());

        // Pre-indexed offset decode matches bit-for-bit and rejects bad bounds.
        let offsets = index_prim_offsets(&smp).expect("index_prim_offsets");
        assert_eq!(offsets.len(), 2);
        let prim0_at =
            decode_smp_prim_buffers_at(&smp, offsets[0].0, offsets[0].1).expect("prim0_at");
        let prim1_at =
            decode_smp_prim_buffers_at(&smp, offsets[1].0, offsets[1].1).expect("prim1_at");
        assert_eq!(prim0_at.attrs[0].bytes, full.prims[0].attrs[0].bytes);
        assert_eq!(prim1_at.attrs[0].bytes, full.prims[1].attrs[0].bytes);
        assert_eq!(prim1_at.indices, full.prims[1].indices);
        assert!(decode_smp_prim_buffers_at(&smp, offsets[0].1, offsets[0].0).is_err());
        assert!(decode_smp_prim_buffers_at(&smp, offsets[0].0, smp.len() + 1).is_err());

        assert_eq!(prim0.attrs[0].bytes, full.prims[0].attrs[0].bytes);
        assert_eq!(prim1.attrs[0].bytes, full.prims[1].attrs[0].bytes);
        assert_eq!(prim1.indices, full.prims[1].indices);

        // Seam vertices (1,0,0) = p0[1] / p1[0] and (1,1,0) = p0[2] / p1[3] must be bit-identical.
        let f0 = glb::f32s(&prim0.attrs[0].bytes).unwrap();
        let f1 = glb::f32s(&prim1.attrs[0].bytes).unwrap();
        assert_eq!(&f0[3..6], &f1[0..3], "seam vertex (1,0,0) cracked");
        assert_eq!(&f0[6..9], &f1[9..12], "seam vertex (1,1,0) cracked");
    }

    #[test]
    fn full_scene_preservation_and_shared_accessors() {
        let mut bin = Vec::new();
        let pos_off = 0usize;
        let pos_bytes = f32_bytes(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        bin.extend_from_slice(&pos_bytes);

        let joints_off = bin.len();
        let joints_bytes = vec![0u8, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0];
        bin.extend_from_slice(&joints_bytes);

        let idx_off = bin.len();
        let idx_bytes = vec![0u8, 1, 2, 0];
        bin.extend_from_slice(&idx_bytes);

        let ibm_off = bin.len();
        let ibm_bytes = f32_bytes(&[
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ]);
        bin.extend_from_slice(&ibm_bytes);

        let anim_off = bin.len();
        let anim_bytes = f32_bytes(&[0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0]);
        bin.extend_from_slice(&anim_bytes);

        let img_off = bin.len();
        let fake_png: Vec<u8> = vec![
            0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 0xde, 0xad, 0xbe, 0xef, 1, 2, 3, 4,
        ];
        bin.extend_from_slice(&fake_png);

        let json = format!(
            r#"{{
                "asset":{{"version":"2.0","generator":"test"}},
                "scene":0,
                "scenes":[{{"nodes":[0,1]}}],
                "nodes":[
                    {{"name":"mesh_node","mesh":0,"skin":0,"translation":[1,2,3]}},
                    {{"name":"joint_0","rotation":[0,0,0,1]}}
                ],
                "materials":[{{"name":"mat_café","pbrMetallicRoughness":{{"baseColorFactor":[1,0.5,0.25,1]}}}}],
                "images":[{{"mimeType":"image/png","bufferView":5}}],
                "skins":[{{"inverseBindMatrices":3,"joints":[1]}}],
                "animations":[{{"name":"idle","samplers":[{{"input":4,"output":5}}],"channels":[{{"sampler":0,"target":{{"node":1,"path":"translation"}}}}]}}],
                "buffers":[{{"byteLength":{}}}],
                "bufferViews":[
                    {{"buffer":0,"byteOffset":{pos_off},"byteLength":36}},
                    {{"buffer":0,"byteOffset":{joints_off},"byteLength":12}},
                    {{"buffer":0,"byteOffset":{idx_off},"byteLength":3}},
                    {{"buffer":0,"byteOffset":{ibm_off},"byteLength":64}},
                    {{"buffer":0,"byteOffset":{anim_off},"byteLength":32}},
                    {{"buffer":0,"byteOffset":{img_off},"byteLength":16}}
                ],
                "accessors":[
                    {{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}},
                    {{"bufferView":1,"componentType":5121,"count":3,"type":"VEC4"}},
                    {{"bufferView":2,"componentType":5121,"count":3,"type":"SCALAR"}},
                    {{"bufferView":3,"componentType":5126,"count":1,"type":"MAT4"}},
                    {{"bufferView":4,"byteOffset":0,"componentType":5126,"count":2,"type":"SCALAR"}},
                    {{"bufferView":4,"byteOffset":8,"componentType":5126,"count":2,"type":"VEC3"}}
                ],
                "meshes":[{{
                    "primitives":[
                        {{"attributes":{{"POSITION":0,"JOINTS_0":1}},"indices":2,"material":0,"mode":4}},
                        {{"attributes":{{"POSITION":0}},"mode":4}}
                    ]
                }}]
            }}"#,
            bin.len()
        );

        let glb_in = make_glb(&json, &bin);
        let parsed_in = parse_glb(&glb_in).expect("parse rich glb");
        assert_eq!(parsed_in.scene_stats.node_count, 2);
        assert_eq!(parsed_in.scene_stats.material_count, 1);
        assert_eq!(parsed_in.scene_stats.image_count, 1);
        assert_eq!(parsed_in.scene_stats.skin_count, 1);
        assert_eq!(parsed_in.scene_stats.animation_count, 1);

        let smp = pack_glb(&glb_in).expect("pack rich glb");
        let hdr = read_header(&smp).expect("read_header");
        assert!(hdr.has_scene());
        assert!(hdr.scene_json_compressed());
        assert_eq!(hdr.nprims, 2);

        let fast_dec = decode(&smp).expect("fast decode");
        assert!(fast_dec.scene.is_none());
        let err = compare_quant(&parsed_in, &fast_dec).expect("compare");
        assert!(err.counts_ok && err.indices_ok && err.int_attrs_ok);

        let glb_out = unpack_glb(&smp).expect("unpack rich glb");
        let parsed_out = parse_glb(&glb_out).expect("reparse rich glb");
        assert_eq!(parsed_out.scene_stats, parsed_in.scene_stats);
        assert_eq!(parsed_out.prims.len(), 2);
        assert_eq!(parsed_out.prims[0].indices, vec![0u8, 1, 2]);
        assert_eq!(parsed_out.prims[1].index_count, 0);
        assert_eq!(parsed_out.prims[1].index_comp_type, 0);
        assert_eq!(
            parsed_out.scene.as_ref().unwrap().image_bin,
            fake_png,
            "image bytes must survive verbatim"
        );
        let out_jlen = u32::from_le_bytes(glb_out[12..16].try_into().unwrap()) as usize;
        let out_jstr = core::str::from_utf8(&glb_out[20..20 + out_jlen]).unwrap();
        assert!(out_jstr.contains("mat_café"));
        assert!(out_jstr.contains("inverseBindMatrices"));
        assert!(out_jstr.contains("\"idle\""));
        assert_eq!(
            parsed_out.scene.as_ref().unwrap().other_bin.len(),
            parsed_in.scene.as_ref().unwrap().other_bin.len()
        );

        // Also test uncompressed scene option.
        let opts_raw = EncodeOptions {
            compress_scene_json: false,
            ..EncodeOptions::default()
        };
        let smp_raw = pack_glb_with_options(&glb_in, &opts_raw).expect("pack raw scene");
        let hdr_raw = read_header(&smp_raw).expect("hdr raw");
        assert!(hdr_raw.has_scene());
        assert!(!hdr_raw.scene_json_compressed());
        let glb_raw_out = unpack_glb(&smp_raw).expect("unpack raw scene");
        let parsed_raw = parse_glb(&glb_raw_out).expect("reparse raw");
        assert_eq!(parsed_raw.scene.as_ref().unwrap().image_bin, fake_png);
    }

    #[test]
    fn color_decorr_and_discrete_palette_roundtrip() {
        let n = 512usize;
        let mut gray = Vec::with_capacity(n * 4);
        for i in 0..n {
            let g = (i as f32) / ((n - 1) as f32);
            gray.extend_from_slice(&[g, g, g, 1.0]);
        }
        let gray_attr = AttrStream {
            name: String::from("COLOR_0"),
            comp_type: 5126,
            ncomp: 4,
            normalized: false,
            count: n as u32,
            bytes: f32_bytes(&gray),
        };
        let (tag_g, pay_g) = attr_codec::encode_attr(&gray_attr, None).expect("encode gray");
        assert_eq!(tag_g, attr_codec::ATTR_QUANT16_DELTA_DECORR);
        let dec_g =
            attr_codec::decode_attr(tag_g, &pay_g, 5126, 4, n as u32, None).expect("decode gray");
        let fg = glb::f32s(&dec_g).unwrap();
        for i in 0..n {
            let expected = gray[i * 4];
            for c in 0..3 {
                assert!((fg[i * 4 + c] - expected).abs() < 1e-4);
            }
            assert_eq!(fg[i * 4 + 3], 1.0);
        }

        let palette: Vec<[f32; 4]> = (0..32)
            .map(|k| {
                let r = (k % 8) as f32 / 7.0;
                let g = ((k / 8) % 4) as f32 / 3.0;
                let b = (k as f32) / 31.0;
                [r, g, b, 1.0]
            })
            .collect();
        let nquads = 256usize;
        let vcount = nquads * 4;
        let mut colors = Vec::with_capacity(vcount * 4);
        let mut idx_u32 = Vec::with_capacity(nquads * 6);
        for q in 0..nquads {
            let c0 = palette[(q * 7 + (q / 4)) % palette.len()];
            let c1 = palette[(q * 7 + 1) % palette.len()];
            for c in [c0, c0, c1, c0] {
                colors.extend_from_slice(&c);
            }
            let b = (q * 4) as u32;
            idx_u32.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
        }
        let plan = index_codec::build_pred_plan(&idx_u32, vcount as u32).expect("pred plan");
        let pal_attr = AttrStream {
            name: String::from("COLOR_0"),
            comp_type: 5126,
            ncomp: 4,
            normalized: false,
            count: vcount as u32,
            bytes: f32_bytes(&colors),
        };
        let (tag_p, pay_p) =
            attr_codec::encode_attr(&pal_attr, Some(&plan)).expect("encode palette");
        assert_eq!(tag_p, attr_codec::ATTR_QUANT16_PALETTE);
        assert!(
            pay_p.len() < vcount * 2,
            "palette payload should be compact, got {} B",
            pay_p.len()
        );
        let dec_p = attr_codec::decode_attr(tag_p, &pay_p, 5126, 4, vcount as u32, Some(&plan))
            .expect("decode palette");
        let fp = glb::f32s(&dec_p).unwrap();
        for i in 0..colors.len() {
            assert!(
                (fp[i] - colors[i]).abs() < 1e-4,
                "mismatch at {i}: {} vs {}",
                fp[i],
                colors[i]
            );
        }
    }

    #[test]
    fn write_glb_minimal_and_position_only_bounds() {
        let pos = f32_bytes(&[-1.5, 0.25, 2.0, 3.0, -2.0, 0.5, 0.0, 4.5, -3.0]);
        let norm = f32_bytes(&[0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0]);
        let uv = f32_bytes(&[0.0, 0.0, 1.0, 0.0, 0.5, 1.0]);
        let idx = vec![0u8, 1, 2];
        let mesh = make_mesh_from_prims(vec![PrimMesh {
            vertex_count: 3,
            index_count: 3,
            index_comp_type: 5121,
            mode: 4,
            attrs: vec![
                AttrStream {
                    name: String::from("POSITION"),
                    comp_type: 5126,
                    ncomp: 3,
                    normalized: false,
                    count: 3,
                    bytes: pos,
                },
                AttrStream {
                    name: String::from("NORMAL"),
                    comp_type: 5126,
                    ncomp: 3,
                    normalized: false,
                    count: 3,
                    bytes: norm,
                },
                AttrStream {
                    name: String::from("TEXCOORD_0"),
                    comp_type: 5126,
                    ncomp: 2,
                    normalized: false,
                    count: 3,
                    bytes: uv,
                },
            ],
            indices: idx,
        }]);
        let smp = encode(&mesh).expect("encode minimal");
        let dec = decode(&smp).expect("decode minimal");
        let glb = write_glb(&dec).expect("write_glb minimal");
        let parsed = parse_glb(&glb).expect("reparse minimal glb");
        let err = compare_quant(
            &mesh,
            &DecodedMesh {
                prims: parsed.prims,
                scene: None,
            },
        )
        .unwrap();
        assert!(err.counts_ok && err.indices_ok && err.int_attrs_ok);

        let jlen = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        let root = json::parse_json(&glb[20..20 + jlen]).expect("parse out json");
        let accs = root.get("accessors").and_then(json::Json::as_arr).unwrap();
        // POSITION accessor has min/max; NORMAL and TEXCOORD_0 omit them per glTF 2.0 spec.
        assert!(accs[0].get("min").is_some() && accs[0].get("max").is_some());
        assert!(accs[1].get("min").is_none() && accs[1].get("max").is_none());
        assert!(accs[2].get("min").is_none() && accs[2].get("max").is_none());
    }

    #[test]
    fn libm_sqrt_precision() {
        let s = attr_codec::libm_sqrt(1e-14);
        assert!((s - 1e-7).abs() < 1e-12, "got {s}");
        assert_eq!(attr_codec::libm_sqrt(0.0), 0.0);
        assert_eq!(attr_codec::libm_sqrt(-4.0), 0.0);
        assert!((attr_codec::libm_sqrt(2.0) - core::f32::consts::SQRT_2).abs() < 1e-6);
        let sub = 1e-40_f32;
        assert!((attr_codec::libm_sqrt(sub) - sub.sqrt()).abs() <= 1e-26);
        assert!(attr_codec::libm_sqrt(f32::INFINITY).is_infinite());
        assert!(attr_codec::libm_sqrt(f32::NAN).is_nan());
    }

    #[test]
    fn glb_accessor_view_bounds_and_chunk_validation() {
        // 1. Accessor escaping its declared bufferView (even though BIN chunk is larger) must fail.
        let pos = f32_bytes(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        let mut bin = pos.clone();
        bin.extend_from_slice(&[0u8; 64]); // extra BIN bytes beyond view byteLength=24
        let json = r#"{
            "asset":{"version":"2.0"},
            "buffers":[{"byteLength":100}],
            "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":24}],
            "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}]
        }"#;
        let glb_escape = make_glb(json, &bin);
        assert_eq!(parse_glb(&glb_escape).unwrap_err(), "acc range");

        // 2. Accessor referencing buffer != 0 must fail.
        let json_buf1 = r#"{
            "asset":{"version":"2.0"},
            "buffers":[{"byteLength":36},{"byteLength":36}],
            "bufferViews":[{"buffer":1,"byteOffset":0,"byteLength":36}],
            "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}]
        }"#;
        let glb_buf1 = make_glb(json_buf1, &pos);
        assert_eq!(parse_glb(&glb_buf1).unwrap_err(), "multi buffer");

        // 3. Duplicate JSON chunk must fail.
        let valid_json = r#"{
            "asset":{"version":"2.0"},
            "buffers":[{"byteLength":36}],
            "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36}],
            "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}]
        }"#;
        let mut dup = make_glb(valid_json, &pos);
        let jbytes = valid_json.as_bytes();
        let jpad = (4 - (jbytes.len() % 4)) % 4;
        let jlen = jbytes.len() + jpad;
        dup.extend_from_slice(&(jlen as u32).to_le_bytes());
        dup.extend_from_slice(b"JSON");
        dup.extend_from_slice(jbytes);
        dup.extend(core::iter::repeat_n(b' ', jpad));
        let new_total = dup.len() as u32;
        dup[8..12].copy_from_slice(&new_total.to_le_bytes());
        assert_eq!(parse_glb(&dup).unwrap_err(), "dup chunk");

        // 4. Trailing non-chunk fragment (< 8 bytes, e.g. 4 bytes) must fail.
        let mut trailing = make_glb(valid_json, &pos);
        trailing.extend_from_slice(&[0u8; 4]);
        let tlen = trailing.len() as u32;
        trailing[8..12].copy_from_slice(&tlen.to_le_bytes());
        assert_eq!(parse_glb(&trailing).unwrap_err(), "glb trailing");
    }

    #[test]
    fn glb_out_compacts_zero_buffer_views_and_pads_non4_vertex_stride() {
        // Scene with VEC3 u8 COLOR_0 (3 bytes/elem -> must emit byteStride=4), plus an image view
        // and an animation/other view after the removed mesh views so remapping is exercised.
        let pos = f32_bytes(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        // Strided VEC3 u8 COLOR_0 in source GLB (stride=4: R,G,B,0)
        let col_strided: Vec<u8> = vec![10, 20, 30, 0, 40, 50, 60, 0, 70, 80, 90, 0];
        let idx: Vec<u8> = vec![0, 1, 2, 0]; // 3 u8 indices + 1 pad
        let anim_times = f32_bytes(&[0.0, 1.0]); // 8 bytes
        let fake_png: Vec<u8> = vec![0x89, b'P', b'N', b'G', 1, 2, 3, 4]; // 8 bytes

        let mut bin = Vec::new();
        let pos_off = bin.len();
        bin.extend_from_slice(&pos); // 36
        let col_off = bin.len();
        bin.extend_from_slice(&col_strided); // 12
        let idx_off = bin.len();
        bin.extend_from_slice(&idx); // 4 (byteLength=3)
        let anim_off = bin.len();
        bin.extend_from_slice(&anim_times); // 8
        let img_off = bin.len();
        bin.extend_from_slice(&fake_png); // 8

        let json = format!(
            r#"{{
                "asset":{{"version":"2.0"}},
                "buffers":[{{"byteLength":{}}}],
                "bufferViews":[
                    {{"buffer":0,"byteOffset":{pos_off},"byteLength":36,"target":34962}},
                    {{"buffer":0,"byteOffset":{col_off},"byteLength":12,"byteStride":4,"target":34962}},
                    {{"buffer":0,"byteOffset":{idx_off},"byteLength":3,"target":34963}},
                    {{"buffer":0,"byteOffset":{anim_off},"byteLength":8}},
                    {{"buffer":0,"byteOffset":{img_off},"byteLength":8}}
                ],
                "accessors":[
                    {{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}},
                    {{"bufferView":1,"componentType":5121,"count":3,"type":"VEC3","normalized":true}},
                    {{"bufferView":2,"componentType":5121,"count":3,"type":"SCALAR"}},
                    {{"bufferView":3,"componentType":5126,"count":2,"type":"SCALAR"}}
                ],
                "images":[{{"mimeType":"image/png","bufferView":4}}],
                "meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"COLOR_0":1}},"indices":2}}]}}],
                "nodes":[{{"mesh":0}}],
                "scenes":[{{"nodes":[0]}}],
                "scene":0
            }}"#,
            bin.len()
        );
        let src_glb = make_glb(&json, &bin);
        let smp = pack_glb(&src_glb).expect("pack scene glb");
        let rebuilt_glb = unpack_glb(&smp).expect("unpack scene glb");

        // Inspect rebuilt JSON: ZERO byteLength==0 bufferViews, image & non-replaced accessor
        // remapped cleanly, and COLOR_0 view carries byteStride=4 with byteLength=12.
        let jlen = u32::from_le_bytes(rebuilt_glb[12..16].try_into().unwrap()) as usize;
        let root = json::parse_json(&rebuilt_glb[20..20 + jlen]).expect("parse rebuilt json");
        let bvs = root
            .get("bufferViews")
            .and_then(json::Json::as_arr)
            .unwrap();
        assert!(
            bvs.iter().all(|bv| bv
                .get("byteLength")
                .and_then(json::Json::as_usize)
                .unwrap_or(0)
                > 0),
            "rebuilt GLB must not contain byteLength=0 bufferViews"
        );
        let accs = root.get("accessors").and_then(json::Json::as_arr).unwrap();
        let col_bv_idx = accs[1]
            .get("bufferView")
            .and_then(json::Json::as_usize)
            .unwrap();
        assert_eq!(
            bvs[col_bv_idx]
                .get("byteStride")
                .and_then(json::Json::as_usize),
            Some(4)
        );
        assert_eq!(
            bvs[col_bv_idx]
                .get("byteLength")
                .and_then(json::Json::as_usize),
            Some(12)
        );
        // Image bufferView remapped to valid non-zero PNG slice.
        let imgs = root.get("images").and_then(json::Json::as_arr).unwrap();
        let img_bv_idx = imgs[0]
            .get("bufferView")
            .and_then(json::Json::as_usize)
            .unwrap();
        assert_eq!(
            bvs[img_bv_idx]
                .get("byteLength")
                .and_then(json::Json::as_usize),
            Some(8)
        );

        // Re-parsing rebuilt scene GLB preserves exact COLOR_0 bytes losslessly.
        let reparsed = parse_glb(&rebuilt_glb).expect("reparse rebuilt scene glb");
        let col_attr = reparsed.prims[0]
            .attrs
            .iter()
            .find(|a| a.name == "COLOR_0")
            .unwrap();
        assert_eq!(col_attr.bytes, vec![10, 20, 30, 40, 50, 60, 70, 80, 90]);

        // Also test minimal writer (`decode` -> `write_glb`, no scene) emits byteStride=4.
        let dec_mesh = decode(&smp).expect("decode mesh only");
        let min_glb = write_glb(&dec_mesh).expect("write_glb minimal");
        let mjlen = u32::from_le_bytes(min_glb[12..16].try_into().unwrap()) as usize;
        let mroot = json::parse_json(&min_glb[20..20 + mjlen]).expect("parse minimal json");
        let mbvs = mroot
            .get("bufferViews")
            .and_then(json::Json::as_arr)
            .unwrap();
        let maccs = mroot.get("accessors").and_then(json::Json::as_arr).unwrap();
        let mcol_bv = maccs[1]
            .get("bufferView")
            .and_then(json::Json::as_usize)
            .unwrap();
        assert_eq!(
            mbvs[mcol_bv]
                .get("byteStride")
                .and_then(json::Json::as_usize),
            Some(4)
        );
        assert_eq!(
            mbvs[mcol_bv]
                .get("byteLength")
                .and_then(json::Json::as_usize),
            Some(12)
        );
        let min_reparsed = parse_glb(&min_glb).expect("reparse minimal glb");
        let mcol_attr = min_reparsed.prims[0]
            .attrs
            .iter()
            .find(|a| a.name == "COLOR_0")
            .unwrap();
        assert_eq!(mcol_attr.bytes, vec![10, 20, 30, 40, 50, 60, 70, 80, 90]);
    }
}
