//! SubMeshPack (SMP3): `#![no_std]` + `alloc` GLB mesh + scene codec.
//!
//! Encodes triangle indices with high-watermark FIFO edge-reuse, `POSITION` and
//! generic `f32` attributes with SoA 16-bit quantization + parallelogram
//! prediction, unit `NORMAL` vectors with 10-bit octahedral encoding, and
//! integer attributes (`JOINTS_0`, `WEIGHTS_0`, `COLOR_0`) losslessly, backed
//! by BP128, Stream VByte, and 4-way 16-bit-renorm rANS. An optional scene
//! section preserves full glTF scenes, nodes, materials, images, skins, and
//! animations verbatim while `decode()` skips straight to mesh buffers.

#![no_std]
#![forbid(unsafe_code)]
extern crate alloc;

pub mod attr_codec;
pub mod codec;
pub mod glb;
pub mod glb_out;
pub mod index_codec;
pub mod int_codec;
pub mod json;
pub mod rans;

pub use codec::{
    compare_quant, decode, decode_with_scene, encode, read_header, DecodedMesh, QuantError,
    SmpHeader, FLAG_HAS_SCENE, HEADER_LEN, MAGIC, VERSION,
};
pub use glb::{parse_glb, AttrStream, GlbMesh, PrimBinding, PrimMesh, SceneSkeleton, SceneStats};
pub use glb_out::write_glb;

/// Pack a GLB into an SMP3 stream (mesh + full scene skeleton).
pub fn pack_glb(glb: &[u8]) -> Result<alloc::vec::Vec<u8>, &'static str> {
    let mesh = parse_glb(glb)?;
    encode(&mesh)
}

/// Unpack an SMP3 stream into a glTF 2.0 GLB (preserving full scene when present).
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

    #[test]
    fn reject_malformed_smp3_headers() {
        // Too short / wrong magic (including old SMP1).
        assert_eq!(decode(b"SMP1\x02\x01\0\0\0\0").unwrap_err(), "magic");
        assert_eq!(read_header(b"SMP3").unwrap_err(), "magic");

        // Bad version, flags, reserved, trailing/overflowing lengths.
        let mut hdr = vec![0u8; HEADER_LEN];
        hdr[0..4].copy_from_slice(MAGIC);
        hdr[4] = 99;
        assert_eq!(read_header(&hdr).unwrap_err(), "version");

        hdr[4] = VERSION;
        hdr[5] = 0x02;
        assert_eq!(read_header(&hdr).unwrap_err(), "flags");

        hdr[5] = 0;
        hdr[6] = 1;
        assert_eq!(read_header(&hdr).unwrap_err(), "reserved");

        hdr[6] = 0;
        hdr[20..28].copy_from_slice(&1u64.to_le_bytes()); // scene_len > 0 without flag
        assert_eq!(read_header(&hdr).unwrap_err(), "scene len");

        hdr[5] = FLAG_HAS_SCENE;
        hdr[12..20].copy_from_slice(&u64::MAX.to_le_bytes()); // overflow
        assert_eq!(read_header(&hdr).unwrap_err(), "smp len");

        // Crafted nprims = u32::MAX with 0 mesh bytes must reject before allocating.
        hdr[5] = 0;
        hdr[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        hdr[12..20].copy_from_slice(&0u64.to_le_bytes());
        hdr[20..28].copy_from_slice(&0u64.to_le_bytes());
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
        assert_eq!(json::parse_json(br#""\uD800""#).unwrap_err(), "bad surrogate");
        assert_eq!(json::parse_json(br#""\uDC00""#).unwrap_err(), "bad surrogate");

        let mut deep_arr = String::new();
        for _ in 0..65 {
            deep_arr.push('[');
        }
        for _ in 0..65 {
            deep_arr.push(']');
        }
        assert_eq!(json::parse_json(deep_arr.as_bytes()).unwrap_err(), "json depth");
    }

    #[test]
    fn typed_integer_attributes_and_zero_count_and_non_finite() {
        // Skinned mesh with JOINTS_0 (u8 VEC4), WEIGHTS_0 (u16 VEC4 normalized), COLOR_0 (u8 VEC4 normalized).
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
    fn octahedral_normal_accuracy_under_0_2_deg() {
        // Generate a sphere of unit normals spanning all 8 octants (including nz < 0 fold).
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

        let smp = encode(&mesh).expect("encode sphere");
        let dec = decode(&smp).expect("decode sphere");
        let err = compare_quant(&mesh, &dec).expect("compare sphere");
        assert!(err.counts_ok);
        assert!(err.indices_ok);
        assert!(err.int_attrs_ok);
        assert!(
            err.max_normal_deg <= 0.2,
            "oct10 max_normal_deg = {}",
            err.max_normal_deg
        );
        assert!(err.max_pos_m < 1e-4, "max_pos_m = {}", err.max_pos_m);
    }

    #[test]
    fn full_scene_preservation_and_shared_accessors() {
        // Build a rich GLB with:
        // - 2 primitives sharing POSITION accessor 0
        // - JOINTS_0 (u8), WEIGHTS_0 (u8 normalized), non-indexed second prim
        // - nodes (2), materials (1), images (1 with PNG magic bytes), skins (1 with IBM accessor),
        //   animations (1 with time/value accessors), and custom extras.
        let mut bin = Vec::new();
        let pos_off = 0usize;
        let pos_bytes = f32_bytes(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        bin.extend_from_slice(&pos_bytes); // 36 bytes

        let joints_off = bin.len();
        let joints_bytes = vec![0u8, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0];
        bin.extend_from_slice(&joints_bytes); // 12 bytes -> 48

        let idx_off = bin.len();
        let idx_bytes = vec![0u8, 1, 2, 0]; // 3 bytes + 1 pad
        bin.extend_from_slice(&idx_bytes); // -> 52

        let ibm_off = bin.len();
        let ibm_bytes = f32_bytes(&[
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ]);
        bin.extend_from_slice(&ibm_bytes); // 64 bytes -> 116

        let anim_off = bin.len();
        let anim_bytes = f32_bytes(&[0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0]);
        bin.extend_from_slice(&anim_bytes); // 32 bytes -> 148

        let img_off = bin.len();
        let fake_png: Vec<u8> = vec![
            0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 0xde, 0xad, 0xbe, 0xef, 1, 2, 3, 4,
        ];
        bin.extend_from_slice(&fake_png); // 16 bytes -> 164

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
        assert_eq!(hdr.nprims, 2);

        // Fast mesh-only decode skips scene.
        let fast_dec = decode(&smp).expect("fast decode");
        assert!(fast_dec.scene.is_none());
        let err = compare_quant(&parsed_in, &fast_dec).expect("compare");
        assert!(err.counts_ok && err.indices_ok && err.int_attrs_ok);

        // Full unpack preserves nodes, materials, images (exact PNG bytes!), skins, animations,
        // and splits shared accessor 0 cleanly.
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
        // Verify material name UTF-8 and animation/IBM data survived.
        let out_jlen = u32::from_le_bytes(glb_out[12..16].try_into().unwrap()) as usize;
        let out_jstr = core::str::from_utf8(&glb_out[20..20 + out_jlen]).unwrap();
        assert!(out_jstr.contains("mat_café"));
        assert!(out_jstr.contains("inverseBindMatrices"));
        assert!(out_jstr.contains("\"idle\""));
        assert_eq!(
            parsed_out.scene.as_ref().unwrap().other_bin.len(),
            parsed_in.scene.as_ref().unwrap().other_bin.len()
        );
    }

    #[test]
    fn color_decorr_and_discrete_palette_roundtrip() {
        // 1) High-cardinality grayscale COLOR_0 (R == G == B, A = 1.0) -> decorrelation wins.
        let n = 512usize;
        let mut gray = Vec::with_capacity(n * 4);
        for i in 0..n {
            // Smooth non-repeating grayscale values (> count/4 unique) so palette aborts and decorr wins.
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
        let dec_g = attr_codec::decode_attr(tag_g, &pay_g, 5126, 4, n as u32, None)
            .expect("decode gray");
        let fg = glb::f32s(&dec_g).unwrap();
        for i in 0..n {
            let expected = gray[i * 4];
            for c in 0..3 {
                assert!((fg[i * 4 + c] - expected).abs() < 1e-4);
            }
            assert_eq!(fg[i * 4 + 3], 1.0);
        }

        // 2) Discrete voxel-AO COLOR_0 over 32-color palette across 256 quads (1024 vertices)
        //    -> ATTR_QUANT16_PALETTE wins and round-trips to exact 16-bit precision.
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
            // Mix quad-shared colors, recent FIFO colors, and jumps to exercise cmd 0, 1..15, 16.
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
}
