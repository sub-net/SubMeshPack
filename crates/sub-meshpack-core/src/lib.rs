//! SubMeshPack: `#![no_std]` + `alloc` GLB mesh-attribute codec.
//!
//! The default path quantizes f32 attributes to 16 bits, delta/zigzag codes
//! those integers, packs each stream as VByte, bit-pack, or raw integers,
//! concatenates the packed streams, and compresses that one buffer with
//! original LZ77 + scalar byte-rANS. Decode expands the blob and reconstructs
//! attributes to f32. Indices and counts stay exact; attribute values are lossy.

#![no_std]
extern crate alloc;

pub mod bits;
pub mod codec;
pub mod glb;
pub mod glb_out;
pub mod json;
pub mod lz;
pub mod rans;

pub use codec::{
    compare_quant, decode, encode, DecodedMesh, QuantError, MAGIC, MODE_QUANT16, VERSION,
};
pub use glb::{parse_glb, AttrStream, GlbMesh, PrimMesh};
pub use glb_out::write_glb;

/// Pack a GLB into an SMP stream.
pub fn pack_glb(glb: &[u8]) -> Result<alloc::vec::Vec<u8>, &'static str> {
    let mesh = parse_glb(glb)?;
    encode(&mesh)
}

/// Unpack an SMP stream into a glTF 2.0 GLB with reconstructed mesh attributes.
pub fn unpack_glb(smp: &[u8]) -> Result<alloc::vec::Vec<u8>, &'static str> {
    let decoded = decode(smp)?;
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
            prims,
        }
    }

    #[test]
    fn reject_malformed_and_overflow_headers() {
        // Method 1 (removed Huffman) must be rejected.
        assert_eq!(lz::decompress(&[1, 0, 0, 0, 0]), Err("packed method"));

        // Stored length overflow (5 + u32::MAX wraps on 32-bit).
        let mut stored_ovf = vec![0u8];
        stored_ovf.extend_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(lz::decompress(&stored_ovf), Err("stored len"));

        // LZ+rANS crafted raw_len = u32::MAX must error cleanly without OOM.
        let mut lz_bomb = vec![2u8];
        lz_bomb.extend_from_slice(&u32::MAX.to_le_bytes()); // raw_len
        lz_bomb.extend_from_slice(&1u32.to_le_bytes()); // nsym
        lz_bomb.extend_from_slice(&0u32.to_le_bytes()); // payload_len
        lz_bomb.extend_from_slice(&0u32.to_le_bytes()); // extras_len
        lz_bomb.extend_from_slice(&0u32.to_le_bytes()); // n_off
        assert!(lz::decompress(&lz_bomb).is_err());

        // LZ+rANS payload_len + extras_len overflow.
        let mut lz_ovf = vec![2u8];
        lz_ovf.extend_from_slice(&16u32.to_le_bytes());
        lz_ovf.extend_from_slice(&1u32.to_le_bytes());
        lz_ovf.extend_from_slice(&u32::MAX.to_le_bytes());
        lz_ovf.extend_from_slice(&10u32.to_le_bytes());
        lz_ovf.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(lz::decompress(&lz_ovf), Err("rans payload"));

        // LZ+rANS trailing offset byte must be rejected.
        let sample = vec![b'A'; 2048];
        let mut compressed = lz::compress_rans(&sample);
        assert_eq!(compressed[0], 2);
        compressed.push(0x00);
        assert_eq!(lz::decompress(&compressed), Err("rans lz size"));

        // Codec header overflow / crafted count without matching payload.
        let mut bad_smp = Vec::new();
        bad_smp.extend_from_slice(MAGIC);
        bad_smp.push(VERSION);
        bad_smp.push(MODE_QUANT16);
        bad_smp.extend_from_slice(&1u32.to_le_bytes()); // nprims = 1
        bad_smp.extend_from_slice(&u32::MAX.to_le_bytes()); // vertex_count
        bad_smp.extend_from_slice(&0u32.to_le_bytes()); // index_count
        bad_smp.extend_from_slice(&0u32.to_le_bytes()); // index_comp_type
        bad_smp.extend_from_slice(&4u32.to_le_bytes()); // mode
        bad_smp.push(1); // nattr = 1
        bad_smp.push(1); // nlen = 1
        bad_smp.push(b'P');
        bad_smp.push(3); // ncomp = 3
        bad_smp.extend_from_slice(&u32::MAX.to_le_bytes()); // attr count = u32::MAX
        let mut attr_payload = vec![0u8; 3 * 8]; // mins/maxs = 0.0
        attr_payload.push(2); // tag = bitpack
        attr_payload.push(1); // bits = 1
        attr_payload.push(0); // 1 byte data
        bad_smp.extend_from_slice(&(attr_payload.len() as u32).to_le_bytes());
        bad_smp.extend_from_slice(&0u32.to_le_bytes()); // idx plen = 0
        let packed = lz::compress_rans(&attr_payload);
        bad_smp.extend_from_slice(&(packed.len() as u32).to_le_bytes());
        bad_smp.extend_from_slice(&packed);
        assert!(decode(&bad_smp).is_err());

        // Bitpack trailing byte in attr payload must be rejected.
        let mut trailing_bp = Vec::new();
        trailing_bp.extend_from_slice(MAGIC);
        trailing_bp.push(VERSION);
        trailing_bp.push(MODE_QUANT16);
        trailing_bp.extend_from_slice(&1u32.to_le_bytes());
        trailing_bp.extend_from_slice(&1u32.to_le_bytes());
        trailing_bp.extend_from_slice(&0u32.to_le_bytes());
        trailing_bp.extend_from_slice(&0u32.to_le_bytes());
        trailing_bp.extend_from_slice(&4u32.to_le_bytes());
        trailing_bp.push(1);
        trailing_bp.push(1);
        trailing_bp.push(b'P');
        trailing_bp.push(1); // ncomp = 1
        trailing_bp.extend_from_slice(&1u32.to_le_bytes()); // count = 1
        let mut bp_payload = vec![0u8; 8];
        bp_payload.push(2); // tag = bitpack
        bp_payload.push(1); // bits = 1
        bp_payload.push(0); // 1 byte needed
        bp_payload.push(0); // extra trailing byte!
        trailing_bp.extend_from_slice(&(bp_payload.len() as u32).to_le_bytes());
        trailing_bp.extend_from_slice(&0u32.to_le_bytes());
        let packed = lz::compress_rans(&bp_payload);
        trailing_bp.extend_from_slice(&(packed.len() as u32).to_le_bytes());
        trailing_bp.extend_from_slice(&packed);
        assert_eq!(decode(&trailing_bp).unwrap_err(), "bitpack len");
    }

    #[test]
    fn reject_invalid_ncomp() {
        for bad_ncomp in [0u8, 5u8] {
            let mut smp = Vec::new();
            smp.extend_from_slice(MAGIC);
            smp.push(VERSION);
            smp.push(MODE_QUANT16);
            smp.extend_from_slice(&1u32.to_le_bytes());
            smp.extend_from_slice(&0u32.to_le_bytes());
            smp.extend_from_slice(&0u32.to_le_bytes());
            smp.extend_from_slice(&0u32.to_le_bytes());
            smp.extend_from_slice(&4u32.to_le_bytes());
            smp.push(1);
            smp.push(1);
            smp.push(b'A');
            smp.push(bad_ncomp);
            smp.extend_from_slice(&0u32.to_le_bytes());
            smp.extend_from_slice(&1u32.to_le_bytes());
            smp.extend_from_slice(&0u32.to_le_bytes());
            let packed = lz::compress_rans(&[0u8]);
            smp.extend_from_slice(&(packed.len() as u32).to_le_bytes());
            smp.extend_from_slice(&packed);
            assert_eq!(decode(&smp).unwrap_err(), "ncomp");
        }

        let bad_mesh = make_mesh_from_prims(vec![PrimMesh {
            vertex_count: 0,
            index_count: 0,
            index_comp_type: 0,
            mode: 4,
            attrs: vec![AttrStream {
                name: String::from("POSITION"),
                ncomp: 0,
                count: 0,
                bytes: Vec::new(),
            }],
            indices: Vec::new(),
        }]);
        assert_eq!(encode(&bad_mesh), Err("ncomp"));
    }

    #[test]
    fn json_utf8_surrogates_and_depth_limit() {
        // Raw UTF-8 + BMP escape + UTF-16 surrogate pair.
        let src = r#"{"name":"café 日本語 \u00e9 \uD83D\uDE80 🚀"}"#;
        let parsed = json::parse_json(src.as_bytes()).expect("valid utf8 json");
        assert_eq!(
            parsed.get("name").and_then(json::Json::as_str),
            Some("café 日本語 é 🚀 🚀")
        );

        // Invalid UTF-8 bytes and lone surrogates must error.
        assert_eq!(json::parse_json(b"\"\xff\"").unwrap_err(), "utf8");
        assert_eq!(json::parse_json(br#""\uD800""#).unwrap_err(), "bad surrogate");
        assert_eq!(json::parse_json(br#""\uDC00""#).unwrap_err(), "bad surrogate");
        assert_eq!(json::parse_json(br#""\uD800\u0041""#).unwrap_err(), "bad surrogate");

        // Recursion depth limit: 64 succeeds, 65 fails.
        let mut ok_arr = String::new();
        for _ in 0..64 {
            ok_arr.push('[');
        }
        for _ in 0..64 {
            ok_arr.push(']');
        }
        assert!(json::parse_json(ok_arr.as_bytes()).is_ok());

        let mut deep_arr = String::new();
        for _ in 0..65 {
            deep_arr.push('[');
        }
        for _ in 0..65 {
            deep_arr.push(']');
        }
        assert_eq!(json::parse_json(deep_arr.as_bytes()).unwrap_err(), "json depth");

        let mut deep_obj = String::new();
        for _ in 0..65 {
            deep_obj.push_str(r#"{"a":"#);
        }
        deep_obj.push('0');
        for _ in 0..65 {
            deep_obj.push('}');
        }
        assert_eq!(json::parse_json(deep_obj.as_bytes()).unwrap_err(), "json depth");
    }

    #[test]
    fn reject_non_f32_attrs_zero_count_mismatch_and_non_finite() {
        // Non-f32 attribute (JOINTS_0 with UNSIGNED_BYTE 5121) must be rejected.
        let bin = vec![0u8; 48];
        let json_joints = r#"{
            "asset":{"version":"2.0"},
            "buffers":[{"byteLength":48}],
            "bufferViews":[
                {"buffer":0,"byteOffset":0,"byteLength":36},
                {"buffer":0,"byteOffset":36,"byteLength":12}
            ],
            "accessors":[
                {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},
                {"bufferView":1,"componentType":5121,"count":3,"type":"VEC4"}
            ],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0,"JOINTS_0":1}}]}]
        }"#;
        let glb = make_glb(json_joints, &bin);
        assert_eq!(parse_glb(&glb).unwrap_err(), "attr ctype");

        // First attribute has count 0, second has count 3 -> must detect mismatch.
        let json_mismatch = r#"{
            "asset":{"version":"2.0"},
            "buffers":[{"byteLength":48}],
            "bufferViews":[
                {"buffer":0,"byteOffset":0,"byteLength":0},
                {"buffer":0,"byteOffset":0,"byteLength":36}
            ],
            "accessors":[
                {"bufferView":0,"componentType":5126,"count":0,"type":"VEC3"},
                {"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"}
            ],
            "meshes":[{"primitives":[{"attributes":{"NORMAL":0,"POSITION":1}}]}]
        }"#;
        let glb_mismatch = make_glb(json_mismatch, &bin);
        assert_eq!(parse_glb(&glb_mismatch).unwrap_err(), "attr count mismatch");

        // Non-finite f32 values rejected by encode.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mesh = make_mesh_from_prims(vec![PrimMesh {
                vertex_count: 1,
                index_count: 0,
                index_comp_type: 0,
                mode: 4,
                attrs: vec![AttrStream {
                    name: String::from("POSITION"),
                    ncomp: 3,
                    count: 1,
                    bytes: f32_bytes(&[0.0, bad, 1.0]),
                }],
                indices: Vec::new(),
            }]);
            assert_eq!(encode(&mesh), Err("non-finite attr"));
        }

        // count == 0 attribute encodes and decodes cleanly.
        let empty_attr_mesh = make_mesh_from_prims(vec![PrimMesh {
            vertex_count: 0,
            index_count: 0,
            index_comp_type: 0,
            mode: 4,
            attrs: vec![AttrStream {
                name: String::from("POSITION"),
                ncomp: 3,
                count: 0,
                bytes: Vec::new(),
            }],
            indices: Vec::new(),
        }]);
        let smp = encode(&empty_attr_mesh).expect("encode count=0");
        let dec = decode(&smp).expect("decode count=0");
        assert_eq!(dec.prims[0].vertex_count, 0);
        assert!(dec.prims[0].attrs[0].bytes.is_empty());
    }

    #[test]
    fn indices_u8_u16_u32_and_wrapping_deltas() {
        let pos = f32_bytes(&[
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0,
        ]);
        let u8_idx = vec![0u8, 1, 2, 2, 1, 3];
        let u16_idx: Vec<u8> = [0u16, 1, 2, 2, 1, 3]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        // Include a > i32::MAX jump in u32 indices to verify wrapping delta encode/decode.
        let u32_idx: Vec<u8> = [0u32, 0x8000_0005, 1, 0xFFFF_FFFE, 2, 3]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        for (comp_type, idx_bytes, idx_count) in [
            (5121u32, u8_idx, 6u32),
            (5123u32, u16_idx, 6u32),
            (5125u32, u32_idx, 6u32),
        ] {
            let mesh = make_mesh_from_prims(vec![PrimMesh {
                vertex_count: 4,
                index_count: idx_count,
                index_comp_type: comp_type,
                mode: 4,
                attrs: vec![AttrStream {
                    name: String::from("POSITION"),
                    ncomp: 3,
                    count: 4,
                    bytes: pos.clone(),
                }],
                indices: idx_bytes.clone(),
            }]);
            let smp = encode(&mesh).expect("encode");
            let dec = decode(&smp).expect("decode");
            assert_eq!(dec.prims[0].index_comp_type, comp_type);
            assert_eq!(dec.prims[0].index_count, idx_count);
            assert_eq!(dec.prims[0].indices, idx_bytes);

            let glb = write_glb(&dec).expect("write_glb");
            let reparsed = parse_glb(&glb).expect("parse_glb");
            assert_eq!(reparsed.prims[0].index_comp_type, comp_type);
            assert_eq!(reparsed.prims[0].index_count, idx_count);
            assert_eq!(reparsed.prims[0].indices, idx_bytes);
        }
    }

    #[test]
    fn non_indexed_primitive_roundtrip() {
        let pos = f32_bytes(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        let json = format!(
            r#"{{
                "asset":{{"version":"2.0"}},
                "buffers":[{{"byteLength":{}}}],
                "bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":{}}}],
                "accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}}],
                "meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"mode":4}}]}}]
            }}"#,
            pos.len(),
            pos.len()
        );
        let glb_in = make_glb(&json, &pos);
        let parsed = parse_glb(&glb_in).expect("parse non-indexed glb");
        assert_eq!(parsed.prims.len(), 1);
        assert_eq!(parsed.prims[0].index_count, 0);
        assert_eq!(parsed.prims[0].index_comp_type, 0);
        assert!(parsed.prims[0].indices.is_empty());

        let smp = pack_glb(&glb_in).expect("pack non-indexed");
        let glb_out = unpack_glb(&smp).expect("unpack non-indexed");
        // Verify JSON chunk omits "indices" when index_count == 0.
        let json_len = u32::from_le_bytes(glb_out[12..16].try_into().unwrap()) as usize;
        let json_str = core::str::from_utf8(&glb_out[20..20 + json_len]).unwrap();
        assert!(!json_str.contains("\"indices\""));

        let reparsed = parse_glb(&glb_out).expect("reparse non-indexed");
        assert_eq!(reparsed.prims[0].index_count, 0);
        assert_eq!(reparsed.prims[0].index_comp_type, 0);
        assert!(reparsed.prims[0].indices.is_empty());
    }

    #[test]
    fn libm_sqrt_precision() {
        let s = codec::libm_sqrt(1e-14);
        assert!((s - 1e-7).abs() < 1e-12, "got {s}");
        assert_eq!(codec::libm_sqrt(0.0), 0.0);
        assert_eq!(codec::libm_sqrt(-4.0), 0.0);
        assert!((codec::libm_sqrt(2.0) - core::f32::consts::SQRT_2).abs() < 1e-6);
        let sub = 1e-40_f32;
        assert!((codec::libm_sqrt(sub) - sub.sqrt()).abs() <= 1e-26);
        assert!((codec::libm_sqrt(1e30) - 1e15).abs() < 1e9);
        assert!(codec::libm_sqrt(f32::INFINITY).is_infinite());
        assert!(codec::libm_sqrt(f32::NAN).is_nan());
    }

    #[test]
    fn pack_unpack_parse_roundtrip() {
        // Build a 32-vertex grid with POSITION, constant NORMAL (exercises bitpack),
        // and smooth TEXCOORD_0 (exercises vbyte) + u16 indices.
        let mut pos = Vec::new();
        let mut norm = Vec::new();
        let mut uv = Vec::new();
        for y in 0..4 {
            for x in 0..8 {
                pos.extend_from_slice(&[x as f32 * 0.5, y as f32 * 0.5, ((x + y) % 3) as f32 * 0.25]);
                norm.extend_from_slice(&[0.0, 0.0, 1.0]);
                uv.extend_from_slice(&[x as f32 / 7.0, y as f32 / 3.0]);
            }
        }
        let mut idx = Vec::new();
        for y in 0..3u16 {
            for x in 0..7u16 {
                let a = y * 8 + x;
                let b = a + 1;
                let c = a + 8;
                let d = c + 1;
                for v in [a, b, c, b, d, c] {
                    idx.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        let orig = DecodedMesh {
            prims: vec![PrimMesh {
                vertex_count: 32,
                index_count: (3 * 7 * 6) as u32,
                index_comp_type: 5123,
                mode: 4,
                attrs: vec![
                    AttrStream {
                        name: String::from("POSITION"),
                        ncomp: 3,
                        count: 32,
                        bytes: f32_bytes(&pos),
                    },
                    AttrStream {
                        name: String::from("NORMAL"),
                        ncomp: 3,
                        count: 32,
                        bytes: f32_bytes(&norm),
                    },
                    AttrStream {
                        name: String::from("TEXCOORD_0"),
                        ncomp: 2,
                        count: 32,
                        bytes: f32_bytes(&uv),
                    },
                ],
                indices: idx,
            }],
        };

        let glb_in = write_glb(&orig).expect("write initial glb");
        let parsed_in = parse_glb(&glb_in).expect("parse initial glb");
        let smp = pack_glb(&glb_in).expect("pack_glb");
        let glb_out = unpack_glb(&smp).expect("unpack_glb");
        let parsed_out = parse_glb(&glb_out).expect("parse unpacked glb");

        let decoded_out = DecodedMesh {
            prims: parsed_out.prims.clone(),
        };
        let err = compare_quant(&parsed_in, &decoded_out).expect("compare_quant");
        assert!(err.counts_ok);
        assert!(err.indices_ok);
        assert!(err.max_pos_m < 1e-4, "max_pos_m={}", err.max_pos_m);
        assert!(err.max_attr_abs < 1e-4, "max_attr_abs={}", err.max_attr_abs);
    }
}
