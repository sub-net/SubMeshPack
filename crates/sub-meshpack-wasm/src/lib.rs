//! WebAssembly encoder and decoder for SubMeshPack (`SMP4`).
//!
//! Backed by the `#![no_std]` + `alloc` core. Supports both full glTF 2.0 GLB
//! reconstruction (`decode_smp`) and fast zero-rebuild typed-array primitive
//! extraction (`SmpDecoder`, `decode_smp_header_json`, `decode_smp_prim_buffers`).

#![forbid(unsafe_code)]

use js_sys::{
    Float32Array, Int16Array, Int8Array, Object, Reflect, Uint16Array, Uint32Array, Uint8Array,
};
use sub_meshpack_core::{
    decode_smp_header, decode_smp_prim_buffers as core_decode_prim, decode_smp_prim_buffers_at,
    index_prim_offsets, pack_glb, pack_glb_with_options, unpack_glb, AttrStream, EncodeOptions,
    IndexMode, NormalPrecision, PrimMesh, SmpHeader, MAGIC,
};
use wasm_bindgen::prelude::*;

/// Return the `sub-meshpack-wasm` crate version string.
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// Pack a GLB byte buffer into an `SMP4` stream with default options.
#[wasm_bindgen]
pub fn encode_glb(bytes: &[u8]) -> Result<Vec<u8>, JsValue> {
    pack_glb(bytes).map_err(JsValue::from_str)
}

/// Pack a GLB byte buffer into an `SMP4` stream with explicit profile parameters.
///
/// - `pos_bits`: position quantization bit depth (`12..=16`, `0` = default `16`)
/// - `normal_bits`: octahedral normal precision (`8` or `10`, `0` = default `10`)
/// - `meshlets`: when `true`, forces meshlet generalized-strip index coding (`false` = auto)
#[wasm_bindgen]
pub fn encode_glb_profile(
    bytes: &[u8],
    pos_bits: u8,
    normal_bits: u8,
    meshlets: bool,
) -> Result<Vec<u8>, JsValue> {
    let pb = if pos_bits == 0 { 16 } else { pos_bits };
    let nb = if normal_bits == 0 { 10 } else { normal_bits };
    let normal_precision = NormalPrecision::from_bits(nb).map_err(JsValue::from_str)?;
    let opts = EncodeOptions {
        pos_bits: pb,
        normal_precision,
        index_mode: if meshlets {
            IndexMode::Meshlets
        } else {
            IndexMode::Auto
        },
        ..EncodeOptions::default()
    };
    pack_glb_with_options(bytes, &opts).map_err(JsValue::from_str)
}

/// Unpack an `SMP4` stream into a reconstructed glTF 2.0 GLB.
#[wasm_bindgen]
pub fn decode_smp(bytes: &[u8]) -> Result<Vec<u8>, JsValue> {
    unpack_glb(bytes).map_err(JsValue::from_str)
}

fn format_header_json(hdr: &SmpHeader) -> String {
    let magic = core::str::from_utf8(MAGIC).unwrap_or("SMP4");
    format!(
        "{{\"magic\":\"{}\",\"version\":{},\"flags\":{},\"hasScene\":{},\"sceneJsonCompressed\":{},\"globalGrid\":{},\"recoilSplits\":{},\"posBits\":{},\"normalBits\":{},\"nprims\":{},\"meshLen\":{},\"sceneLen\":{},\"headerCrc32\":{}}}",
        magic,
        hdr.version,
        hdr.flags,
        hdr.has_scene(),
        hdr.scene_json_compressed(),
        hdr.global_grid(),
        hdr.recoil_splits(),
        hdr.pos_bits,
        hdr.normal_bits,
        hdr.nprims,
        hdr.mesh_len,
        hdr.scene_len,
        hdr.header_crc32,
    )
}

/// Inspect an `SMP4` header without decoding mesh or scene payloads.
/// Returns a JSON string with header metadata.
#[wasm_bindgen]
pub fn decode_smp_header_json(bytes: &[u8]) -> Result<String, JsValue> {
    let hdr = decode_smp_header(bytes).map_err(JsValue::from_str)?;
    Ok(format_header_json(&hdr))
}

fn set_prop(obj: &Object, key: &str, val: &JsValue) -> Result<(), JsValue> {
    Reflect::set(obj, &JsValue::from_str(key), val)?;
    Ok(())
}

fn attr_to_typed_array(attr: &AttrStream) -> Result<JsValue, JsValue> {
    let bytes = &attr.bytes;
    match attr.comp_type {
        5126 => {
            if !bytes.len().is_multiple_of(4) {
                return Err(JsValue::from_str("f32 align"));
            }
            let u8_arr = Uint8Array::from(bytes.as_slice());
            Ok(Float32Array::new_with_byte_offset_and_length(
                &u8_arr.buffer(),
                u8_arr.byte_offset(),
                (bytes.len() / 4) as u32,
            )
            .into())
        }
        5125 => {
            if !bytes.len().is_multiple_of(4) {
                return Err(JsValue::from_str("u32 align"));
            }
            let u8_arr = Uint8Array::from(bytes.as_slice());
            Ok(Uint32Array::new_with_byte_offset_and_length(
                &u8_arr.buffer(),
                u8_arr.byte_offset(),
                (bytes.len() / 4) as u32,
            )
            .into())
        }
        5123 => {
            if !bytes.len().is_multiple_of(2) {
                return Err(JsValue::from_str("u16 align"));
            }
            let u8_arr = Uint8Array::from(bytes.as_slice());
            Ok(Uint16Array::new_with_byte_offset_and_length(
                &u8_arr.buffer(),
                u8_arr.byte_offset(),
                (bytes.len() / 2) as u32,
            )
            .into())
        }
        5122 => {
            if !bytes.len().is_multiple_of(2) {
                return Err(JsValue::from_str("i16 align"));
            }
            let u8_arr = Uint8Array::from(bytes.as_slice());
            Ok(Int16Array::new_with_byte_offset_and_length(
                &u8_arr.buffer(),
                u8_arr.byte_offset(),
                (bytes.len() / 2) as u32,
            )
            .into())
        }
        5121 => Ok(Uint8Array::from(bytes.as_slice()).into()),
        5120 => {
            let u8_arr = Uint8Array::from(bytes.as_slice());
            Ok(Int8Array::new_with_byte_offset_and_length(
                &u8_arr.buffer(),
                u8_arr.byte_offset(),
                bytes.len() as u32,
            )
            .into())
        }
        _ => Err(JsValue::from_str("ctype")),
    }
}

fn indices_to_typed_array(bytes: &[u8], comp_type: u32) -> Result<JsValue, JsValue> {
    match comp_type {
        0 => Ok(JsValue::NULL),
        5121 => Ok(Uint8Array::from(bytes).into()),
        5123 => {
            if !bytes.len().is_multiple_of(2) {
                return Err(JsValue::from_str("u16 idx align"));
            }
            let u8_arr = Uint8Array::from(bytes);
            Ok(Uint16Array::new_with_byte_offset_and_length(
                &u8_arr.buffer(),
                u8_arr.byte_offset(),
                (bytes.len() / 2) as u32,
            )
            .into())
        }
        5125 => {
            if !bytes.len().is_multiple_of(4) {
                return Err(JsValue::from_str("u32 idx align"));
            }
            let u8_arr = Uint8Array::from(bytes);
            Ok(Uint32Array::new_with_byte_offset_and_length(
                &u8_arr.buffer(),
                u8_arr.byte_offset(),
                (bytes.len() / 4) as u32,
            )
            .into())
        }
        _ => Err(JsValue::from_str("idx comp_type")),
    }
}

fn prim_to_js(prim: &PrimMesh) -> Result<JsValue, JsValue> {
    let root = Object::new();
    set_prop(&root, "vertexCount", &JsValue::from(prim.vertex_count))?;
    set_prop(&root, "indexCount", &JsValue::from(prim.index_count))?;
    set_prop(&root, "indexCompType", &JsValue::from(prim.index_comp_type))?;
    set_prop(&root, "mode", &JsValue::from(prim.mode))?;

    let idx_arr = indices_to_typed_array(&prim.indices, prim.index_comp_type)?;
    set_prop(&root, "indices", &idx_arr)?;

    let attrs_obj = Object::new();
    for attr in &prim.attrs {
        let entry = Object::new();
        let arr = attr_to_typed_array(attr)?;
        set_prop(&entry, "array", &arr)?;
        set_prop(&entry, "itemSize", &JsValue::from(attr.ncomp))?;
        set_prop(&entry, "normalized", &JsValue::from(attr.normalized))?;
        set_prop(&entry, "componentType", &JsValue::from(attr.comp_type))?;
        set_prop(&entry, "count", &JsValue::from(attr.count))?;
        set_prop(&attrs_obj, &attr.name, &entry.into())?;
    }
    set_prop(&root, "attributes", &attrs_obj.into())?;

    Ok(root.into())
}

/// Zero-rebuild primitive buffer decoder for direct Three.js / WebGPU `BufferGeometry` ingestion.
///
/// Decodes only primitive `prim_idx` and returns a JS object:
/// `{ vertexCount, indexCount, indexCompType, mode, indices, attributes }`, where
/// `indices` is `Uint8Array | Uint16Array | Uint32Array | null` and each entry in
/// `attributes[name]` is `{ array, itemSize, normalized, componentType, count }`.
#[wasm_bindgen]
pub fn decode_smp_prim_buffers(bytes: &[u8], prim_idx: u32) -> Result<JsValue, JsValue> {
    let prim = core_decode_prim(bytes, prim_idx).map_err(JsValue::from_str)?;
    prim_to_js(&prim)
}

/// Stateful `SMP4` decoder that copies the `.smp` buffer into WASM linear memory
/// and pre-indexes all primitive byte ranges once on construction.
///
/// Prefer `SmpDecoder` over repeated [`decode_smp_prim_buffers`] calls when
/// extracting multiple primitives from the same `.smp` file.
#[wasm_bindgen]
pub struct SmpDecoder {
    bytes: Vec<u8>,
    header: SmpHeader,
    offsets: Vec<(usize, usize)>,
}

#[wasm_bindgen]
impl SmpDecoder {
    /// Parse the `SMP4` header and pre-index all primitive byte offsets once.
    #[wasm_bindgen(constructor)]
    pub fn new(bytes: &[u8]) -> Result<SmpDecoder, JsValue> {
        let header = decode_smp_header(bytes).map_err(JsValue::from_str)?;
        let offsets = index_prim_offsets(bytes).map_err(JsValue::from_str)?;
        Ok(Self {
            bytes: bytes.to_vec(),
            header,
            offsets,
        })
    }

    /// Return header metadata as a JSON string.
    pub fn header_json(&self) -> String {
        format_header_json(&self.header)
    }

    /// Return the total number of primitives in the `SMP4` stream.
    pub fn prim_count(&self) -> u32 {
        self.header.nprims
    }

    /// Decode primitive `prim_idx` in O(1) directly from its pre-indexed byte range.
    pub fn decode_prim_buffers(&self, prim_idx: u32) -> Result<JsValue, JsValue> {
        let &(start, end) = self
            .offsets
            .get(prim_idx as usize)
            .ok_or_else(|| JsValue::from_str("prim index"))?;
        let prim =
            decode_smp_prim_buffers_at(&self.bytes, start, end).map_err(JsValue::from_str)?;
        prim_to_js(&prim)
    }

    /// Unpack the stored `SMP4` stream into a reconstructed glTF 2.0 GLB.
    pub fn decode_glb(&self) -> Result<Vec<u8>, JsValue> {
        unpack_glb(&self.bytes).map_err(JsValue::from_str)
    }
}
