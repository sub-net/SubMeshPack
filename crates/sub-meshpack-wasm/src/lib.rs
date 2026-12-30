//! WebAssembly encoder and decoder for SubMeshPack.
//!
//! Both paths use the `#![no_std]` + `alloc` core. Decode rebuilds a GLB.

#![forbid(unsafe_code)]

use sub_meshpack_core::{pack_glb, unpack_glb};
use wasm_bindgen::prelude::*;

/// Return the `sub-meshpack-wasm` crate version string.
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// Pack a GLB byte buffer into an SMP stream.
#[wasm_bindgen]
pub fn encode_glb(bytes: &[u8]) -> Result<Vec<u8>, JsValue> {
    pack_glb(bytes).map_err(|e| JsValue::from_str(e))
}

/// Unpack an SMP stream into a reconstructed GLB.
#[wasm_bindgen]
pub fn decode_smp(bytes: &[u8]) -> Result<Vec<u8>, JsValue> {
    unpack_glb(bytes).map_err(|e| JsValue::from_str(e))
}
