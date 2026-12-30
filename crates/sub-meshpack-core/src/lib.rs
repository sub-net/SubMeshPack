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
