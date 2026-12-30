# SubMeshPack

SubMeshPack is a `#![no_std]` + `alloc` Rust codec for GLB mesh attributes.

- **Canonical repository:** <https://git.exil.es/algo/SubMeshPack>

## Crates

- **`sub-meshpack-core`** (`sub_meshpack_core`): `#![no_std]` + `alloc` library. It parses mesh accessors from a GLB, quantizes f32 attributes to 16 bits, delta/zigzag codes those integers, packs each stream as VByte, bit-pack, or raw integers, concatenates the packed streams, and compresses that one buffer with original LZ77 + scalar byte-rANS.
- **`sub-meshpack-cli`** (`sub-meshpack`): command-line tool (`pack`, `unpack`, `info`, `verify`, `measure`).

The codec is original code. meshoptimizer, Draco, and zstd are not used as the codec.

## Wire format

Files start with magic `SMP1`, version `1`, and mode `1` (16-bit quantized concatenated streams). The decoder accepts only that format.

```
SMP1 | u8 version=1 | u8 mode=1 | u32 nprims
for each primitive:
  u32 vertex_count | u32 index_count | u32 index_comp_type | u8 nattr
  for each attribute:
    u8 name_len | name bytes | u8 ncomp | u32 count | u32 payload_len
  u32 index_payload_len
u32 packed_len | LZ77+rANS blob
```

The concatenated blob holds, for each attribute, little-endian `f32` mins and maxs per component, a packing tag (`0` raw `u16`, `1` VByte, `2` bit-pack), and the packed integers; then for indices a tag and packed data. All integers in the container header are little-endian.

**Lossy:** f32 attributes, including positions, are uniformly quantized to 16 bits over each component's min/max. **Exact:** primitive, vertex, index, and attribute counts, attribute names, component counts, index component types, and index values.

This is not a bit-exact GLB round trip. `unpack` writes reconstructed mesh streams (`SMD1`); it does not rebuild a full GLB with JSON, images, or nodes.

## CLI Quick Start

```bash
cargo build --release -p sub-meshpack-cli
```

```bash
sub-meshpack pack in.glb out.smp
sub-meshpack unpack out.smp out.smd
sub-meshpack info out.smp
sub-meshpack verify in.glb
sub-meshpack measure in.glb
```

`measure` uses system `zstd` only as an external size and decode baseline when that tool is already on the machine.

## Measured samples

Release `sub-meshpack measure` on 2026-12-30 (Europe/Vienna), median of 21 timed rounds after 5 warmup rounds. zstd-19 is an external wrap of the raw GLB, used only as a size and decode baseline.

| Sample | Raw GLB | zstd-19 wrap | SubMeshPack | Decode | zstd-19 decode | Raw read | Max position error | Counts / indices |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| glove (`hands_glove_work.glb`) | 2,980,732 B | 769,904 B | 496,245 B | 3.12 ms | 2.31 ms | 0.11 ms | 0.000002267 m | exact / exact |
| ratkin (`ratkin_m.glb`) | 13,809,276 B | 868,751 B | 734,831 B | 8.18 ms | 6.06 ms | 0.47 ms | 0.000004616 m | exact / exact |

On those two samples the packed file is smaller than the raw GLB and smaller than the zstd-19 wrap. Decode is faster than the earlier packed prototype (about 4.54 ms glove, 14.8 ms ratkin). Decode is still slower than zstd-19 decode and far slower than a raw file read. Attribute reconstruction is lossy 16-bit quantization, not a bit-exact GLB round trip. These numbers do not claim a win against meshoptimizer, Draco, or SubWindSplat.

## License

MIT — see [LICENSE](LICENSE).
