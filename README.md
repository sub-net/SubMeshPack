# SubMeshPack

SubMeshPack is a `#![no_std]` + `alloc` Rust codec for GLB mesh attributes.

- **Canonical repository:** <https://git.exil.es/algo/SubMeshPack>

## Crates

- **`sub-meshpack-core`** (`sub_meshpack_core`): `#![no_std]` + `alloc` library. It parses mesh accessors from a GLB, quantizes f32 attributes to 16 bits, delta/zigzag codes those integers, packs each stream as VByte, bit-pack, or raw integers, concatenates the packed streams, and compresses that one buffer with original LZ77 + scalar byte-rANS. Decode reconstructs attributes and can write a GLB.
- **`sub-meshpack-cli`** (`sub-meshpack`): command-line tool (`pack`, `unpack`, `info`, `verify`, `measure`).
- **`sub-meshpack-ffi`** (`libsub_meshpack`): panic-safe C99 FFI shared and static libraries (`cdylib` + `staticlib` + `rlib`) with `include/sub_meshpack.h`, ELF SONAME `libsub_meshpack.so.0`, and pkg-config metadata.
- **`sub-meshpack-wasm`** (`sub_meshpack_wasm`): `wasm-bindgen` encoder and decoder backed by the no_std core.

The codec is original code. meshoptimizer, Draco, and zstd are not used as the codec.

## Wire format

Files start with magic `SMP1`, version `2`, and mode `1` (16-bit quantized concatenated streams). The decoder accepts only that format. Version 2 stores each primitive's glTF draw mode so `unpack` can rebuild a GLB. Version 1 is not accepted.

```
SMP1 | u8 version=2 | u8 mode=1 | u32 nprims
for each primitive:
  u32 vertex_count | u32 index_count | u32 index_comp_type | u32 draw_mode | u8 nattr
  for each attribute:
    u8 name_len | name bytes | u8 ncomp | u32 count | u32 payload_len
  u32 index_payload_len
u32 packed_len | LZ77+rANS blob
```

The concatenated blob holds, for each attribute, little-endian `f32` mins and maxs per component, a packing tag (`0` raw `u16`, `1` VByte, `2` bit-pack), and the packed integers; then for indices a tag and packed data. All integers in the container header are little-endian.

**Lossy:** f32 attributes, including positions, are uniformly quantized to 16 bits over each component's min/max. **Exact:** primitive, vertex, index, and attribute counts, attribute names, component counts, primitive draw modes, index component types, and index values.

This is not a bit-exact GLB round trip. `unpack` writes a glTF 2.0 GLB with reconstructed mesh attributes and exact indices. Images, materials, skins, and node transforms are omitted.

## CLI Quick Start

```bash
cargo build --release -p sub-meshpack-cli
```

```bash
sub-meshpack pack in.glb out.smp
sub-meshpack unpack out.smp out.glb
sub-meshpack info out.smp
sub-meshpack verify in.glb
sub-meshpack measure in.glb
```

`measure` uses system `zstd` only as an external size and decode baseline when that tool is already on the machine.

## C99 FFI

Build the shared and static libraries:

```bash
cargo build --release -p sub-meshpack-ffi
```

The C API packs GLB bytes to SMP bytes and unpacks SMP bytes to GLB bytes. Buffers returned by pack or unpack are released with `sub_meshpack_free`. Failures set `sub_meshpack_error` and `sub_meshpack_error_code`.

```bash
cc -std=c99 -Wall my_app.c $(pkg-config --cflags --libs sub-meshpack) -o my_app
```

`packaging/smoke_c_ffi.c` compiles against the built library and round-trips one GLB.

## WebAssembly

```bash
cargo check -p sub-meshpack-wasm --target wasm32-unknown-unknown
```

`encode_glb` packs a GLB. `decode_smp` unpacks an SMP stream to a reconstructed GLB.

## Debian Packages

A later version tag can build three packages with `packaging/build-debs.sh`. This repository does not publish those packages by itself.

- **`sub-meshpack`**: `/usr/bin/sub-meshpack`
- **`libsubmeshpack0`**: shared library `libsub_meshpack.so.0`
- **`libsubmeshpack-dev`**: header, static library, development symlink, and `sub-meshpack.pc`

## Measured samples

Release `sub-meshpack measure` on 2026-12-30 (Europe/Vienna), median of 21 timed rounds after 5 warmup rounds. zstd-19 is an external wrap of the raw GLB, used only as a size and decode baseline. Packed sizes changed from the version 1 files because version 2 stores a draw mode per primitive.

| Sample | Raw GLB | zstd-19 wrap | SubMeshPack | Decode | zstd-19 decode | Raw read | Max position error | Counts / indices |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| glove (`hands_glove_work.glb`) | 2,980,732 B | 769,904 B | 496,253 B | 3.23 ms | 2.32 ms | 0.13 ms | 0.000002267 m | exact / exact |
| ratkin (`ratkin_m.glb`) | 13,809,276 B | 868,751 B | 734,923 B | 8.41 ms | 6.14 ms | 0.36 ms | 0.000004616 m | exact / exact |

On those two samples the packed file is smaller than the raw GLB and smaller than the zstd-19 wrap. Decode is slower than zstd-19 decode and far slower than a raw file read. Attribute reconstruction is lossy 16-bit quantization, not a bit-exact GLB round trip. Packing then unpacking writes a valid GLB; `verify` re-parses that GLB and confirms the same counts, indices, and max position error. These numbers do not claim a win against meshoptimizer, Draco, or SubWindSplat.

## License

MIT — see [LICENSE](LICENSE).
