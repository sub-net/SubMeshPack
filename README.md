# SubMeshPack

SubMeshPack is a `#![no_std]` + `alloc` Rust codec for GLB mesh attributes.

- **Canonical repository:** <https://git.exil.es/algo/SubMeshPack>

## Crates

- **`sub-meshpack-core`** (`sub_meshpack_core`): `#![no_std]` + `alloc` library with zero `unsafe` code. It parses GLB mesh accessors, quantizes `f32` attributes to 16 bits, and delta/zigzag codes the integers. It packs each stream as VByte, bit-pack, or raw integers, then compresses the buffer with original LZ77 + scalar byte-rANS.

- **`sub-meshpack-cli`** (`sub-meshpack`): command-line tool (`pack`, `unpack`, `info`, `verify`, `measure`).

- **`sub-meshpack-ffi`** (`libsub_meshpack`): panic-safe C99 FFI shared and static libraries (`cdylib` + `staticlib` + `rlib`). It ships `include/sub_meshpack.h`, ELF SONAME `libsub_meshpack.so.0`, and pkg-config metadata.

- **`sub-meshpack-wasm`** (`sub_meshpack_wasm`): `wasm-bindgen` encoder and decoder backed by the `no_std` core.

The codec uses original code. It does not use meshoptimizer, Draco, or zstd as the codec.

## Wire format

Files start with magic `SMP1`, version `2`, and mode `1` (16-bit quantized concatenated streams). The decoder accepts only that format and rejects version `1`. Version `2` stores a glTF draw mode for each primitive so `unpack` can rebuild a GLB.

```
SMP1 | u8 version=2 | u8 mode=1 | u32 nprims
for each primitive:
  u32 vertex_count | u32 index_count | u32 index_comp_type | u32 draw_mode | u8 nattr
  for each attribute:
    u8 name_len | name bytes | u8 ncomp | u32 count | u32 payload_len
  u32 index_payload_len
u32 packed_len | LZ77+rANS blob
```

The concatenated blob stores attribute payloads first and index payloads next. Each attribute payload holds little-endian `f32` mins and maxs per component. Next come a packing tag (`0` raw `u16`, `1` VByte, `2` bit-pack) and the packed integers. Each indexed primitive stores an index packing tag and packed index deltas.

Non-indexed primitives store `index_count = 0`, `index_comp_type = 0`, and a 0-byte index payload. The inner blob supports stored (`0`) and LZ77 + scalar byte-rANS (`2`) compression. All container header integers use little-endian byte order.

**Supported inputs:** the encoder accepts finite `f32` (`5126`) vertex attributes. It rejects non-`f32` attributes (such as `u8` or `u16` `JOINTS_0` or `COLOR_0`) and non-finite floats. Index buffers support `u8` (`5121`), `u16` (`5123`), and `u32` (`5125`) component types. Non-indexed primitives round-trip with `"indices"` omitted in the rebuilt GLB.

**Lossy:** the encoder uniformly quantizes `f32` attributes, including positions, to 16 bits over each component range. **Exact:** counts (primitives, vertices, indices, attributes), attribute names, component counts, draw modes, index types, and index values.

This codec does not do a bit-exact GLB round trip. `unpack` writes a glTF 2.0 GLB with reconstructed mesh attributes and exact indices. It drops images, materials, skins, animations, and node transforms.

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

`measure` reports `raw_bytes`, `mesh_bytes`, `extracted_mesh_bytes`, `image_bytes`, and `other_view_bytes`. When system `zstd` exists, `measure` runs `zstd -19` on the full GLB and on extracted mesh buffers. Extracted mesh buffers concatenate raw attributes and indices. For decode timing, `measure` uses Python `zstandard` in memory when available. Otherwise, it runs `zstd -dq -c` (including process spawn) and prints the timer name.

## C99 FFI

Build the shared and static libraries:

```bash
cargo build --release -p sub-meshpack-ffi
```

The C API packs GLB bytes to SMP bytes and unpacks SMP bytes to GLB bytes. Call `sub_meshpack_free` to release buffers that pack or unpack returns. Failures set `sub_meshpack_error` and `sub_meshpack_error_code`.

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

Release `sub-meshpack measure` on 2026-12-30 (Europe/Vienna) took the median of 21 timed rounds after 5 warmup rounds. Packed sizes changed from version 1 files because version 2 stores a draw mode per primitive.

The `zstd-19 wrap (full GLB)` column compresses the full raw GLB. That wrap includes images, materials, skins, animations, and node transforms that SubMeshPack drops. That column is not an apples-to-apples size comparison when a GLB contains non-mesh data. Run `sub-meshpack measure` to compare `packed_bytes` against `extracted_mesh_bytes` and `zstd19_mesh_bytes` on the same mesh buffers.

| Sample | Raw GLB | zstd-19 wrap (full GLB) | SubMeshPack | Decode | zstd-19 decode | Raw read | Max position error | Counts / indices |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| glove (`hands_glove_work.glb`) | 2,980,732 B | 769,904 B | 496,253 B | 3.23 ms | 2.32 ms | 0.13 ms | 0.000002267 m | exact / exact |
| ratkin (`ratkin_m.glb`) | 13,809,276 B | 868,751 B | 734,923 B | 8.41 ms | 6.14 ms | 0.36 ms | 0.000004616 m | exact / exact |

On both samples, the packed file is smaller than the raw GLB and the full-GLB zstd-19 wrap. Decode is slower than zstd-19 decode and much slower than a raw file read. Attribute reconstruction uses lossy 16-bit quantization, not a bit-exact GLB round trip. `verify` re-parses the unpacked GLB and confirms the same counts, indices, and max position error. These numbers do not claim a win against meshoptimizer, Draco, or SubWindSplat.

## License

MIT. See [LICENSE](LICENSE).
