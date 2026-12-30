# SubMeshPack

SubMeshPack (`SMP3`) is a `#![no_std]` + `alloc` Rust codec for GLB meshes and full glTF scenes.

- **Canonical repository:** <https://git.exil.es/algo/SubMeshPack>

## Crates

- **`sub-meshpack-core`** (`sub_meshpack_core`): `#![no_std]` + `alloc` library with `#![forbid(unsafe_code)]`. It encodes triangle indices with high-watermark FIFO edge-reuse. It quantizes `f32` attributes to 16 bits with parallelogram prediction. It uses 10-bit octahedral coding for unit normals and stores integer attributes losslessly.

- **`sub-meshpack-cli`** (`sub-meshpack`): command-line tool (`pack`, `unpack`, `info`, `verify`, `measure`).

- **`sub-meshpack-ffi`** (`libsub_meshpack`): panic-safe C99 FFI shared and static libraries (`cdylib` + `staticlib` + `rlib`). It ships `include/sub_meshpack.h`, ELF SONAME `libsub_meshpack.so.0`, and pkg-config metadata.

- **`sub-meshpack-wasm`** (`sub_meshpack_wasm`): `wasm-bindgen` encoder and decoder backed by the `no_std` core.

The codec uses original code. It does not use meshoptimizer, Draco, or zstd as the codec.

## Wire format

Files start with a fixed 28-byte little-endian header. The header holds magic `SMP3`, version `1`, flags, reserved `0`, `nprims`, `mesh_len`, and `scene_len`. The decoder accepts only `SMP3` version `1` and rejects older formats or trailing bytes.

```
SMP3 | u8 version=1 | u8 flags | u16 reserved=0 | u32 nprims | u64 mesh_len | u64 scene_len
[Mesh Section: mesh_len bytes]
  for each primitive:
    u32 vertex_count | u32 index_count | u16 index_comp_type | u8 draw_mode | u8 nattr
    u8 idx_codec | u32 idx_payload_len | idx_payload
    for each attribute:
      u8 name_len | name | u16 comp_type | u8 ncomp | u8 attr_flags | u8 attr_codec | u32 len | payload
[Optional Scene Section: scene_len bytes when flags & 1 != 0]
  template JSON (raw or 4-way rANS) | accessor bindings | other views (raw or 4-way rANS) | verbatim images
```

`decode` parses only the Mesh Section for fast engine loads. It skips JSON, images, skins, and animations. `decode_with_scene` and `unpack_glb` parse both sections and rebuild the full GLB.

### Index and attribute codecs

- **Indices:** `IDX_EMPTY` (`0`) stores non-indexed primitives (`index_count = 0`, `index_comp_type = 0`). `IDX_FIFO_HWM` (`1`) encodes triangle lists (`draw_mode = 4`) using a 16-entry edge FIFO and high-watermark prediction. `IDX_DELTA` (`2`) handles other draw modes. Index buffers preserve exact values and order for `u8`, `u16`, and `u32`.

- **Attributes:** `POSITION` and generic `f32` streams use 16-bit uniform quantization with parallelogram (`1`) or delta (`2`) prediction. Multi-channel `f32` streams can also use reversible channel decorrelation (`6`, `7`) or a quantized tuple palette with a 15-entry FIFO (`8`). Unit `NORMAL` vectors use 10-bit octahedral coding (`3`) with neighbor prediction and no trigonometry. Integer attributes (`i8`, `u8`, `i16`, `u16`, `u32`) round-trip losslessly with exact `normalized` flags (`4` or `5`). That includes `JOINTS_0`, `WEIGHTS_0`, and `COLOR_0`.

- **Integer and entropy coding:** every integer stream picks the smallest of three coders. Choices: 128-element block bit-packing (`INT_BP128`), Stream VByte (`INT_STREAM_VBYTE`), or byte-lane 4-way rANS (`INT_LANE_RANS4`). The codec does not use generic LZ77.

**Lossy:** `f32` attributes use 16-bit uniform quantization. `NORMAL` vectors use 10-bit octahedral quantization. **Exact:** counts, draw modes, index values, integer attributes, and scene metadata.

## Scene preservation

When packing a GLB, `SMP3` writes a Scene Section. It stores compact template JSON and verbatim image bytes. It also stores non-image bufferViews (animations, inverse bind matrices, morph targets). `unpack_glb` restores scenes, nodes, transforms, materials, textures, images, skins, animations, extensions, and extras.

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

`info` prints `SMP3` header fields, `has_scene`, packed section sizes, and mesh counts. `verify` checks exact counts, indices, and integer attributes. It also checks position error, normal error, and scene counts.

`measure` prints `raw_bytes`, `mesh_bytes`, `extracted_mesh_bytes`, `image_bytes`, and `other_view_bytes`. It compares `mesh_packed_bytes` and `decode_mesh_ms` against `zstd -19` on extracted mesh buffers. It also compares `total_packed_bytes` and `unpack_glb_ms` against `zstd -19` on the full GLB. For decode timing, `measure` uses Python `zstandard` in memory when available. Otherwise, it runs `zstd -dq -c` (including process spawn) and prints the timer name.

## C99 FFI

Build the shared and static libraries:

```bash
cargo build --release -p sub-meshpack-ffi
```

The C API packs GLB bytes to SMP3 bytes and unpacks SMP3 bytes to GLB bytes. Call `sub_meshpack_free` to release buffers that pack or unpack returns. Failures set `sub_meshpack_error` and `sub_meshpack_error_code`.

```bash
cc -std=c99 -Wall my_app.c $(pkg-config --cflags --libs sub-meshpack) -o my_app
```

`packaging/smoke_c_ffi.c` compiles against the built library and round-trips one GLB.

## WebAssembly

```bash
cargo check -p sub-meshpack-wasm --target wasm32-unknown-unknown
```

`encode_glb` packs a GLB. `decode_smp` unpacks an SMP3 stream to a reconstructed GLB.

## Debian Packages

A later version tag can build three packages with `packaging/build-debs.sh`. This repository does not publish those packages by itself.

- **`sub-meshpack`**: `/usr/bin/sub-meshpack`
- **`libsubmeshpack0`**: shared library `libsub_meshpack.so.0`
- **`libsubmeshpack-dev`**: header, static library, development symlink, and `sub-meshpack.pc`

## Measured samples

`sub-meshpack verify` ran on 2026-12-30 (Europe/Vienna) on two real GLB files. Encoded sizes and accuracy match between debug and release builds. This table omits release decode timings until a release benchmark runs.

| Sample | Raw GLB | zstd-19 (mesh) | zstd-19 (GLB) | SMP3 mesh | SMP3 total | Max pos error | Max normal error | Scene counts |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| glove (`hands_glove_work.glb`) | 2,980,732 B | 767,886 B | 769,901 B | 336,061 B | 338,618 B | 0.000002220 m | 0.226872 deg | 3 nodes, 2 materials |
| ratkin (`ratkin_m.glb`) | 13,809,276 B | 861,434 B | 868,747 B | 821,627 B | 834,175 B | 0.000004607 m | 0.000000 deg | 23 nodes, 1 material |

Both samples passed `verify` with exact counts, indices, integer attributes, and scene counts. On `glove`, SMP3 total is 11.4% of raw size and 2.27x smaller than full-GLB zstd-19. On `ratkin` (299,744 rigid-voxel vertices), SMP3 total is 6.0% of raw size and smaller than both zstd-19 baselines. These numbers do not claim a win against meshoptimizer, Draco, or SubWindSplat.

## License

MIT. See [LICENSE](LICENSE).
