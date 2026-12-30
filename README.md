# SubMeshPack

SubMeshPack (`SMP4`) is a `#![no_std]` + `alloc` Rust codec for GLB meshes and full glTF 2.0 scenes.

- **Canonical repository:** <https://git.exil.es/algo/SubMeshPack>
- **GitHub mirror:** <https://github.com/sub-net/SubMeshPack> · **All Sub-Net OSS:** <https://github.com/sub-net>

## Crates

- **`sub-meshpack-core`** (`sub_meshpack_core`): `#![no_std]` + `alloc` library with `#![forbid(unsafe_code)]`. It pairs Recoil decoder-adaptive interleaved rANS (`arxiv:2306.12141`, `arxiv:1402.3392`), meshlet generalized triangle-strip index coding (`arxiv:2404.06359`), selectable `12..=16`-bit position quantization with optional crack-free global-grid bounds, selectable 8-bit (`oct8`) or 10-bit (`oct10`) octahedral unit normals, and lossless integer attribute streams. Optional `parallel` (`rayon`) and `simd` features accelerate native decoding. Without `simd` the crate is `#![forbid(unsafe_code)]`; `simd` enables x86_64 AVX2 kernels (Recoil rANS 8/16-lane decode, BP128, Stream VByte, octahedral normals) that are runtime-detected with a scalar fallback (bit-exact for entropy, integer, position, and index streams; octahedral normals agree within `5e-6`), and only relaxes the crate-level `unsafe` ban for those kernels. Default, `parallel`, and `wasm32-unknown-unknown` builds are unaffected, and every build reads and writes identical `SMP4` bytes.

- **`sub-meshpack-cli`** (`sub-meshpack`): command-line tool (`pack`, `unpack`, `info`, `verify`, `measure`, `--version`) with quality profile flags. The `simd` feature is on by default and safe on every CPU (AVX2 is detected at run time); build with `--no-default-features` for a zero-`unsafe` binary.

- **`sub-meshpack-ffi`** (`libsub_meshpack`): panic-safe C99 FFI shared and static libraries (`cdylib` + `staticlib` + `rlib`). It ships `include/sub_meshpack.h`, ELF SONAME `libsub_meshpack.so.0`, and pkg-config metadata.

- **`sub-meshpack-wasm`** (`sub_meshpack_wasm`): `wasm-bindgen` encoder and decoder backed by the `no_std` core, exposing both full GLB rebuild (`decode_smp`) and fast zero-rebuild typed-array primitive extraction (`SmpDecoder`, `decode_smp_header_json`, `decode_smp_prim_buffers`).

The codec is original Rust code. It does not wrap meshoptimizer, Draco, or zstd as the codec core.

## Wire format (`SMP4`)

Files start with a fixed 32-byte little-endian header protected by a CRC32C checksum over bytes `[0..28]`. The decoder accepts only `SMP4` version `1` and rejects older formats (`SMP1`, `SMP3`), bad checksums, invalid flags, and trailing bytes.

```text
[0..4]   magic:          [u8; 4] = "SMP4"
[4]      version:        u8      = 1
[5]      flags:          u8      // bit0=HAS_SCENE, bit1=SCENE_JSON_COMPRESSED, bit2=GLOBAL_GRID, bit3=RECOIL_SPLITS
[6]      pos_bits:       u8      // 12..=16 (default 16)
[7]      normal_bits:    u8      // 8 or 10 (default 10)
[8..12]  nprims:         u32
[12..20] mesh_len:       u64
[20..28] scene_len:      u64
[28..32] header_crc32:   u32     // CRC32C over bytes [0..28]

[Mesh Section: mesh_len bytes]
  for each primitive:
    u32 vertex_count | u32 index_count | u16 index_comp_type | u8 draw_mode | u8 nattr
    u8 idx_codec | u32 idx_payload_len | idx_payload
    for each attribute:
      u8 name_len | name | u16 comp_type | u8 ncomp | u8 attr_flags | u8 attr_codec | u32 len | payload

[Optional Scene Section: scene_len bytes when flags & 1 != 0]
  template JSON (raw, Recoil rANS, or LZ77+Recoil rANS) | accessor bindings | other views (raw, Recoil rANS, or LZ77+Recoil rANS) | verbatim images
```

`decode` parses only the Mesh Section for fast engine loads, skipping JSON, images, skins, and animations. `decode_smp_prim_buffers` skips directly to a single primitive without decoding earlier primitives or rebuilding a GLB. `decode_with_scene` and `unpack_glb` parse both sections and rebuild the full glTF 2.0 GLB.

### Index, attribute, and entropy codecs

- **Indices:**
  - `IDX_EMPTY` (`0`): non-indexed primitives (`index_count = 0`, `index_comp_type = 0`).
  - `IDX_FIFO_HWM` (`1`): triangle lists (`draw_mode = 4`) using a 16-entry edge FIFO and high-watermark prediction.
  - `IDX_DELTA` (`2`): general draw modes (`POINTS`, `LINES`, strips, fans).
  - `IDX_MESHLET_STRIP` (`3`): vertex-locality meshlets (`<= 64` vertices, `<= 126` triangles) encoded as generalized triangle strips (`arxiv:2404.06359`), preserving exact vertex indices and oriented triangle winding. The encoder automatically selects the smallest codec per primitive or forces meshlet mode via `--meshlets`.

- **Attributes:**
  - `POSITION` and generic `f32` attributes use `12..=16`-bit uniform quantization (default 16-bit for `POSITION` and 16-bit for other float attributes) with adaptive parallelogram (`1`) vs delta (`2`) prediction, reversible channel decorrelation (`6`, `7`), and quantized tuple palettes (`8`).
  - Optional crack-free global-grid mode (`--global-grid`) quantizes `POSITION` across all primitives onto one shared scene-wide integer lattice so shared seams never crack.
  - Unit `NORMAL` vectors use selectable 10-bit (`oct10`, `<= 0.20 deg` max angular error) or 8-bit (`oct8`, `<= 0.80 deg` max angular error) octahedral coding (`3`) with causal prediction.
  - Integer attributes (`i8`, `u8`, `i16`, `u16`, `u32`, including `JOINTS_0`, `WEIGHTS_0`, `COLOR_0`) round-trip losslessly with exact `normalized` flags (`4` or `5`).

- **Entropy coding (Recoil rANS):**
  - Byte streams use 12-bit-probability 16-bit-renorm interleaved rANS with Recoil split points at renormalization boundaries (`arxiv:2306.12141`). One bitstream decodes identically with `1`, `2`, `4`, `8`, or `16` active decoder lanes/splits, using `rayon` on native `--features parallel` builds and branchless scalar decoding on single-core `wasm32`.
  - Integer streams select the smallest of 128-element block bit-packing (`INT_BP128`), Stream VByte (`INT_STREAM_VBYTE`), or byte-lane Recoil rANS.

**Lossy:** `f32` attributes use uniform quantization (`pos_bits` in `12..=16` for `POSITION`, 16-bit for other float attributes) and `NORMAL` vectors use 8-bit or 10-bit octahedral quantization. **Exact:** counts, draw modes, oriented triangle sets and winding, integer attributes, and scene metadata/images.

## Scene preservation

When packing a GLB, `SMP4` stores a Scene Section containing the compact glTF JSON template and non-image `bufferViews` (automatically selecting raw, Recoil rANS, or an original LZ77 pre-pass + Recoil rANS when `FLAG_SCENE_JSON_COMPRESSED` is set) alongside verbatim pre-compressed image bytes (`PNG`, `JPEG`, `WebP`, `KTX2`). `unpack_glb` restores scenes, nodes, transforms, materials, textures, images, skins, animations, extensions, and extras.

## CLI Quick Start

```bash
cargo build --release -p sub-meshpack-cli
```

```bash
sub-meshpack pack [--pos-bits 12..16] [--normal-bits 8|10] [--meshlets] [--global-grid] [--recoil-splits 0|1|4|8|16] <in.glb> <out.smp>
sub-meshpack unpack <in.smp> <out.glb>
sub-meshpack info <in.smp>
sub-meshpack verify [options] <in.glb>
sub-meshpack measure [options] <in.glb>...
```

- `info` prints `SMP4` header fields (`version`, `flags`, `pos_bits`, `normal_bits`, `header_crc32`, section sizes) and mesh counts.
- `verify` checks exact counts, oriented triangle indices, integer attributes, scene counts, GLB rebuild validity, and position/normal quantization bounds.
- `measure` reports raw, mesh, and packed byte sizes, index bytes per triangle, single-lane vs multi-lane Recoil decode timings, and `zstd -19` comparisons when `zstd` is installed.

## C99 FFI

Build the shared and static libraries:

```bash
cargo build --release -p sub-meshpack-ffi
```

Build with `--features simd` for the AVX2 decode paths (the release `.deb` does).

The C API exposes `sub_meshpack_pack`, `sub_meshpack_pack_profile`, `sub_meshpack_unpack`, `sub_meshpack_free`, `sub_meshpack_version`, `sub_meshpack_error`, and `sub_meshpack_error_code`.

```bash
cc -std=c99 -Wall my_app.c $(pkg-config --cflags --libs sub-meshpack) -o my_app
```

`packaging/smoke_c_ffi.c` compiles with `-std=c99 -Wall -Wextra -Werror -pedantic` and verifies both default and profiled round-trips.

## WebAssembly

```bash
cargo check -p sub-meshpack-wasm --target wasm32-unknown-unknown
```

The `simd` feature with `+simd128` is available but not recommended: a 4-lane `v128` Recoil kernel measured slower than the scalar decoder in V8 (no gather instruction), so `wasm32` keeps the scalar path, which runs in every browser.

Exported `wasm-bindgen` entry points:

- `version() -> string`
- `encode_glb(bytes: Uint8Array) -> Uint8Array`
- `encode_glb_profile(bytes: Uint8Array, pos_bits: number, normal_bits: number, meshlets: boolean) -> Uint8Array`
- `decode_smp(bytes: Uint8Array) -> Uint8Array` (full GLB rebuild)
- `decode_smp_header_json(bytes: Uint8Array) -> string` (instant header inspection)
- `decode_smp_prim_buffers(bytes: Uint8Array, prim_idx: number) -> object` (zero-rebuild typed arrays: `Float32Array`, `Uint32Array`, `Uint16Array`, `Uint8Array`, `Int16Array`, `Int8Array` ready for direct Three.js / WebGPU `BufferGeometry` ingestion)
- `new SmpDecoder(bytes: Uint8Array)` (stateful handle that copies `.smp` bytes into WASM memory and pre-indexes all primitive byte ranges once, exposing `header_json()`, `prim_count()`, `decode_prim_buffers(prim_idx)`, and `decode_glb()`)

## Debian Packages

Release tags build three Debian packages with `packaging/build-debs.sh`:

- **`sub-meshpack`**: `/usr/bin/sub-meshpack`
- **`libsubmeshpack0`**: shared library `libsub_meshpack.so.0`
- **`libsubmeshpack-dev`**: header, static library, development symlink, and `sub-meshpack.pc`

## Benchmarks (synthetic meshes)

Measured in release mode (`lto="thin"`, `linux-amd64`, `RAYON_NUM_THREADS=4` for 4T) and Node v22 WebAssembly (`wasm-opt -O3`) on two synthetic glTF 2.0 scenes (a 100k-triangle manifold and a 96-primitive synthetic architectural room):

| Synthetic scene | Profile | Raw GLB | SMP4 total | Ratio | Encode (1T / 4T) | Decode mesh (1T / 4T) | Unpack GLB (1T / 4T) | WASM (`decode_smp` / `SmpDecoder`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 100k-tri manifold (1 prim, 100,352 tris) | default (`pos16`, `oct10`, `auto`) | 2.22 MB | 236,040 B | 9.42x | 15.98 / 10.06 ms | 2.70 / 2.38 ms | 2.81 / 2.47 ms | 4.48 / 4.10 ms |
| 96-prim architectural room (96 prims, 228,096 tris) | `--pos-bits 14 --normal-bits 8` (`auto`) | 5.31 MB | 217,295 B | 24.42x | 27.19 / 7.16 ms | 5.25 / 1.70 ms | 6.08 / 2.22 ms | 9.31 / 8.49 ms |

4 MiB Recoil rANS decode throughput, native single thread: `906` / `932 MiB/s` (`S=1` / `S=16`) scalar; with `--features simd` (AVX2) `902` / `1,416 MiB/s` on a skewed stream and `894` / `1,208 MiB/s` on a uniform stream; `3.5 GiB/s` (`S=16`) at 4 threads with `simd,parallel`. Node v22 WASM (scalar): `695` / `604 MiB/s` (`S=1` / `S=16`). With `simd`, the 100k-triangle manifold unpacks to GLB in `3.09 ms` on one thread (`2.95 ms` mesh decode).

## License

MIT. See [LICENSE](LICENSE).
