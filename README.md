# SubMeshPack

SubMeshPack (`SMP4`) is a `#![no_std]` + `alloc` Rust codec for GLB meshes and full glTF 2.0 scenes.

- **Canonical repository:** <https://git.exil.es/algo/SubMeshPack>
- **GitHub mirror:** <https://github.com/sub-net/SubMeshPack> · **All Sub-Net OSS:** <https://github.com/sub-net>

## Crates

- **`sub-meshpack-core`** (`sub_meshpack_core`): `#![no_std]` + `alloc` codec library with `#![forbid(unsafe_code)]` by default. It pairs Recoil interleaved rANS (`arxiv:2306.12141`, `arxiv:1402.3392`), meshlet triangle-strip indices (`arxiv:2404.06359`), `12..=16`-bit positions, global-grid bounds, `oct8`/`oct10` normals, and lossless integer attributes. It also exposes `decode_quantized` and Tier 2 GPU meshlet packs. Optional `parallel` (`rayon`) and `simd` features accelerate native decoding (`AVX2`, `NEON`, and `wasm32` `simd128` with runtime detection and scalar fallback). The `simd` kernels cover Recoil rANS, BP128, Stream VByte, dequantization, `u16` prefix-sum, and octahedral normals, and every build emits identical `SMP4` bytes.

- **`sub-meshpack-wgpu`** (`sub_meshpack_wgpu`): `#![forbid(unsafe_code)]` `wgpu` compute crate with strict baseline WebGPU WGSL shaders (`naga::valid::Capabilities::empty()`). Tier 1 (`MeshUnpackPipeline`, `MeshUnpackRing`) uploads `decode_quantized` planes and unpacks interleaved vertex buffers on the GPU with zero wire break. Tier 2 (`GpuMeshletPipeline`, `GpuMeshletBuffers`, `FrustumCullConfig`) decodes self-contained 64-vertex / 126-triangle meshlets (`FLAG_GPU_MESHLETS`) on the GPU. Each 64-thread workgroup runs 6-plane frustum and normal-cone backface culling, compacts `DrawIndexedIndirectArgs`, and unpacks crack-free global-grid vertices (`0.000000 m` seam error).

- **`sub-meshpack-cli`** (`sub-meshpack`): command-line tool (`pack`, `unpack`, `info`, `verify`, `measure`, `--version`) with quality profile flags. The `simd` feature is on by default and detects `AVX2` or `NEON` at run time. Build with `--no-default-features` for a zero-`unsafe` binary.

- **`sub-meshpack-ffi`** (`libsub_meshpack`): panic-safe C99 FFI shared and static libraries (`cdylib` + `staticlib` + `rlib`). It ships `include/sub_meshpack.h`, ELF SONAME `libsub_meshpack.so.0`, and pkg-config metadata.

- **`sub-meshpack-wasm`** (`sub_meshpack_wasm`): `wasm-bindgen` encoder and decoder over the `no_std` core. It exposes full GLB rebuild (`decode_smp`) and zero-rebuild typed-array primitive extraction (`SmpDecoder`, `decode_smp_header_json`, `decode_smp_prim_buffers`).

The codec is original Rust code. It does not wrap meshoptimizer, Draco, or zstd as the codec core.

## Wire format (`SMP4`)

Files start with a 32-byte little-endian header with a CRC32C checksum over bytes `[0..28]`. The decoder accepts only `SMP4` version `1`. It rejects older formats (`SMP1`, `SMP3`), bad checksums, invalid flags, and trailing bytes.

```text
[0..4]   magic:          [u8; 4] = "SMP4"
[4]      version:        u8      = 1
[5]      flags:          u8      // bit0=HAS_SCENE, bit1=SCENE_JSON_COMPRESSED, bit2=GLOBAL_GRID, bit3=RECOIL_SPLITS, bit4=GPU_MESHLETS
[6]      pos_bits:       u8      // 12..=16 (default 16; 8..=16 for GPU_MESHLETS)
[7]      normal_bits:    u8      // 8 or 10 (default 10)
[8..12]  nprims:         u32
[12..20] mesh_len:       u64
[20..28] scene_len:      u64
[28..32] header_crc32:   u32     // CRC32C over bytes [0..28]
[Mesh Section: mesh_len bytes]
  Standard mode (flags & 16 == 0):
    for each primitive:
      u32 vertex_count | u32 index_count | u16 index_comp_type | u8 draw_mode | u8 nattr
      u8 idx_codec | u32 idx_payload_len | idx_payload
      for each attribute:
        u8 name_len | name | u16 comp_type | u8 ncomp | u8 attr_flags | u8 attr_codec | u32 len | payload
  Tier 2 GPU meshlet mode (flags & 16 != 0):
    for each primitive:
      u32 smg1_len | SMG1 meshlet pack (optional Recoil rANS outer frame)
[Optional Scene Section: scene_len bytes when flags & 1 != 0]
  template JSON (raw, Recoil rANS, or LZ77+Recoil rANS) | accessor bindings | other views (raw, Recoil rANS, or LZ77+Recoil rANS) | verbatim images
```

The `decode` function parses only the Mesh Section and skips JSON, images, skins, and animations. The `decode_quantized` function stops after entropy decode and prediction unwrap to feed `sub-meshpack-wgpu` Tier 1 compute shaders. The `encode_gpu_meshlets` and `decode_gpu_meshlets` functions frame Tier 2 `SMG1` packs under `FLAG_GPU_MESHLETS`. The `decode_smp_prim_buffers` function skips directly to one primitive without decoding earlier primitives or rebuilding a GLB. Both `decode_with_scene` and `unpack_glb` parse both sections and rebuild the full glTF 2.0 GLB.

### Index, attribute, and entropy codecs

- **Indices:**
  - `IDX_EMPTY` (`0`): non-indexed primitives (`index_count = 0`, `index_comp_type = 0`).
  - `IDX_FIFO_HWM` (`1`): triangle lists (`draw_mode = 4`) with a 16-entry edge FIFO and high-watermark prediction.
  - `IDX_DELTA` (`2`): general draw modes (`POINTS`, `LINES`, strips, fans).
  - `IDX_MESHLET_STRIP` (`3`): vertex-locality meshlets (`<= 64` vertices, `<= 126` triangles) as generalized triangle strips (`arxiv:2404.06359`), keeping exact vertex indices and winding. The encoder picks the smallest codec per primitive or forces meshlets with `--meshlets`.

- **Attributes:**
  - `POSITION` and `f32` attributes use `12..=16`-bit uniform quantization (default 16-bit). Codecs include parallelogram (`1`), delta (`2`), channel decorrelation (`6`, `7`), and tuple palettes (`8`).
  - Global-grid mode (`--global-grid`) quantizes `POSITION` across all primitives onto one shared lattice so seams never crack.
  - Unit `NORMAL` vectors use `oct10` (`<= 0.20 deg` error) or `oct8` (`<= 0.80 deg` error) octahedral coding (`3`) with causal prediction.
  - Integer attributes (`i8`, `u8`, `i16`, `u16`, `u32`, including `JOINTS_0`, `WEIGHTS_0`, `COLOR_0`) round-trip losslessly with exact `normalized` flags (`4` or `5`).

- **Entropy coding (Recoil rANS):**
  - Byte streams use 12-bit-probability 16-bit-renorm interleaved rANS with Recoil splits at renormalization boundaries (`arxiv:2306.12141`). One stream decodes identically with `1`, `2`, `4`, `8`, or `16` splits. Native `--features parallel` builds use `rayon`, and `wasm32` runs branchless scalar decode.
  - Integer streams pick the smallest of 128-element bit-packing (`INT_BP128`), Stream VByte (`INT_STREAM_VBYTE`), or byte-lane Recoil rANS.

**Lossy:** `f32` attributes use uniform quantization (`12..=16` bits for `POSITION`, 16 bits for other floats), and `NORMAL` uses `oct8` or `oct10`.

**Exact:** counts, draw modes, oriented triangle winding, integer attributes, and scene metadata or images.

## GPU compute decode (`sub-meshpack-wgpu`)

- **Tier 1 (zero wire break):** CPU calls `decode_quantized` to emit compact quantized planes (`Quant16Soa`, `OctNormal`, `PaletteF32`, `RawBytes`). `MeshUnpackPipeline` and `MeshUnpackRing` upload those planes and run `vertex_unpack.wgsl` (`@workgroup_size(256)`). The shader writes directly into a caller-defined `VERTEX | STORAGE` buffer.

- **Tier 2 (self-contained GPU meshlets):** `build_gpu_meshlets` quantizes vertices onto one shared global grid before partitioning into `<= 64`-vertex, `<= 126`-triangle meshlets. Each 64-byte `GpuMeshletDesc` stores a bounding sphere, a backface normal cone, and bit-packed payload offsets. The `GpuMeshletPipeline` uploads only compressed descriptors and payloads, then dispatches `meshlet_unpack.wgsl` (`@workgroup_size(64)`). Thread 0 runs 6-plane frustum and normal-cone culling and updates `DrawIndexedIndirectArgs` with `atomicAdd`. Visible meshlets unpack crack-free positions, optional 10-bit octahedral normals, and compacted `u32` indices.

- **Portability:** `wgsl_validation` validates both WGSL modules with `naga::valid::ValidationFlags::all()` and `naga::valid::Capabilities::empty()`.

## Scene preservation

When packing a GLB, `SMP4` stores a Scene Section with the glTF JSON template and non-image `bufferViews`. It selects raw, Recoil rANS, or LZ77 plus Recoil rANS (`FLAG_SCENE_JSON_COMPRESSED`), and keeps pre-compressed images (`PNG`, `JPEG`, `WebP`, `KTX2`) verbatim. The `unpack_glb` function restores scenes, nodes, transforms, materials, textures, images, skins, animations, extensions, and extras.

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
- `verify` checks exact counts, oriented triangle indices, integer attributes, scene counts, GLB rebuild validity, and quantization bounds.
- `measure` prints raw, mesh, and packed sizes, bytes per triangle, Recoil split timings, phase timings, and in-memory `zstd -19` comparisons.

## C99 FFI

Build the shared and static libraries:

```bash
cargo build --release -p sub-meshpack-ffi
```

Add `--features simd` to enable the SIMD decode paths (the release `.deb` includes it).

The C API exports `sub_meshpack_pack`, `sub_meshpack_pack_profile`, `sub_meshpack_unpack`, `sub_meshpack_free`, `sub_meshpack_version`, `sub_meshpack_error`, and `sub_meshpack_error_code`.

```bash
cc -std=c99 -Wall my_app.c $(pkg-config --cflags --libs sub-meshpack) -o my_app
```

`packaging/smoke_c_ffi.c` compiles with `-std=c99 -Wall -Wextra -Werror -pedantic` and tests default and profiled round-trips.

## WebAssembly

```bash
cargo check -p sub-meshpack-wasm --target wasm32-unknown-unknown
```

The `simd` feature supports `wasm32` `+simd128` for integer and attribute kernels. Scalar `wasm32` remains the default because the 4-lane `v128` Recoil kernel measured slower than scalar in V8 (no gather instruction).

Exported stateless `wasm-bindgen` entry points:

- `version() -> string`
- `encode_glb(bytes: Uint8Array) -> Uint8Array`
- `encode_glb_profile(bytes: Uint8Array, pos_bits: number, normal_bits: number, meshlets: boolean) -> Uint8Array`
- `decode_smp(bytes: Uint8Array) -> Uint8Array` (full GLB rebuild)
- `decode_smp_header_json(bytes: Uint8Array) -> string` (instant header inspection)
- `decode_smp_prim_buffers(bytes: Uint8Array, prim_idx: number) -> object` (zero-rebuild typed arrays for Three.js or WebGPU)

Stateful handle:

- `new SmpDecoder(bytes: Uint8Array)` pre-indexes primitive byte ranges once and exposes `header_json()`, `prim_count()`, `decode_prim_buffers(prim_idx)`, and `decode_glb()`.

## Debian Packages

Release tags build three Debian packages with `packaging/build-debs.sh`:

- **`sub-meshpack`**: `/usr/bin/sub-meshpack`
- **`libsubmeshpack0`**: shared library `libsub_meshpack.so.0`
- **`libsubmeshpack-dev`**: header, static library, development symlink, and `sub-meshpack.pc`

## Benchmarks (CI `--release` vs in-memory `zstd -19`)

Forgejo CI builds `sub-meshpack-cli` in `--release` mode (`lto = "thin"`, `simd` + `parallel`) and measures two generated glTF 2.0 benchmarks against true in-memory `zstd -19` (`python3-zstandard-in-memory`, zero process spawn overhead). Runner hosts differ in single-core speed (`exiles-runner03` is ~1.28x slower per core than `exiles-runner02`), so both standalone unloaded runs appear below:

| Asset | Raw GLB | SMP4 mesh / total | `zstd -19` mesh | Run (runner) | `decode_mesh` | `zstd -19` mesh decode | `unpack_glb` | `zstd -19` GLB decode |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `organic_skinned.glb` | 2.62 MB | 214.6 KB / 218.3 KB (12.01x) | 533.8 KB (2.49x larger) | `#24` (`runner02`) | **4.62 ms** (1.24x faster) | 5.71 ms | **5.13 ms** (1.38x faster) | 7.07 ms |
| `organic_skinned.glb` | 2.62 MB | 214.6 KB / 218.3 KB (12.01x) | 533.8 KB (2.49x larger) | `#30` (`runner03`) | 9.37 ms (0.80x) | 7.52 ms | 10.72 ms (0.72x) | 7.69 ms |
| `voxel_palette.glb` | 7.36 MB | 247.1 KB / 247.6 KB (29.73x) | 368.0 KB (1.49x larger) | `#24` (`runner02`) | **6.62 ms** (1.39x faster) | 9.22 ms | **9.03 ms** (1.07x faster) | 9.68 ms |
| `voxel_palette.glb` | 7.36 MB | 247.1 KB / 247.6 KB (29.73x) | 368.0 KB (1.49x larger) | `#30` (`runner03`) | **8.19 ms** (1.26x faster) | 10.32 ms | 14.24 ms (0.61x) | 8.62 ms |

Additional synthetic baselines (`linux-amd64`, `RAYON_NUM_THREADS=4`, Node v22 `wasm-opt -O3`):

| Synthetic scene | Profile | Raw GLB | SMP4 total | Ratio | Encode (1T / 4T) | Decode mesh (1T / 4T) | Unpack GLB (1T / 4T) | WASM (`decode_smp` / `SmpDecoder`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 100k-tri manifold (1 prim, 100,352 tris) | default (`pos16`, `oct10`, `auto`) | 2.22 MB | 236,040 B | 9.42x | 15.98 / 10.06 ms | 2.70 / 2.38 ms | 2.81 / 2.47 ms | 4.48 / 4.10 ms |
| 96-prim room (96 prims, 228,096 tris) | `--pos-bits 14 --normal-bits 8` (`auto`) | 5.31 MB | 217,295 B | 24.42x | 27.19 / 7.16 ms | 5.25 / 1.70 ms | 6.08 / 2.22 ms | 9.31 / 8.49 ms |

Native single-thread 4 MiB Recoil rANS throughput reaches `906` / `932 MiB/s` (`S=1` / `S=16`) scalar. With `--features simd` (`AVX2`), it reaches `902` / `1,416 MiB/s` on a skewed stream, `894` / `1,208 MiB/s` on a uniform stream, and `3.5 GiB/s` (`S=16`) at 4 threads with `simd,parallel`. Node v22 WASM (scalar) reaches `695` / `604 MiB/s` (`S=1` / `S=16`).

## License

MIT. See [LICENSE](LICENSE).
