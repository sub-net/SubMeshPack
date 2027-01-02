//! `sub-meshpack` CLI: pack, unpack, info, verify, measure (`SMP4`).

use std::env;
use std::fs;
use std::hint::black_box;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{self, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use sub_meshpack_core::{
    compare_quant, decode, decode_phase_stats, encode_with_options,
    index_codec::encode_indices_with_options, pack_glb_with_options, parse_glb, rans, read_header,
    unpack_glb, DecodedMesh, EncodeOptions, GlbMesh, IndexMode, NormalPrecision, RecoilConfig,
    SceneStats, MAGIC,
};

const WARMUP: usize = 5;
const ROUNDS: usize = 21;
static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn main() {
    let mut args = env::args().skip(1);
    let Some(cmd) = args.next() else {
        usage_and_exit();
    };
    let rest: Vec<String> = args.collect();
    let result = match cmd.as_str() {
        "pack" => cmd_pack(&rest),
        "unpack" => cmd_unpack(&rest),
        "info" => cmd_info(&rest),
        "verify" => cmd_verify(&rest),
        "measure" => cmd_measure(&rest),
        "-V" | "--version" | "version" => {
            println!("sub-meshpack {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        other => Err(format!("unknown command {other}")),
    };
    if let Err(e) = result {
        let _ = writeln!(io::stderr(), "sub-meshpack: {e}");
        process::exit(1);
    }
}

fn print_usage() {
    println!(
        "sub-meshpack pack [options] <in.glb> <out.smp>
sub-meshpack unpack <in.smp> <out.glb>
sub-meshpack info <in.smp>
sub-meshpack verify [options] <in.glb>
sub-meshpack measure [options] <in.glb>...

Options:
  --pos-bits <12..16>        Position quantization bits (default: 16)
  --normal-bits <8|10>       Octahedral normal bits (default: 10)
  --meshlets                 Force meshlet generalized-strip index coding
  --no-meshlets              Disable meshlet index coding (FIFO/delta only)
  --global-grid              Enable crack-free scene-wide global-grid quantization
  --recoil-splits <0|1|4|8|16>  Recoil rANS split count (default: 0 = auto)
  --no-compress-scene        Store scene JSON and non-image views uncompressed"
    );
}

fn usage_and_exit() -> ! {
    print_usage();
    process::exit(2);
}

fn parse_encode_options(args: &[String]) -> Result<(EncodeOptions, Vec<String>), String> {
    let mut opts = EncodeOptions::default();
    let mut pos = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--pos-bits" => {
                i += 1;
                let v: u8 = args
                    .get(i)
                    .ok_or("--pos-bits requires a value")?
                    .parse()
                    .map_err(|_| "--pos-bits must be an integer in 12..=16")?;
                if !(12..=16).contains(&v) {
                    return Err("--pos-bits must be in 12..=16".into());
                }
                opts.pos_bits = v;
            }
            "--normal-bits" => {
                i += 1;
                let v: u8 = args
                    .get(i)
                    .ok_or("--normal-bits requires a value")?
                    .parse()
                    .map_err(|_| "--normal-bits must be 8 or 10")?;
                opts.normal_precision =
                    NormalPrecision::from_bits(v).map_err(|_| "--normal-bits must be 8 or 10")?;
            }
            "--meshlets" => {
                opts.index_mode = IndexMode::Meshlets;
            }
            "--no-meshlets" => {
                opts.index_mode = IndexMode::FifoOnly;
            }
            "--global-grid" => {
                opts.global_grid = true;
            }
            "--recoil-splits" => {
                i += 1;
                let v: u8 = args
                    .get(i)
                    .ok_or("--recoil-splits requires a value")?
                    .parse()
                    .map_err(|_| "--recoil-splits must be 0, 1, 4, 8, or 16")?;
                if !matches!(v, 0 | 1 | 4 | 8 | 16) {
                    return Err("--recoil-splits must be 0, 1, 4, 8, or 16".into());
                }
                opts.recoil = RecoilConfig::splits(v);
            }
            "--no-compress-scene" => {
                opts.compress_scene_json = false;
            }
            flag if flag.starts_with('-') => {
                return Err(format!("unknown option {flag}"));
            }
            other => pos.push(other.to_string()),
        }
        i += 1;
    }
    Ok((opts, pos))
}

fn write_file_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy())
        .unwrap_or_else(|| "out".into());
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{name}.{}.tmp.{seq}", process::id()));
    let write_res = (|| -> io::Result<()> {
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp_path, path)?;
        Ok(())
    })();
    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_res.map_err(|e| e.to_string())
}

fn cmd_pack(args: &[String]) -> Result<(), String> {
    let (opts, pos) = parse_encode_options(args)?;
    if pos.len() != 2 {
        return Err("pack needs [options] <in.glb> <out.smp>".into());
    }
    let glb = fs::read(&pos[0]).map_err(|e| e.to_string())?;
    let packed = pack_glb_with_options(&glb, &opts).map_err(|e| e.to_string())?;
    write_file_atomic(Path::new(&pos[1]), &packed)?;
    Ok(())
}

fn cmd_unpack(args: &[String]) -> Result<(), String> {
    if args.len() != 2 {
        return Err("unpack needs <in.smp> <out.glb>".into());
    }
    let packed = fs::read(&args[0]).map_err(|e| e.to_string())?;
    let glb = unpack_glb(&packed).map_err(|e| e.to_string())?;
    write_file_atomic(Path::new(&args[1]), &glb)?;
    Ok(())
}

fn cmd_info(args: &[String]) -> Result<(), String> {
    if args.len() != 1 {
        return Err("info needs <in.smp>".into());
    }
    let packed = fs::read(&args[0]).map_err(|e| e.to_string())?;
    let hdr = read_header(&packed).map_err(|e| e.to_string())?;
    let decoded = decode(&packed).map_err(|e| e.to_string())?;
    let mut verts = 0u64;
    let mut indices = 0u64;
    let mut attrs = 0usize;
    for prim in &decoded.prims {
        verts += prim.vertex_count as u64;
        indices += prim.index_count as u64;
        attrs += prim.attrs.len();
    }
    println!("path {}", args[0]);
    println!("bytes {}", packed.len());
    println!("magic {}", String::from_utf8_lossy(MAGIC));
    println!("version {}", hdr.version);
    println!("flags 0x{:02x}", hdr.flags);
    println!("has_scene {}", hdr.has_scene());
    println!("scene_json_compressed {}", hdr.scene_json_compressed());
    println!("global_grid {}", hdr.global_grid());
    println!("recoil_splits {}", hdr.recoil_splits());
    println!("pos_bits {}", hdr.pos_bits);
    println!("normal_bits {}", hdr.normal_bits);
    println!("header_crc32 0x{:08x}", hdr.header_crc32);
    println!("mesh_packed_bytes {}", hdr.mesh_len);
    println!("scene_packed_bytes {}", hdr.scene_len);
    println!("prims {}", decoded.prims.len());
    println!("vertices {verts}");
    println!("indices {indices}");
    println!("attrs {attrs}");
    Ok(())
}

fn cmd_verify(args: &[String]) -> Result<(), String> {
    let (opts, pos) = parse_encode_options(args)?;
    if pos.len() != 1 {
        return Err("verify needs [options] <in.glb>".into());
    }
    let report = roundtrip(&pos[0], &opts)?;
    print_roundtrip(&pos[0], &report);
    if !report.counts_ok
        || !report.indices_ok
        || !report.int_attrs_ok
        || !report.scene_ok
        || !report.glb_ok
    {
        return Err(
            "verify failed: counts, indices, int attributes, scene, or GLB rebuild mismatch".into(),
        );
    }
    Ok(())
}

fn cmd_measure(args: &[String]) -> Result<(), String> {
    let (opts, pos) = parse_encode_options(args)?;
    if pos.is_empty() {
        return Err("measure needs [options] <in.glb>...".into());
    }
    for path in &pos {
        measure_one(path, &opts)?;
    }
    Ok(())
}

struct Roundtrip {
    raw_bytes: usize,
    packed_bytes: usize,
    mesh_packed_bytes: u64,
    scene_packed_bytes: u64,
    pos_bits: u8,
    normal_bits: u8,
    global_grid: bool,
    glb_bytes: usize,
    counts_ok: bool,
    indices_ok: bool,
    int_attrs_ok: bool,
    scene_ok: bool,
    glb_ok: bool,
    max_pos_m: f32,
    max_normal_deg: f32,
    max_attr_abs: f32,
    scene_stats: SceneStats,
}

fn roundtrip(path: &str, opts: &EncodeOptions) -> Result<Roundtrip, String> {
    let glb = fs::read(path).map_err(|e| e.to_string())?;
    let mesh = parse_glb(&glb).map_err(|e| e.to_string())?;
    let packed = encode_with_options(&mesh, opts).map_err(|e| e.to_string())?;
    let hdr = read_header(&packed).map_err(|e| e.to_string())?;
    let decoded = decode(&packed).map_err(|e| e.to_string())?;
    let err = compare_quant(&mesh, &decoded).map_err(|e| e.to_string())?;
    let rebuilt = unpack_glb(&packed).map_err(|e| e.to_string())?;
    let rebuilt_mesh = parse_glb(&rebuilt).map_err(|e| e.to_string())?;
    let rebuilt_err =
        compare_quant(&mesh, &as_decoded(&rebuilt_mesh)).map_err(|e| e.to_string())?;
    let scene_ok = mesh.scene_stats == rebuilt_mesh.scene_stats;
    let glb_ok = rebuilt_err.counts_ok
        && rebuilt_err.indices_ok
        && rebuilt_err.int_attrs_ok
        && scene_ok
        && rebuilt.len() >= 12
        && &rebuilt[0..4] == b"glTF";
    Ok(Roundtrip {
        raw_bytes: glb.len(),
        packed_bytes: packed.len(),
        mesh_packed_bytes: hdr.mesh_len,
        scene_packed_bytes: hdr.scene_len,
        pos_bits: hdr.pos_bits,
        normal_bits: hdr.normal_bits,
        global_grid: hdr.global_grid(),
        glb_bytes: rebuilt.len(),
        counts_ok: err.counts_ok && rebuilt_err.counts_ok,
        indices_ok: err.indices_ok && rebuilt_err.indices_ok,
        int_attrs_ok: err.int_attrs_ok && rebuilt_err.int_attrs_ok,
        scene_ok,
        glb_ok,
        max_pos_m: err.max_pos_m.max(rebuilt_err.max_pos_m),
        max_normal_deg: err.max_normal_deg.max(rebuilt_err.max_normal_deg),
        max_attr_abs: err.max_attr_abs.max(rebuilt_err.max_attr_abs),
        scene_stats: rebuilt_mesh.scene_stats,
    })
}

fn as_decoded(mesh: &GlbMesh) -> DecodedMesh {
    DecodedMesh {
        prims: mesh.prims.clone(),
        scene: None,
    }
}

fn print_roundtrip(path: &str, report: &Roundtrip) {
    println!(
        "verify path {path} raw_bytes {} packed_bytes {} mesh_packed_bytes {} scene_packed_bytes {} pos_bits {} normal_bits {} global_grid {} glb_bytes {} counts_ok {} indices_ok {} int_attrs_ok {} scene_ok {} glb_ok {} max_pos_m {:.9} max_normal_deg {:.6} max_attr_abs {:.9} nodes {} materials {} images {} skins {} animations {}",
        report.raw_bytes,
        report.packed_bytes,
        report.mesh_packed_bytes,
        report.scene_packed_bytes,
        report.pos_bits,
        report.normal_bits,
        report.global_grid,
        report.glb_bytes,
        report.counts_ok,
        report.indices_ok,
        report.int_attrs_ok,
        report.scene_ok,
        report.glb_ok,
        report.max_pos_m,
        report.max_normal_deg,
        report.max_attr_abs,
        report.scene_stats.node_count,
        report.scene_stats.material_count,
        report.scene_stats.image_count,
        report.scene_stats.skin_count,
        report.scene_stats.animation_count,
    );
}

fn extract_mesh_bytes(mesh: &GlbMesh) -> Vec<u8> {
    let cap: usize = mesh
        .prims
        .iter()
        .map(|p| p.attrs.iter().map(|a| a.bytes.len()).sum::<usize>() + p.indices.len())
        .sum();
    let mut out = Vec::with_capacity(cap);
    for prim in &mesh.prims {
        for attr in &prim.attrs {
            out.extend_from_slice(&attr.bytes);
        }
        out.extend_from_slice(&prim.indices);
    }
    out
}

fn measure_one(path: &str, opts: &EncodeOptions) -> Result<(), String> {
    let glb = fs::read(path).map_err(|e| e.to_string())?;
    let mesh = parse_glb(&glb).map_err(|e| e.to_string())?;
    let extracted = extract_mesh_bytes(&mesh);
    let packed = encode_with_options(&mesh, opts).map_err(|e| e.to_string())?;
    let hdr = read_header(&packed).map_err(|e| e.to_string())?;
    let decoded = decode(&packed).map_err(|e| e.to_string())?;
    let err = compare_quant(&mesh, &decoded).map_err(|e| e.to_string())?;

    let mut total_tris = 0u64;
    let mut total_idx_packed = 0usize;
    let mut meshlet_prims = 0usize;
    for prim in &mesh.prims {
        if prim.mode == 4 && prim.index_count > 0 {
            total_tris += (prim.index_count / 3) as u64;
            if let Ok((tag, payload, _)) = encode_indices_with_options(
                &prim.indices,
                prim.index_comp_type,
                prim.mode,
                opts.index_mode,
                opts.recoil,
            ) {
                total_idx_packed += payload.len();
                if tag == sub_meshpack_core::index_codec::IDX_MESHLET_STRIP {
                    meshlet_prims += 1;
                }
            }
        }
    }

    let checked_glb = unpack_glb(&packed).map_err(|e| e.to_string())?;
    black_box(checked_glb.len());
    let (decode_mesh_ms, unpack_glb_ms) = median_pair_ms(
        || {
            let d = decode(&packed).map_err(|e| e.to_string())?;
            black_box(d.prims.len());
            Ok(())
        },
        || {
            let g = unpack_glb(&packed).map_err(|e| e.to_string())?;
            black_box(g.len());
            Ok(())
        },
    )?;
    let raw_read_ms = median_ms(|| {
        let b = fs::read(path).map_err(|e| e.to_string())?;
        black_box(b.len());
        Ok(())
    })?;
    let zstd_mesh = zstd_baseline_bytes(&extracted, "mesh");
    let zstd_glb = zstd_baseline_bytes(&glb, "glb");
    let mesh_packed_bytes = hdr.mesh_len as usize;
    let total_packed_bytes = packed.len();

    println!("=== measure {path} ===");
    println!(
        "profile pos_bits={} normal_bits={} index_mode={:?} global_grid={} recoil_splits={}",
        hdr.pos_bits,
        hdr.normal_bits,
        opts.index_mode,
        hdr.global_grid(),
        opts.recoil.num_splits
    );
    println!("raw_bytes {}", glb.len());
    println!("mesh_bytes {}", mesh.mesh_bytes);
    println!("extracted_mesh_bytes {}", extracted.len());
    println!("image_bytes {}", mesh.image_bytes);
    println!("other_view_bytes {}", mesh.other_view_bytes);
    println!("mesh_packed_bytes {mesh_packed_bytes}");
    println!("scene_packed_bytes {}", hdr.scene_len);
    println!("total_packed_bytes {total_packed_bytes}");
    println!(
        "ratio_raw_to_total {:.2}x",
        glb.len() as f64 / total_packed_bytes.max(1) as f64
    );
    if total_tris > 0 {
        println!("triangles {total_tris}");
        println!("index_packed_bytes {total_idx_packed}");
        println!(
            "index_bytes_per_tri {:.4}",
            total_idx_packed as f64 / total_tris as f64
        );
        println!("meshlet_prims {meshlet_prims}/{}", mesh.prims.len());
    }
    println!("decode_mesh_ms {decode_mesh_ms:.4}");
    println!("unpack_glb_ms {unpack_glb_ms:.4}");
    if let Ok(st) = decode_phase_stats(&packed) {
        println!(
            "decode_phases_ms idx={:.4} plan={:.4} entropy={:.4} finish={:.4} par_stage1={:.4} par_finish={:.4}",
            st.serial_idx_ms,
            st.serial_plan_ms,
            st.serial_entropy_ms,
            st.serial_finish_ms,
            st.par_stage1_ms,
            st.par_finish_ms,
        );
        if !st.prim0_codecs.is_empty() {
            println!("prim0_codecs {}", st.prim0_codecs);
        }
    }
    println!("raw_read_median_ms {raw_read_ms:.4}");

    // Report Recoil 1-split vs 16-split decode scaling on extracted stream when >= 64 KiB.
    if extracted.len() >= 65536 {
        let recoil_buf = rans::encode_rans_recoil(&extracted, RecoilConfig::splits(16));
        let checked_1 = rans::decode_rans_recoil_with_splits(&recoil_buf, extracted.len(), 1)
            .map_err(|e| e.to_string())?;
        let checked_16 = rans::decode_rans_recoil_with_splits(&recoil_buf, extracted.len(), 16)
            .map_err(|e| e.to_string())?;
        black_box((checked_1.len(), checked_16.len()));
        let recoil_1_ms = median_ms(|| {
            let d = rans::decode_rans_recoil_with_splits(&recoil_buf, extracted.len(), 1)
                .map_err(|e| e.to_string())?;
            black_box(d.len());
            Ok(())
        })?;
        let recoil_16_ms = median_ms(|| {
            let d = rans::decode_rans_recoil_with_splits(&recoil_buf, extracted.len(), 16)
                .map_err(|e| e.to_string())?;
            black_box(d.len());
            Ok(())
        })?;
        println!("recoil_stream_bytes {}", recoil_buf.len());
        println!("recoil_1split_ms {recoil_1_ms:.4}");
        println!("recoil_16split_ms {recoil_16_ms:.4}");
        println!(
            "recoil_speedup {:.2}x",
            recoil_1_ms / recoil_16_ms.max(1e-9)
        );
    }

    println!("counts_ok {}", err.counts_ok);
    println!("indices_ok {}", err.indices_ok);
    println!("int_attrs_ok {}", err.int_attrs_ok);
    println!("max_pos_m {:.9}", err.max_pos_m);
    println!("max_normal_deg {:.6}", err.max_normal_deg);
    println!("max_attr_abs {:.9}", err.max_attr_abs);
    println!(
        "scene_counts nodes={} materials={} images={} skins={} animations={}",
        mesh.scene_stats.node_count,
        mesh.scene_stats.material_count,
        mesh.scene_stats.image_count,
        mesh.scene_stats.skin_count,
        mesh.scene_stats.animation_count,
    );
    println!(
        "beats_extracted_mesh_size {}",
        mesh_packed_bytes < extracted.len()
    );
    println!("beats_raw_size {}", total_packed_bytes < glb.len());
    println!("faster_than_raw_read {}", decode_mesh_ms < raw_read_ms);

    match zstd_mesh {
        Some(z) => {
            println!("zstd19_mesh_bytes {}", z.bytes);
            println!("zstd19_mesh_decode_median_ms {:.4}", z.decode_median_ms);
            println!("zstd19_mesh_decode_timer {}", z.timer);
            println!("beats_zstd19_mesh_size {}", mesh_packed_bytes < z.bytes);
            println!(
                "ratio_zstd19_mesh_to_smp_mesh {:.2}x",
                z.bytes as f64 / mesh_packed_bytes.max(1) as f64
            );
            println!(
                "faster_than_zstd19_mesh_decode {}",
                decode_mesh_ms < z.decode_median_ms
            );
        }
        None => println!("zstd19_mesh unavailable"),
    }
    match zstd_glb {
        Some(z) => {
            println!("zstd19_glb_bytes {}", z.bytes);
            println!("zstd19_glb_decode_median_ms {:.4}", z.decode_median_ms);
            println!("zstd19_glb_decode_timer {}", z.timer);
            println!("beats_zstd19_glb_size {}", total_packed_bytes < z.bytes);
            println!(
                "faster_than_zstd19_glb_decode {}",
                unpack_glb_ms < z.decode_median_ms
            );
        }
        None => println!("zstd19_glb unavailable"),
    }
    if !err.counts_ok || !err.indices_ok || !err.int_attrs_ok {
        return Err(format!(
            "measure failed counts/indices/int_attrs for {path}"
        ));
    }
    Ok(())
}

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn unique_temp_path(tag: &str, ext: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    env::temp_dir().join(format!("sub-meshpack-{}-{seq}-{tag}.{ext}", process::id()))
}

struct ZstdResult {
    bytes: usize,
    decode_median_ms: f64,
    timer: &'static str,
}

fn zstd_baseline_bytes(data: &[u8], tag: &str) -> Option<ZstdResult> {
    let zstd = which_zstd()?;
    let tmp = TempFileGuard(unique_temp_path(tag, "zst"));
    let mut child = Command::new(&zstd)
        .args(["-19", "-q", "-f"])
        .arg(format!("--stream-size={}", data.len()))
        .arg("-o")
        .arg(&tmp.0)
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    {
        let mut stdin = child.stdin.take()?;
        stdin.write_all(data).ok()?;
    }
    let status = child.wait().ok()?;
    if !status.success() {
        return None;
    }
    let zbytes = fs::metadata(&tmp.0).ok()?.len() as usize;
    let (decode_median_ms, timer) = match time_zstd_python(&tmp.0, data.len()) {
        Some(ms) => (ms, "python3-zstandard-in-memory"),
        None => (
            time_zstd_cli(&zstd, &tmp.0)?,
            "zstd-cli-decompress-with-spawn",
        ),
    };
    Some(ZstdResult {
        bytes: zbytes,
        decode_median_ms,
        timer,
    })
}

fn time_zstd_python(zst_path: &Path, raw_len: usize) -> Option<f64> {
    let script = format!(
        concat!(
            "import sys, time, zstandard\n",
            "comp = open(sys.argv[1], 'rb').read()\n",
            "raw_len = int(sys.argv[2])\n",
            "d = zstandard.ZstdDecompressor()\n",
            "try:\n",
            "    d.decompress(comp)\n",
            "    fn = lambda: d.decompress(comp)\n",
            "except zstandard.ZstdError:\n",
            "    if raw_len > 0:\n",
            "        try:\n",
            "            d.decompress(comp, max_output_size=raw_len)\n",
            "            fn = lambda: d.decompress(comp, max_output_size=raw_len)\n",
            "        except zstandard.ZstdError:\n",
            "            fn = lambda: d.decompressobj().decompress(comp)\n",
            "    else:\n",
            "        fn = lambda: d.decompressobj().decompress(comp)\n",
            "for _ in range({WARMUP}):\n",
            "    fn()\n",
            "ts = []\n",
            "for _ in range({ROUNDS}):\n",
            "    t = time.perf_counter()\n",
            "    fn()\n",
            "    ts.append((time.perf_counter() - t) * 1000.0)\n",
            "ts.sort()\n",
            "print(ts[len(ts) // 2])\n",
        ),
        WARMUP = WARMUP,
        ROUNDS = ROUNDS,
    );
    let out = Command::new("python3")
        .arg("-c")
        .arg(&script)
        .arg(zst_path)
        .arg(raw_len.to_string())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let ms: f64 = String::from_utf8_lossy(&out.stdout).trim().parse().ok()?;
    if ms.is_finite() && ms >= 0.0 {
        Some(ms)
    } else {
        None
    }
}

fn time_zstd_cli(zstd: &str, zst_path: &Path) -> Option<f64> {
    let ok = Command::new(zstd)
        .args(["-dq", "-c"])
        .arg(zst_path)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .ok()?
        .success();
    if !ok {
        return None;
    }
    let ms = median_ms(|| {
        let status = Command::new(zstd)
            .args(["-dq", "-c"])
            .arg(zst_path)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map_err(|e| e.to_string())?;
        if !status.success() {
            return Err("zstd decompress failed".into());
        }
        Ok(())
    })
    .ok()?;
    Some(ms)
}

fn which_zstd() -> Option<String> {
    if Command::new("zstd")
        .arg("--version")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .is_some()
    {
        Some("zstd".into())
    } else {
        None
    }
}

fn median_ms(mut f: impl FnMut() -> Result<(), String>) -> Result<f64, String> {
    for _ in 0..WARMUP {
        f()?;
    }
    let mut ts = Vec::with_capacity(ROUNDS);
    for _ in 0..ROUNDS {
        let t0 = Instant::now();
        f()?;
        ts.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Ok(ts[ROUNDS / 2])
}

/// Symmetrically warm up two related closures (e.g. `decode` and `unpack_glb`)
/// so Rayon worker pools, CPU P-states, and allocator arenas are settled before
/// timing, then measure them in alternating-order interleaved rounds.
fn median_pair_ms(
    mut f_a: impl FnMut() -> Result<(), String>,
    mut f_b: impl FnMut() -> Result<(), String>,
) -> Result<(f64, f64), String> {
    for _ in 0..WARMUP {
        f_a()?;
        f_b()?;
    }
    let mut ts_a = Vec::with_capacity(ROUNDS);
    let mut ts_b = Vec::with_capacity(ROUNDS);
    for round in 0..ROUNDS {
        if round % 2 == 0 {
            let t0 = Instant::now();
            f_a()?;
            ts_a.push(t0.elapsed().as_secs_f64() * 1000.0);
            let t1 = Instant::now();
            f_b()?;
            ts_b.push(t1.elapsed().as_secs_f64() * 1000.0);
        } else {
            let t1 = Instant::now();
            f_b()?;
            ts_b.push(t1.elapsed().as_secs_f64() * 1000.0);
            let t0 = Instant::now();
            f_a()?;
            ts_a.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
    }
    ts_a.sort_by(|a, b| a.partial_cmp(b).unwrap());
    ts_b.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Ok((ts_a[ROUNDS / 2], ts_b[ROUNDS / 2]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sub_meshpack_core::{AttrStream, PrimMesh};

    fn make_scene_triangle_glb() -> Vec<u8> {
        let mut pos = Vec::new();
        for v in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
            pos.extend_from_slice(&v.to_le_bytes());
        }
        let mut norm = Vec::new();
        for v in [0.0f32, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0] {
            norm.extend_from_slice(&v.to_le_bytes());
        }
        let joints: Vec<u8> = vec![0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0];
        let mut idx = Vec::new();
        for i in [0u32, 1, 2] {
            idx.extend_from_slice(&i.to_le_bytes());
        }
        let fake_png: Vec<u8> = vec![0x89, b'P', b'N', b'G', 1, 2, 3, 4];

        let mut bin = Vec::new();
        let pos_off = 0usize;
        bin.extend_from_slice(&pos);
        let norm_off = bin.len();
        bin.extend_from_slice(&norm);
        let joints_off = bin.len();
        bin.extend_from_slice(&joints);
        let idx_off = bin.len();
        bin.extend_from_slice(&idx);
        let img_off = bin.len();
        bin.extend_from_slice(&fake_png);
        while bin.len() % 4 != 0 {
            bin.push(0);
        }

        let json_str = format!(
            r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{}}}],"bufferViews":[{{"buffer":0,"byteOffset":{pos_off},"byteLength":{},"target":34962}},{{"buffer":0,"byteOffset":{norm_off},"byteLength":{},"target":34962}},{{"buffer":0,"byteOffset":{joints_off},"byteLength":{},"target":34962}},{{"buffer":0,"byteOffset":{idx_off},"byteLength":{},"target":34963}},{{"buffer":0,"byteOffset":{img_off},"byteLength":{}}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}},{{"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"}},{{"bufferView":2,"componentType":5121,"count":3,"type":"VEC4"}},{{"bufferView":3,"componentType":5125,"count":3,"type":"SCALAR"}}],"materials":[{{"name":"m0"}}],"images":[{{"mimeType":"image/png","bufferView":4}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1,"JOINTS_0":2}},"indices":3,"material":0}}]}}],"nodes":[{{"mesh":0}}],"scenes":[{{"nodes":[0]}}],"scene":0}}"#,
            bin.len(),
            pos.len(),
            norm.len(),
            joints.len(),
            idx.len(),
            fake_png.len(),
        );
        let mut js = json_str.into_bytes();
        while js.len() % 4 != 0 {
            js.push(b' ');
        }
        let total = 12 + 8 + js.len() + 8 + bin.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(js.len() as u32).to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(&js);
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(b"BIN\0");
        out.extend_from_slice(&bin);
        out
    }

    #[test]
    fn parse_cli_options() {
        let args: Vec<String> = [
            "--pos-bits",
            "14",
            "--normal-bits",
            "8",
            "--meshlets",
            "--global-grid",
            "--recoil-splits",
            "8",
            "in.glb",
            "out.smp",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let (opts, pos) = parse_encode_options(&args).unwrap();
        assert_eq!(opts.pos_bits, 14);
        assert_eq!(opts.normal_precision, NormalPrecision::Bits8);
        assert_eq!(opts.index_mode, IndexMode::Meshlets);
        assert!(opts.global_grid);
        assert_eq!(opts.recoil, RecoilConfig::splits(8));
        assert_eq!(pos, vec!["in.glb", "out.smp"]);
    }

    #[test]
    fn extract_mesh_bytes_concatenates_attrs_and_indices() {
        let mesh = GlbMesh {
            file_bytes: 100,
            json_bytes: 40,
            bin_bytes: 60,
            image_bytes: 20,
            mesh_bytes: 10,
            other_view_bytes: 30,
            scene_stats: SceneStats::default(),
            prims: vec![PrimMesh {
                vertex_count: 1,
                index_count: 2,
                index_comp_type: 5123,
                mode: 4,
                attrs: vec![
                    AttrStream {
                        name: "POSITION".into(),
                        comp_type: 5126,
                        ncomp: 3,
                        normalized: false,
                        count: 1,
                        bytes: vec![1, 2, 3, 4],
                    },
                    AttrStream {
                        name: "TEXCOORD_0".into(),
                        comp_type: 5126,
                        ncomp: 2,
                        normalized: false,
                        count: 1,
                        bytes: vec![5, 6],
                    },
                ],
                indices: vec![7, 8, 9, 10],
            }],
            scene: None,
        };
        assert_eq!(
            extract_mesh_bytes(&mesh),
            vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        );
    }

    #[test]
    fn temp_path_uses_env_temp_dir_and_cleans_up() {
        let p1 = unique_temp_path("a", "zst");
        let p2 = unique_temp_path("a", "zst");
        assert!(p1.starts_with(env::temp_dir()));
        assert_ne!(p1, p2);
        let name = p1.file_name().unwrap().to_str().unwrap();
        assert!(name.contains(&process::id().to_string()));
        {
            let guard = TempFileGuard(p1.clone());
            fs::write(&guard.0, b"test").unwrap();
            assert!(guard.0.exists());
        }
        assert!(!p1.exists());
    }

    #[test]
    fn roundtrip_and_profile_work_on_scene_glb() {
        let glb = make_scene_triangle_glb();
        let tmp = TempFileGuard(unique_temp_path("tri", "glb"));
        fs::write(&tmp.0, &glb).unwrap();
        let report = roundtrip(tmp.0.to_str().unwrap(), &EncodeOptions::default()).unwrap();
        assert!(report.counts_ok);
        assert!(report.indices_ok);
        assert!(report.int_attrs_ok);
        assert!(report.scene_ok);
        assert!(report.glb_ok);
        assert!(report.max_pos_m < 1e-4);
        assert!(report.max_normal_deg <= 0.2);
        assert_eq!(report.scene_stats.node_count, 1);
        assert_eq!(report.scene_stats.material_count, 1);
        assert_eq!(report.scene_stats.image_count, 1);
        assert!(report.mesh_packed_bytes > 0);
        assert!(report.scene_packed_bytes > 0);

        let web_opts = EncodeOptions {
            pos_bits: 14,
            normal_precision: NormalPrecision::Bits8,
            index_mode: IndexMode::Meshlets,
            global_grid: true,
            ..EncodeOptions::default()
        };
        let web_report = roundtrip(tmp.0.to_str().unwrap(), &web_opts).unwrap();
        assert!(web_report.counts_ok && web_report.indices_ok && web_report.int_attrs_ok);
        assert!(web_report.scene_ok && web_report.glb_ok);
        assert_eq!(web_report.pos_bits, 14);
        assert_eq!(web_report.normal_bits, 8);
        assert!(web_report.global_grid);

        if which_zstd().is_some() {
            let mesh = parse_glb(&glb).unwrap();
            let extracted = extract_mesh_bytes(&mesh);
            let res = zstd_baseline_bytes(&extracted, "test").unwrap();
            assert!(res.bytes > 0);
            assert!(res.decode_median_ms >= 0.0);

            let has_py_zstd = Command::new("python3")
                .args(["-c", "import zstandard"])
                .status()
                .ok()
                .filter(|s| s.success())
                .is_some();
            if has_py_zstd {
                assert_eq!(res.timer, "python3-zstandard-in-memory");

                // Also verify fallback when a .zst frame omits content_size.
                let no_size = TempFileGuard(unique_temp_path("nosize", "zst"));
                let mut child = Command::new("zstd")
                    .args(["-19", "-q", "-f", "-o"])
                    .arg(&no_size.0)
                    .arg("-")
                    .stdin(Stdio::piped())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
                    .unwrap();
                child.stdin.take().unwrap().write_all(&extracted).unwrap();
                assert!(child.wait().unwrap().success());
                let fallback_ms = time_zstd_python(&no_size.0, extracted.len())
                    .expect("python3-zstandard fallback without content_size");
                assert!(fallback_ms >= 0.0);
            }
        }
    }
}
