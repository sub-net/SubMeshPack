//! `sub-meshpack` CLI: pack, unpack, info, verify, measure.

use std::env;
use std::fs;
use std::hint::black_box;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{self, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use sub_meshpack_core::{
    compare_quant, decode, encode, pack_glb, parse_glb, unpack_glb, GlbMesh, MAGIC, MODE_QUANT16,
    VERSION,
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
        "sub-meshpack pack <in.glb> <out.smp>
sub-meshpack unpack <in.smp> <out.glb>
sub-meshpack info <in.smp>
sub-meshpack verify <in.glb>
sub-meshpack measure <in.glb>..."
    );
}

fn usage_and_exit() -> ! {
    print_usage();
    process::exit(2);
}

fn cmd_pack(args: &[String]) -> Result<(), String> {
    if args.len() != 2 {
        return Err("pack needs <in.glb> <out.smp>".into());
    }
    let glb = fs::read(&args[0]).map_err(|e| e.to_string())?;
    let packed = pack_glb(&glb).map_err(|e| e.to_string())?;
    fs::write(&args[1], packed).map_err(|e| e.to_string())?;
    Ok(())
}

fn cmd_unpack(args: &[String]) -> Result<(), String> {
    if args.len() != 2 {
        return Err("unpack needs <in.smp> <out.glb>".into());
    }
    let packed = fs::read(&args[0]).map_err(|e| e.to_string())?;
    let glb = unpack_glb(&packed).map_err(|e| e.to_string())?;
    fs::write(&args[1], glb).map_err(|e| e.to_string())?;
    Ok(())
}

fn cmd_info(args: &[String]) -> Result<(), String> {
    if args.len() != 1 {
        return Err("info needs <in.smp>".into());
    }
    let packed = fs::read(&args[0]).map_err(|e| e.to_string())?;
    if packed.len() < 10 || &packed[0..4] != MAGIC {
        return Err("not an SMP1 file".into());
    }
    let decoded = decode(&packed).map_err(|e| e.to_string())?;
    let mut verts = 0u32;
    let mut indices = 0u32;
    let mut attrs = 0usize;
    for prim in &decoded.prims {
        verts += prim.vertex_count;
        indices += prim.index_count;
        attrs += prim.attrs.len();
    }
    println!("path {}", args[0]);
    println!("bytes {}", packed.len());
    println!("magic {}", String::from_utf8_lossy(MAGIC));
    println!("version {VERSION}");
    println!("mode {MODE_QUANT16}");
    println!("prims {}", decoded.prims.len());
    println!("vertices {verts}");
    println!("indices {indices}");
    println!("attrs {attrs}");
    Ok(())
}

fn cmd_verify(args: &[String]) -> Result<(), String> {
    if args.len() != 1 {
        return Err("verify needs <in.glb>".into());
    }
    let report = roundtrip(&args[0])?;
    print_roundtrip(&args[0], &report);
    if !report.counts_ok || !report.indices_ok || !report.glb_ok {
        return Err("verify failed: counts, indices, or GLB rebuild mismatch".into());
    }
    Ok(())
}

fn cmd_measure(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("measure needs at least one GLB path".into());
    }
    for path in args {
        measure_one(path)?;
    }
    Ok(())
}

struct Roundtrip {
    raw_bytes: usize,
    packed_bytes: usize,
    glb_bytes: usize,
    counts_ok: bool,
    indices_ok: bool,
    glb_ok: bool,
    max_pos_m: f32,
    max_attr_abs: f32,
}

fn roundtrip(path: &str) -> Result<Roundtrip, String> {
    let glb = fs::read(path).map_err(|e| e.to_string())?;
    let mesh = parse_glb(&glb).map_err(|e| e.to_string())?;
    let packed = encode(&mesh).map_err(|e| e.to_string())?;
    let decoded = decode(&packed).map_err(|e| e.to_string())?;
    let err = compare_quant(&mesh, &decoded).map_err(|e| e.to_string())?;
    let rebuilt = unpack_glb(&packed).map_err(|e| e.to_string())?;
    let rebuilt_mesh = parse_glb(&rebuilt).map_err(|e| e.to_string())?;
    let rebuilt_err =
        compare_quant(&mesh, &as_decoded(&rebuilt_mesh)).map_err(|e| e.to_string())?;
    let glb_ok = rebuilt_err.counts_ok
        && rebuilt_err.indices_ok
        && rebuilt.len() >= 12
        && &rebuilt[0..4] == b"glTF";
    Ok(Roundtrip {
        raw_bytes: glb.len(),
        packed_bytes: packed.len(),
        glb_bytes: rebuilt.len(),
        counts_ok: err.counts_ok && rebuilt_err.counts_ok,
        indices_ok: err.indices_ok && rebuilt_err.indices_ok,
        glb_ok,
        max_pos_m: err.max_pos_m.max(rebuilt_err.max_pos_m),
        max_attr_abs: err.max_attr_abs.max(rebuilt_err.max_attr_abs),
    })
}

fn as_decoded(mesh: &sub_meshpack_core::GlbMesh) -> sub_meshpack_core::DecodedMesh {
    sub_meshpack_core::DecodedMesh {
        prims: mesh.prims.clone(),
    }
}

fn print_roundtrip(path: &str, report: &Roundtrip) {
    println!(
        "verify path {path} raw_bytes {} packed_bytes {} glb_bytes {} counts_ok {} indices_ok {} glb_ok {} max_pos_m {:.9} max_attr_abs {:.9}",
        report.raw_bytes,
        report.packed_bytes,
        report.glb_bytes,
        report.counts_ok,
        report.indices_ok,
        report.glb_ok,
        report.max_pos_m,
        report.max_attr_abs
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

fn measure_one(path: &str) -> Result<(), String> {
    let glb = fs::read(path).map_err(|e| e.to_string())?;
    let mesh = parse_glb(&glb).map_err(|e| e.to_string())?;
    let extracted = extract_mesh_bytes(&mesh);
    let packed = encode(&mesh).map_err(|e| e.to_string())?;
    let decoded = decode(&packed).map_err(|e| e.to_string())?;
    let err = compare_quant(&mesh, &decoded).map_err(|e| e.to_string())?;
    let decode_ms = median_ms(|| {
        let d = decode(&packed).expect("decode");
        black_box(d.prims.len());
    });
    let raw_read_ms = median_ms(|| {
        let b = fs::read(path).expect("read");
        black_box(b.len());
    });
    let zstd_glb = zstd_baseline_bytes(&glb, "glb");
    let zstd_mesh = zstd_baseline_bytes(&extracted, "mesh");
    println!("=== measure {path} ===");
    println!("raw_bytes {}", glb.len());
    println!("mesh_bytes {}", mesh.mesh_bytes);
    println!("extracted_mesh_bytes {}", extracted.len());
    println!("image_bytes {}", mesh.image_bytes);
    println!("other_view_bytes {}", mesh.other_view_bytes);
    println!("packed_bytes {}", packed.len());
    println!("decode_median_ms {decode_ms:.4}");
    println!("raw_read_median_ms {raw_read_ms:.4}");
    println!("counts_ok {}", err.counts_ok);
    println!("indices_ok {}", err.indices_ok);
    println!("max_pos_m {:.9}", err.max_pos_m);
    println!("max_attr_abs {:.9}", err.max_attr_abs);
    println!("beats_raw_size {}", packed.len() < glb.len());
    println!("beats_extracted_mesh_size {}", packed.len() < extracted.len());
    println!("faster_than_raw_read {}", decode_ms < raw_read_ms);
    match zstd_glb {
        Some(z) => {
            println!("zstd19_glb_bytes {}", z.bytes);
            println!("zstd19_glb_decode_median_ms {:.4}", z.decode_median_ms);
            println!("zstd19_glb_decode_timer {}", z.timer);
            println!("beats_zstd19_glb_size {}", packed.len() < z.bytes);
            println!(
                "faster_than_zstd19_glb_decode {}",
                decode_ms < z.decode_median_ms
            );
        }
        None => println!("zstd19_glb unavailable"),
    }
    match zstd_mesh {
        Some(z) => {
            println!("zstd19_mesh_bytes {}", z.bytes);
            println!("zstd19_mesh_decode_median_ms {:.4}", z.decode_median_ms);
            println!("zstd19_mesh_decode_timer {}", z.timer);
            println!("beats_zstd19_mesh_size {}", packed.len() < z.bytes);
            println!(
                "faster_than_zstd19_mesh_decode {}",
                decode_ms < z.decode_median_ms
            );
        }
        None => println!("zstd19_mesh unavailable"),
    }
    if !err.counts_ok || !err.indices_ok {
        return Err(format!("measure failed counts/indices for {path}"));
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
        .args(["-19", "-q", "-f", "-o"])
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
    let (decode_median_ms, timer) = match time_zstd_python(&tmp.0) {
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

fn time_zstd_python(zst_path: &Path) -> Option<f64> {
    let script = format!(
        "import sys, time, zstandard\n\
         comp = open(sys.argv[1], 'rb').read()\n\
         d = zstandard.ZstdDecompressor()\n\
         for _ in range({WARMUP}): d.decompress(comp)\n\
         ts = []\n\
         for _ in range({ROUNDS}):\n\
             t = time.perf_counter(); d.decompress(comp); ts.append((time.perf_counter() - t) * 1000.0)\n\
         ts.sort(); print(ts[len(ts) // 2])\n"
    );
    let out = Command::new("python3")
        .arg("-c")
        .arg(&script)
        .arg(zst_path)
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
            .expect("zstd decompress");
        assert!(status.success(), "zstd decompress failed");
    });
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

fn median_ms(mut f: impl FnMut()) -> f64 {
    for _ in 0..WARMUP {
        f();
    }
    let mut ts = Vec::with_capacity(ROUNDS);
    for _ in 0..ROUNDS {
        let t0 = Instant::now();
        f();
        ts.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    ts[ROUNDS / 2]
}

#[cfg(test)]
mod tests {
    use super::*;
    use sub_meshpack_core::{AttrStream, PrimMesh};

    fn make_triangle_glb() -> Vec<u8> {
        let mut pos = Vec::new();
        for v in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
            pos.extend_from_slice(&v.to_le_bytes());
        }
        let mut idx = Vec::new();
        for i in [0u32, 1, 2] {
            idx.extend_from_slice(&i.to_le_bytes());
        }
        let mut bin = Vec::new();
        bin.extend_from_slice(&pos);
        bin.extend_from_slice(&idx);
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let json_str = format!(
            r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{}}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":{},"target":34962}},{{"buffer":0,"byteOffset":{},"byteLength":{},"target":34963}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}},{{"bufferView":1,"componentType":5125,"count":3,"type":"SCALAR"}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"indices":1}}]}}],"nodes":[{{"mesh":0}}],"scenes":[{{"nodes":[0]}}],"scene":0}}"#,
            bin.len(),
            pos.len(),
            pos.len(),
            idx.len()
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
    fn extract_mesh_bytes_concatenates_attrs_and_indices() {
        let mesh = GlbMesh {
            file_bytes: 100,
            json_bytes: 40,
            bin_bytes: 60,
            image_bytes: 20,
            mesh_bytes: 10,
            other_view_bytes: 30,
            prims: vec![PrimMesh {
                vertex_count: 1,
                index_count: 2,
                index_comp_type: 5123,
                mode: 4,
                attrs: vec![
                    AttrStream {
                        name: "POSITION".into(),
                        ncomp: 3,
                        count: 1,
                        bytes: vec![1, 2, 3, 4],
                    },
                    AttrStream {
                        name: "TEXCOORD_0".into(),
                        ncomp: 2,
                        count: 1,
                        bytes: vec![5, 6],
                    },
                ],
                indices: vec![7, 8, 9, 10],
            }],
        };
        assert_eq!(extract_mesh_bytes(&mesh), vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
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
    fn roundtrip_and_zstd_baseline_work_on_synthetic_glb() {
        let glb = make_triangle_glb();
        let tmp = TempFileGuard(unique_temp_path("tri", "glb"));
        fs::write(&tmp.0, &glb).unwrap();
        let report = roundtrip(tmp.0.to_str().unwrap()).unwrap();
        assert!(report.counts_ok);
        assert!(report.indices_ok);
        assert!(report.glb_ok);
        assert!(report.max_pos_m < 1e-4);

        if which_zstd().is_some() {
            let mesh = parse_glb(&glb).unwrap();
            let extracted = extract_mesh_bytes(&mesh);
            let res = zstd_baseline_bytes(&extracted, "test").unwrap();
            assert!(res.bytes > 0);
            assert!(res.decode_median_ms >= 0.0);
        }
    }
}
