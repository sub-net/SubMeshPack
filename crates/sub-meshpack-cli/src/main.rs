//! `sub-meshpack` CLI: pack, unpack, info, verify, measure.

use std::env;
use std::fs;
use std::hint::black_box;
use std::io::{self, Write};
use std::path::Path;
use std::process::{self, Command};
use std::time::Instant;

use sub_meshpack_core::{compare_quant, decode, encode, parse_glb, MAGIC, MODE_QUANT16, VERSION};

const WARMUP: usize = 5;
const ROUNDS: usize = 21;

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
sub-meshpack unpack <in.smp> <out.smd>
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
    let mesh = parse_glb(&glb).map_err(|e| e.to_string())?;
    let packed = encode(&mesh).map_err(|e| e.to_string())?;
    fs::write(&args[1], packed).map_err(|e| e.to_string())?;
    Ok(())
}

fn cmd_unpack(args: &[String]) -> Result<(), String> {
    if args.len() != 2 {
        return Err("unpack needs <in.smp> <out.smd>".into());
    }
    let packed = fs::read(&args[0]).map_err(|e| e.to_string())?;
    let decoded = decode(&packed).map_err(|e| e.to_string())?;
    fs::write(&args[1], write_decoded(&decoded)).map_err(|e| e.to_string())?;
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
    if !report.counts_ok || !report.indices_ok {
        return Err("verify failed: counts or indices mismatch".into());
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
    counts_ok: bool,
    indices_ok: bool,
    max_pos_m: f32,
    max_attr_abs: f32,
}

fn roundtrip(path: &str) -> Result<Roundtrip, String> {
    let glb = fs::read(path).map_err(|e| e.to_string())?;
    let mesh = parse_glb(&glb).map_err(|e| e.to_string())?;
    let packed = encode(&mesh).map_err(|e| e.to_string())?;
    let decoded = decode(&packed).map_err(|e| e.to_string())?;
    let err = compare_quant(&mesh, &decoded).map_err(|e| e.to_string())?;
    Ok(Roundtrip {
        raw_bytes: glb.len(),
        packed_bytes: packed.len(),
        counts_ok: err.counts_ok,
        indices_ok: err.indices_ok,
        max_pos_m: err.max_pos_m,
        max_attr_abs: err.max_attr_abs,
    })
}

fn print_roundtrip(path: &str, report: &Roundtrip) {
    println!(
        "verify path {path} raw_bytes {} packed_bytes {} counts_ok {} indices_ok {} max_pos_m {:.9} max_attr_abs {:.9}",
        report.raw_bytes,
        report.packed_bytes,
        report.counts_ok,
        report.indices_ok,
        report.max_pos_m,
        report.max_attr_abs
    );
}

fn measure_one(path: &str) -> Result<(), String> {
    let glb = fs::read(path).map_err(|e| e.to_string())?;
    let mesh = parse_glb(&glb).map_err(|e| e.to_string())?;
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
    let zstd = zstd_baseline(path);
    println!("=== measure {path} ===");
    println!("raw_bytes {}", glb.len());
    println!("packed_bytes {}", packed.len());
    println!("decode_median_ms {decode_ms:.4}");
    println!("raw_read_median_ms {raw_read_ms:.4}");
    println!("counts_ok {}", err.counts_ok);
    println!("indices_ok {}", err.indices_ok);
    println!("max_pos_m {:.9}", err.max_pos_m);
    println!("max_attr_abs {:.9}", err.max_attr_abs);
    match zstd {
        Some((zbytes, zdec_ms)) => {
            println!("zstd19_bytes {zbytes}");
            println!("zstd19_decode_median_ms {zdec_ms:.4}");
            println!("beats_raw_size {}", packed.len() < glb.len());
            println!("beats_zstd19_size {}", packed.len() < zbytes);
            println!("faster_than_zstd19_decode {}", decode_ms < zdec_ms);
            println!("faster_than_raw_read {}", decode_ms < raw_read_ms);
        }
        None => {
            println!("zstd19 unavailable");
            println!("beats_raw_size {}", packed.len() < glb.len());
        }
    }
    if !err.counts_ok || !err.indices_ok {
        return Err(format!("measure failed counts/indices for {path}"));
    }
    Ok(())
}

fn zstd_baseline(path: &str) -> Option<(usize, f64)> {
    let zstd = which_zstd()?;
    let tmp = format!(
        "/srv/rust-tmp/nfa/tmp/sub-meshpack-{}.zst",
        Path::new(path)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("sample")
    );
    let status = Command::new(&zstd)
        .args(["-19", "-q", "-f", "-o", &tmp, path])
        .status()
        .ok()?;
    if !status.success() {
        return None;
    }
    let zbytes = fs::metadata(&tmp).ok()?.len() as usize;
    let script = format!(
        "import time,zstandard\ncomp=open({tmp:?},'rb').read()\nd=zstandard.ZstdDecompressor()\n[d.decompress(comp) for _ in range(8)]\nts=[]\nfor _ in range(31):\n t=time.perf_counter(); d.decompress(comp); ts.append((time.perf_counter()-t)*1000)\nts.sort(); print(ts[len(ts)//2])\n"
    );
    let out = Command::new("python3")
        .args(["-c", &script])
        .output()
        .ok()?;
    let _ = fs::remove_file(&tmp);
    if !out.status.success() {
        return Some((zbytes, -1.0));
    }
    let zdec = String::from_utf8_lossy(&out.stdout)
        .trim()
        .parse()
        .unwrap_or(-1.0);
    Some((zbytes, zdec))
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

fn write_decoded(mesh: &sub_meshpack_core::DecodedMesh) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"SMD1");
    out.extend_from_slice(&(mesh.prims.len() as u32).to_le_bytes());
    for prim in &mesh.prims {
        out.extend_from_slice(&prim.vertex_count.to_le_bytes());
        out.extend_from_slice(&prim.index_count.to_le_bytes());
        out.extend_from_slice(&prim.index_comp_type.to_le_bytes());
        out.push(prim.attrs.len() as u8);
        for attr in &prim.attrs {
            let name = attr.name.as_bytes();
            out.push(name.len() as u8);
            out.extend_from_slice(name);
            out.push(attr.ncomp);
            out.extend_from_slice(&attr.count.to_le_bytes());
            out.extend_from_slice(&(attr.bytes.len() as u32).to_le_bytes());
            out.extend_from_slice(&attr.bytes);
        }
        out.extend_from_slice(&(prim.indices.len() as u32).to_le_bytes());
        out.extend_from_slice(&prim.indices);
    }
    out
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
