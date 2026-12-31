use std::collections::HashMap;
use std::sync::mpsc;

use sub_meshpack_core::{
    build_gpu_meshlets, cull_meshlet, decode_gpu_meshlets_cpu, AttrStream, PrimMesh,
};
use sub_meshpack_wgpu::{
    cull_meshlet_with_config, DrawIndexedIndirectArgs, FrustumCullConfig, GpuMeshletPipeline,
};

fn request_headless_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12,
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
    }))?;
    let info = adapter.get_info();
    eprintln!(
        "Using headless wgpu adapter: {} ({:?}, {:?})",
        info.name, info.device_type, info.backend
    );
    pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("subsmp-meshlet-test"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
        },
        None,
    ))
    .ok()
}

fn readback_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buf: &wgpu::Buffer,
    size: u64,
) -> Vec<u8> {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("subsmp-meshlet-readback"),
        size: size.max(4),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("subsmp-meshlet-readback-enc"),
    });
    enc.copy_buffer_to_buffer(buf, 0, &staging, 0, size);
    queue.submit(std::iter::once(enc.finish()));

    let slice = staging.slice(0..size);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv().unwrap().unwrap();
    let data = slice.get_mapped_range().to_vec();
    staging.unmap();
    data
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Build a closed UV sphere with outward normals (large enough to split into many meshlets).
fn make_uv_sphere(rings: usize, segs: usize, radius: f32, with_normals: bool) -> PrimMesh {
    let mut pos = Vec::new();
    let mut norm = Vec::new();
    let mut idx = Vec::new();

    for r in 0..=rings {
        let v = r as f32 / rings as f32;
        let phi = v * std::f32::consts::PI;
        let sin_p = phi.sin();
        let cos_p = phi.cos();
        for s in 0..segs {
            let u = s as f32 / segs as f32;
            let theta = u * 2.0 * std::f32::consts::PI;
            let nx = sin_p * theta.cos();
            let ny = cos_p;
            let nz = sin_p * theta.sin();
            pos.extend_from_slice(&[nx * radius, ny * radius, nz * radius]);
            norm.extend_from_slice(&[nx, ny, nz]);
        }
    }

    let vcount = ((rings + 1) * segs) as u32;
    for r in 0..rings {
        for s in 0..segs {
            let a = (r * segs + s) as u32;
            let b = (r * segs + (s + 1) % segs) as u32;
            let c = ((r + 1) * segs + s) as u32;
            let d = ((r + 1) * segs + (s + 1) % segs) as u32;
            // Outward-facing CCW winding.
            for vi in [a, b, c, b, d, c] {
                idx.extend_from_slice(&vi.to_le_bytes());
            }
        }
    }

    let mut attrs = vec![AttrStream {
        name: "POSITION".into(),
        comp_type: 5126,
        ncomp: 3,
        normalized: false,
        count: vcount,
        bytes: f32_bytes(&pos),
    }];
    if with_normals {
        attrs.push(AttrStream {
            name: "NORMAL".into(),
            comp_type: 5126,
            ncomp: 3,
            normalized: false,
            count: vcount,
            bytes: f32_bytes(&norm),
        });
    }

    PrimMesh {
        vertex_count: vcount,
        index_count: (rings * segs * 6) as u32,
        index_comp_type: 5125,
        mode: 4,
        attrs,
        indices: idx,
    }
}

/// Build a large planar grid in XZ with uniform +Y normals, spanning X in [0, nx], Z in [0, nz].
/// Guaranteed to split into multiple adjacent meshlets with shared boundary vertices and tight +Y cones.
fn make_planar_grid(nx: usize, nz: usize, with_normals: bool) -> PrimMesh {
    let mut pos = Vec::new();
    let mut norm = Vec::new();
    let mut idx = Vec::new();

    for z in 0..=nz {
        for x in 0..=nx {
            let fx = x as f32;
            let fz = z as f32;
            let fy = 0.05 * ((fx * 0.2).sin() + (fz * 0.2).cos());
            pos.extend_from_slice(&[fx, fy, fz]);
            norm.extend_from_slice(&[0.0, 1.0, 0.0]);
        }
    }

    let cols = nx + 1;
    let vcount = ((nx + 1) * (nz + 1)) as u32;
    for z in 0..nz {
        for x in 0..nx {
            let a = (z * cols + x) as u32;
            let b = a + 1;
            let c = a + cols as u32;
            let d = c + 1;
            for vi in [a, c, b, b, c, d] {
                idx.extend_from_slice(&vi.to_le_bytes());
            }
        }
    }

    let mut attrs = vec![AttrStream {
        name: "POSITION".into(),
        comp_type: 5126,
        ncomp: 3,
        normalized: false,
        count: vcount,
        bytes: f32_bytes(&pos),
    }];
    if with_normals {
        attrs.push(AttrStream {
            name: "NORMAL".into(),
            comp_type: 5126,
            ncomp: 3,
            normalized: false,
            count: vcount,
            bytes: f32_bytes(&norm),
        });
    }

    PrimMesh {
        vertex_count: vcount,
        index_count: (nx * nz * 6) as u32,
        index_comp_type: 5125,
        mode: 4,
        attrs,
        indices: idx,
    }
}

#[test]
fn gpu_meshlet_unculled_parity_and_crack_free_seams() {
    let Some((device, queue)) = request_headless_device() else {
        eprintln!("No headless GPU adapter available; skipping live GPU meshlet parity test.");
        return;
    };

    let pipeline = GpuMeshletPipeline::new(&device);

    for (label, prim, pos_bits) in [
        (
            "sphere_16b_normals",
            make_uv_sphere(32, 48, 5.0, true),
            16u8,
        ),
        (
            "sphere_14b_pos_only",
            make_uv_sphere(24, 36, 3.0, false),
            14u8,
        ),
        ("grid_16b_normals", make_planar_grid(32, 32, true), 16u8),
    ] {
        let pack = build_gpu_meshlets(&prim, pos_bits).expect("build_gpu_meshlets");
        assert!(
            pack.meshlets.len() >= 8,
            "{label}: expected >= 8 meshlets to exercise multi-meshlet boundaries, got {}",
            pack.meshlets.len()
        );

        let (cpu_pos, cpu_norm, cpu_idx) =
            decode_gpu_meshlets_cpu(&pack).expect("decode_gpu_meshlets_cpu");
        assert_eq!(cpu_pos.len(), pack.total_vertices as usize);
        assert_eq!(cpu_idx.len(), pack.total_indices as usize);

        let bufs = pipeline
            .upload_meshlet_pack(&device, &queue, &pack)
            .expect("upload_meshlet_pack");
        assert!(
            bufs.compressed_vram_bytes < bufs.uncompressed_vram_bytes,
            "{label}: compressed VRAM ({}) should be smaller than uncompressed ({})",
            bufs.compressed_vram_bytes,
            bufs.uncompressed_vram_bytes
        );

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("subsmp-meshlet-unculled"),
        });
        pipeline
            .dispatch_cull_and_decode(
                &device,
                &queue,
                &mut enc,
                &bufs,
                &FrustumCullConfig::no_cull(),
            )
            .expect("dispatch unculled");
        queue.submit(std::iter::once(enc.finish()));

        // Verify indirect draw arguments.
        let indirect_bytes = readback_buffer(&device, &queue, &bufs.indirect_buf, 20);
        let indirect: &DrawIndexedIndirectArgs = bytemuck::from_bytes(&indirect_bytes);
        assert_eq!(
            indirect.index_count, pack.total_indices,
            "{label}: draw_indirect.index_count mismatch"
        );
        assert_eq!(indirect.instance_count, 1);
        assert_eq!(indirect.first_index, 0);
        assert_eq!(indirect.base_vertex, 0);
        assert_eq!(indirect.first_instance, 0);

        // Verify GPU-decoded indices are bit-exact against CPU reference.
        let idx_bytes = readback_buffer(
            &device,
            &queue,
            &bufs.index_buf,
            u64::from(pack.total_indices) * 4,
        );
        let gpu_idx: &[u32] = bytemuck::cast_slice(&idx_bytes);
        assert_eq!(
            gpu_idx,
            cpu_idx.as_slice(),
            "{label}: index buffer mismatch"
        );

        // Verify GPU-decoded positions (bit-exact) and normals (< 1e-5).
        let stride_u32 = bufs.vertex_stride_u32 as usize;
        let vbo_bytes = readback_buffer(
            &device,
            &queue,
            &bufs.vertex_buf,
            u64::from(pack.total_vertices) * u64::from(bufs.vertex_stride_bytes()),
        );
        let gpu_f32: &[f32] = bytemuck::cast_slice(&vbo_bytes);

        let mut max_pos_diff = 0.0f32;
        let mut max_norm_diff = 0.0f32;
        let mut gpu_positions: Vec<[f32; 3]> = Vec::with_capacity(pack.total_vertices as usize);
        for v in 0..pack.total_vertices as usize {
            let base = v * stride_u32;
            let gp = [gpu_f32[base], gpu_f32[base + 1], gpu_f32[base + 2]];
            let cp = cpu_pos[v];
            for c in 0..3 {
                let d = (gp[c] - cp[c]).abs();
                if d > max_pos_diff {
                    max_pos_diff = d;
                }
                // GPU drivers may contract `grid_min + f32(q) * grid_step` to hardware FMA,
                // differing from CPU separate mul+add by <= 0.5 ULP of the grid extent (~1e-7),
                // >1000x smaller than 1 quantization step.
                assert!(
                    d < 1e-6,
                    "{label}: position mismatch at vertex {v} comp {c}: gpu={} vs cpu={} (diff={d})",
                    gp[c],
                    cp[c]
                );
            }
            gpu_positions.push(gp);

            if let Some(ref norms) = cpu_norm {
                let gn = [gpu_f32[base + 3], gpu_f32[base + 4], gpu_f32[base + 5]];
                let cn = norms[v];
                for c in 0..3 {
                    let d = (gn[c] - cn[c]).abs();
                    if d > max_norm_diff {
                        max_norm_diff = d;
                    }
                }
            }
        }
        assert!(
            max_norm_diff < 1e-5,
            "{label}: normal max_diff={max_norm_diff} >= 1e-5"
        );

        // Crack-free seam proof across adjacent meshlets:
        // Group GPU-decoded vertices by their quantized grid coordinates across DIFFERENT meshlets
        // and verify every shared boundary vertex decodes to the EXACT bit-identical [f32; 3]
        // (0.000000 m seam error).
        let mut seen_by_pos_bits: HashMap<[u32; 3], usize> = HashMap::new();
        let mut cross_meshlet_shared = 0usize;
        let mut max_seam_err = 0.0f32;
        for (mi, desc) in pack.meshlets.iter().enumerate() {
            let vcount = ((desc.packed_meta >> 16) & 127) as usize;
            let v0 = desc.vertex_out_off as usize;
            for lv in 0..vcount {
                let p = gpu_positions[v0 + lv];
                let key = [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()];
                if let Some(&prev_mi) = seen_by_pos_bits.get(&key) {
                    if prev_mi != mi {
                        cross_meshlet_shared += 1;
                    }
                } else {
                    seen_by_pos_bits.insert(key, mi);
                }
            }
        }
        // Also verify every duplicate position within quantization tolerance across meshlets has 0.0 error.
        let mut grid_buckets: HashMap<[i32; 3], ([f32; 3], usize)> = HashMap::new();
        for (mi, desc) in pack.meshlets.iter().enumerate() {
            let vcount = ((desc.packed_meta >> 16) & 127) as usize;
            let v0 = desc.vertex_out_off as usize;
            for lv in 0..vcount {
                let p = gpu_positions[v0 + lv];
                let bucket = [
                    if pack.grid_step[0] > 0.0 {
                        ((p[0] - pack.grid_min[0]) / pack.grid_step[0]).round() as i32
                    } else {
                        0
                    },
                    if pack.grid_step[1] > 0.0 {
                        ((p[1] - pack.grid_min[1]) / pack.grid_step[1]).round() as i32
                    } else {
                        0
                    },
                    if pack.grid_step[2] > 0.0 {
                        ((p[2] - pack.grid_min[2]) / pack.grid_step[2]).round() as i32
                    } else {
                        0
                    },
                ];
                if let Some(&(prev_p, prev_mi)) = grid_buckets.get(&bucket) {
                    if prev_mi != mi {
                        let dx = p[0] - prev_p[0];
                        let dy = p[1] - prev_p[1];
                        let dz = p[2] - prev_p[2];
                        let err = (dx * dx + dy * dy + dz * dz).sqrt();
                        if err > max_seam_err {
                            max_seam_err = err;
                        }
                        assert_eq!(
                            [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()],
                            [prev_p[0].to_bits(), prev_p[1].to_bits(), prev_p[2].to_bits()],
                            "{label}: non-bit-identical seam vertex between meshlets {prev_mi} and {mi}"
                        );
                    }
                } else {
                    grid_buckets.insert(bucket, (p, mi));
                }
            }
        }
        assert!(
            cross_meshlet_shared > 0,
            "{label}: expected shared boundary vertices across adjacent meshlets"
        );
        assert_eq!(
            max_seam_err, 0.0,
            "{label}: expected 0.000000 m seam error across meshlets"
        );

        let ratio = bufs.uncompressed_vram_bytes as f64 / bufs.compressed_vram_bytes as f64;
        eprintln!(
            "[{label}] meshlets={} verts={} tris={} compressed={}B uncompressed={}B ({ratio:.2}x) max_pos_diff={max_pos_diff:.2e} max_norm_diff={max_norm_diff:.2e} shared_seam_verts={cross_meshlet_shared} seam_err={max_seam_err:.6}m",
            pack.meshlets.len(),
            pack.total_vertices,
            pack.total_indices / 3,
            bufs.compressed_vram_bytes,
            bufs.uncompressed_vram_bytes,
        );
    }
}

#[test]
fn gpu_meshlet_frustum_and_cone_culling() {
    let Some((device, queue)) = request_headless_device() else {
        eprintln!("No headless GPU adapter available; skipping live GPU meshlet cull test.");
        return;
    };

    let pipeline = GpuMeshletPipeline::new(&device);

    // 1. Frustum plane culling test on a 32x32 grid spanning X in [0, 32], Z in [0, 32].
    //    Place a single clipping plane at X >= 16.0 (`1*x + 0*y + 0*z - 16 >= -radius`),
    //    leaving all other 5 planes always-pass (`[0, 0, 0, 1]`).
    let grid = make_planar_grid(32, 32, true);
    let grid_pack = build_gpu_meshlets(&grid, 16).expect("build grid meshlets");
    let grid_bufs = pipeline
        .upload_meshlet_pack(&device, &queue, &grid_pack)
        .expect("upload grid meshlets");

    let mut frustum_planes = [[0.0, 0.0, 0.0, 1.0]; 6];
    frustum_planes[0] = [1.0, 0.0, 0.0, -16.0]; // keep x >= 16 - radius
    let frustum_cfg = FrustumCullConfig::new(frustum_planes, [16.0, 20.0, 16.0]);

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("subsmp-meshlet-frustum-cull"),
    });
    pipeline
        .dispatch_cull_and_decode(&device, &queue, &mut enc, &grid_bufs, &frustum_cfg)
        .expect("dispatch frustum cull");
    queue.submit(std::iter::once(enc.finish()));

    let frustum_indirect_bytes = readback_buffer(&device, &queue, &grid_bufs.indirect_buf, 20);
    let frustum_indirect: &DrawIndexedIndirectArgs = bytemuck::from_bytes(&frustum_indirect_bytes);
    let expected_frustum_indices: u32 = grid_pack
        .meshlets
        .iter()
        .filter(|d| cull_meshlet(d, &frustum_cfg.frustum_planes, frustum_cfg.camera_pos))
        .map(|d| d.triangle_count() * 3)
        .sum();
    assert_eq!(
        frustum_indirect.index_count, expected_frustum_indices,
        "GPU frustum cull index count should match CPU cull_meshlet"
    );
    assert!(
        frustum_indirect.index_count > 0 && frustum_indirect.index_count < grid_pack.total_indices,
        "expected frustum culling to keep a strict subset: got {} of {}",
        frustum_indirect.index_count,
        grid_pack.total_indices
    );
    assert_eq!(frustum_indirect.index_count % 3, 0);

    // Verify all emitted indices are in-bounds and point to valid vertices.
    let emitted_bytes = readback_buffer(
        &device,
        &queue,
        &grid_bufs.index_buf,
        u64::from(frustum_indirect.index_count) * 4,
    );
    let emitted_idx: &[u32] = bytemuck::cast_slice(&emitted_bytes);
    assert!(
        emitted_idx.iter().all(|&i| i < grid_pack.total_vertices),
        "frustum-culled compacted index out of bounds"
    );

    // 2. Backface normal-cone culling test on a closed UV sphere (radius 5.0 centered at origin).
    //    Camera at (0, 0, 25): front hemisphere faces camera (visible), far hemisphere faces away
    //    (cone-culled on GPU before decompression!).
    let sphere = make_uv_sphere(32, 48, 5.0, true);
    let sphere_pack = build_gpu_meshlets(&sphere, 16).expect("build sphere meshlets");
    let sphere_bufs = pipeline
        .upload_meshlet_pack(&device, &queue, &sphere_pack)
        .expect("upload sphere meshlets");

    let cone_cfg = FrustumCullConfig::cone_only([0.0, 0.0, 25.0]);
    let mut enc2 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("subsmp-meshlet-cone-cull"),
    });
    pipeline
        .dispatch_cull_and_decode(&device, &queue, &mut enc2, &sphere_bufs, &cone_cfg)
        .expect("dispatch cone cull");
    queue.submit(std::iter::once(enc2.finish()));

    let cone_indirect_bytes = readback_buffer(&device, &queue, &sphere_bufs.indirect_buf, 20);
    let cone_indirect: &DrawIndexedIndirectArgs = bytemuck::from_bytes(&cone_indirect_bytes);
    let expected_cone_indices: u32 = sphere_pack
        .meshlets
        .iter()
        .filter(|d| cull_meshlet_with_config(d, &cone_cfg))
        .map(|d| d.triangle_count() * 3)
        .sum();
    assert_eq!(
        cone_indirect.index_count, expected_cone_indices,
        "GPU backface cone cull index count should match CPU cull_meshlet_with_config"
    );

    // 2b. Mid-range tight-cone check: camera at (0, 0, 2.0) inside the radius-5 outward sphere
    //     where every triangle is genuinely backfacing and `R / dist` sits in the band where the
    //     exact `cos(alpha + theta) * dist >= R` predicate culls strictly more meshlets than the
    //     old linear slack `dot >= sin(theta) * dist + R`, matching CPU 1:1 on live GPU.
    let tight_cone_cfg = FrustumCullConfig::cone_only([0.0, 0.0, 2.0]);
    let mut enc2b = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("subsmp-meshlet-tight-cone-cull"),
    });
    pipeline
        .dispatch_cull_and_decode(&device, &queue, &mut enc2b, &sphere_bufs, &tight_cone_cfg)
        .expect("dispatch tight cone cull");
    queue.submit(std::iter::once(enc2b.finish()));

    let tight_indirect_bytes = readback_buffer(&device, &queue, &sphere_bufs.indirect_buf, 20);
    let tight_indirect: &DrawIndexedIndirectArgs = bytemuck::from_bytes(&tight_indirect_bytes);
    let expected_tight_indices: u32 = sphere_pack
        .meshlets
        .iter()
        .filter(|d| cull_meshlet_with_config(d, &tight_cone_cfg))
        .map(|d| d.triangle_count() * 3)
        .sum();
    let old_linear_tight_indices: u32 = sphere_pack
        .meshlets
        .iter()
        .filter(|d| {
            let cutoff = d.normal_cone[3];
            if cutoff >= 1.0 {
                return true;
            }
            let vx = d.bound_sphere[0] - tight_cone_cfg.camera_pos[0];
            let vy = d.bound_sphere[1] - tight_cone_cfg.camera_pos[1];
            let vz = d.bound_sphere[2] - tight_cone_cfg.camera_pos[2];
            let dist = (vx * vx + vy * vy + vz * vz).sqrt();
            !(dist > d.bound_sphere[3]
                && (vx * d.normal_cone[0] + vy * d.normal_cone[1] + vz * d.normal_cone[2])
                    >= cutoff * dist + d.bound_sphere[3])
        })
        .map(|d| d.triangle_count() * 3)
        .sum();
    assert_eq!(
        tight_indirect.index_count, expected_tight_indices,
        "GPU tight cone cull index count should match CPU cull_meshlet_with_config"
    );
    assert!(
        expected_tight_indices < old_linear_tight_indices,
        "exact cone cull ({expected_tight_indices} indices visible) should cull strictly more than old linear slack ({old_linear_tight_indices} indices visible)"
    );
    assert!(
        cone_indirect.index_count > 0 && cone_indirect.index_count < sphere_pack.total_indices,
        "expected backface normal-cone culling to keep a strict subset of sphere meshlets: got {} of {}",
        cone_indirect.index_count,
        sphere_pack.total_indices
    );
    assert_eq!(cone_indirect.index_count % 3, 0);

    // 3. Frustum-only mode (double-sided material): camera BELOW the +Y planar grid where
    //    perspective cone culling would cull the entire grid, while frustum-only keeps all
    //    meshlets inside the frustum plane!
    let frustum_only_cfg = FrustumCullConfig::frustum_only(frustum_planes);
    let mut enc_fo = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("subsmp-meshlet-frustum-only"),
    });
    pipeline
        .dispatch_cull_and_decode(&device, &queue, &mut enc_fo, &grid_bufs, &frustum_only_cfg)
        .expect("dispatch frustum-only");
    queue.submit(std::iter::once(enc_fo.finish()));
    let fo_bytes = readback_buffer(&device, &queue, &grid_bufs.indirect_buf, 20);
    let fo_indirect: &DrawIndexedIndirectArgs = bytemuck::from_bytes(&fo_bytes);
    let expected_fo: u32 = grid_pack
        .meshlets
        .iter()
        .filter(|d| cull_meshlet_with_config(d, &frustum_only_cfg))
        .map(|d| d.triangle_count() * 3)
        .sum();
    assert_eq!(
        fo_indirect.index_count, expected_fo,
        "GPU frustum-only cull index count mismatch"
    );
    assert!(
        fo_indirect.index_count > 0 && fo_indirect.index_count < grid_pack.total_indices,
        "expected frustum-only to keep a strict subset"
    );

    // 4. Flipped-winding mode (mirrored transform / CW front faces) on the +Y planar grid:
    //    Camera at (16, -25, 16) below the grid sees 0 meshlets normally, and all meshlets when flipped!
    let below_normal = FrustumCullConfig::cone_only([16.0, -25.0, 16.0]);
    let below_flipped = below_normal.with_flip_winding(true);
    let expected_below_normal: u32 = grid_pack
        .meshlets
        .iter()
        .filter(|d| cull_meshlet_with_config(d, &below_normal))
        .map(|d| d.triangle_count() * 3)
        .sum();
    let expected_below_flipped: u32 = grid_pack
        .meshlets
        .iter()
        .filter(|d| cull_meshlet_with_config(d, &below_flipped))
        .map(|d| d.triangle_count() * 3)
        .sum();
    assert_eq!(
        expected_below_normal, 0,
        "planar +Y grid viewed from below should be fully backface-culled"
    );
    assert_eq!(
        expected_below_flipped, grid_pack.total_indices,
        "planar +Y grid viewed from below with flip_winding should be fully visible"
    );

    // 5. Orthographic mode on sphere (view_dir = [0, 0, -1]) and flipped orthographic.
    let ortho_cfg = FrustumCullConfig::orthographic_cone_only([0.0, 0.0, -1.0]);
    let ortho_flipped_cfg = ortho_cfg.with_flip_winding(true);
    let expected_ortho: u32 = sphere_pack
        .meshlets
        .iter()
        .filter(|d| cull_meshlet_with_config(d, &ortho_cfg))
        .map(|d| d.triangle_count() * 3)
        .sum();
    let expected_ortho_flipped: u32 = sphere_pack
        .meshlets
        .iter()
        .filter(|d| cull_meshlet_with_config(d, &ortho_flipped_cfg))
        .map(|d| d.triangle_count() * 3)
        .sum();
    assert!(
        expected_ortho > 0 && expected_ortho < sphere_pack.total_indices,
        "expected orthographic cone cull to keep a strict subset"
    );

    let mut enc_ortho = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("subsmp-meshlet-ortho-cull"),
    });
    pipeline
        .dispatch_cull_and_decode(&device, &queue, &mut enc_ortho, &sphere_bufs, &ortho_cfg)
        .expect("dispatch ortho cull");
    queue.submit(std::iter::once(enc_ortho.finish()));
    let ortho_bytes = readback_buffer(&device, &queue, &sphere_bufs.indirect_buf, 20);
    let ortho_indirect: &DrawIndexedIndirectArgs = bytemuck::from_bytes(&ortho_bytes);
    assert_eq!(
        ortho_indirect.index_count, expected_ortho,
        "GPU orthographic cone cull index count mismatch"
    );

    // 6. Ordered single-CommandEncoder back-to-back dispatches (Astra #5 regression test):
    //    Record MULTIPLE dispatches with different cull configs into ONE CommandEncoder before
    //    a single queue.submit(), capturing `indirect_buf` after each dispatch. Every dispatch
    //    must observe its OWN cull parameters and its OWN freshly reset indirect counter!
    let capture_a = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("subsmp-ordered-capture-a"),
        size: 20,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let capture_b = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("subsmp-ordered-capture-b"),
        size: 20,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let capture_c = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("subsmp-ordered-capture-c"),
        size: 20,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let mut enc_multi = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("subsmp-meshlet-single-encoder-multi-dispatch"),
    });
    // Dispatch A: planar grid viewed from below (0 visible).
    pipeline
        .dispatch_cull_and_decode(&device, &queue, &mut enc_multi, &grid_bufs, &below_normal)
        .expect("dispatch A");
    enc_multi.copy_buffer_to_buffer(&grid_bufs.indirect_buf, 0, &capture_a, 0, 20);
    // Dispatch B: planar grid frustum-only subset.
    pipeline
        .dispatch_cull_and_decode(
            &device,
            &queue,
            &mut enc_multi,
            &grid_bufs,
            &frustum_only_cfg,
        )
        .expect("dispatch B");
    enc_multi.copy_buffer_to_buffer(&grid_bufs.indirect_buf, 0, &capture_b, 0, 20);
    // Dispatch C: planar grid viewed from below with flip_winding (all visible, counter reset!).
    pipeline
        .dispatch_cull_and_decode(&device, &queue, &mut enc_multi, &grid_bufs, &below_flipped)
        .expect("dispatch C");
    enc_multi.copy_buffer_to_buffer(&grid_bufs.indirect_buf, 0, &capture_c, 0, 20);
    // Submit all 3 dispatches in ONE command buffer!
    queue.submit(std::iter::once(enc_multi.finish()));

    let res_a_bytes = readback_buffer(&device, &queue, &capture_a, 20);
    let res_b_bytes = readback_buffer(&device, &queue, &capture_b, 20);
    let res_c_bytes = readback_buffer(&device, &queue, &capture_c, 20);
    let res_a: &DrawIndexedIndirectArgs = bytemuck::from_bytes(&res_a_bytes);
    let res_b: &DrawIndexedIndirectArgs = bytemuck::from_bytes(&res_b_bytes);
    let res_c: &DrawIndexedIndirectArgs = bytemuck::from_bytes(&res_c_bytes);
    assert_eq!(
        res_a.index_count, expected_below_normal,
        "single-encoder dispatch A observed wrong params or stale counter"
    );
    assert_eq!(res_a.instance_count, 1);
    assert_eq!(
        res_b.index_count, expected_fo,
        "single-encoder dispatch B observed wrong params or un-reset counter"
    );
    assert_eq!(res_b.instance_count, 1);
    assert_eq!(
        res_c.index_count, expected_below_flipped,
        "single-encoder dispatch C observed wrong params or accumulated counter"
    );
    assert_eq!(res_c.instance_count, 1);

    // Also test flipped orthographic vs unculled back-to-back on sphere in ONE CommandEncoder.
    let mut enc_sphere_multi = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("subsmp-meshlet-sphere-multi-dispatch"),
    });
    pipeline
        .dispatch_cull_and_decode(
            &device,
            &queue,
            &mut enc_sphere_multi,
            &sphere_bufs,
            &ortho_flipped_cfg,
        )
        .expect("dispatch sphere ortho flipped");
    enc_sphere_multi.copy_buffer_to_buffer(&sphere_bufs.indirect_buf, 0, &capture_a, 0, 20);
    pipeline
        .dispatch_cull_and_decode(
            &device,
            &queue,
            &mut enc_sphere_multi,
            &sphere_bufs,
            &FrustumCullConfig::no_cull(),
        )
        .expect("dispatch sphere unculled");
    enc_sphere_multi.copy_buffer_to_buffer(&sphere_bufs.indirect_buf, 0, &capture_b, 0, 20);
    queue.submit(std::iter::once(enc_sphere_multi.finish()));

    let sp_a_bytes = readback_buffer(&device, &queue, &capture_a, 20);
    let sp_b_bytes = readback_buffer(&device, &queue, &capture_b, 20);
    let sp_a: &DrawIndexedIndirectArgs = bytemuck::from_bytes(&sp_a_bytes);
    let sp_b: &DrawIndexedIndirectArgs = bytemuck::from_bytes(&sp_b_bytes);
    assert_eq!(sp_a.index_count, expected_ortho_flipped);
    assert_eq!(sp_b.index_count, sphere_pack.total_indices);

    eprintln!(
        "[cull] frustum_grid: {}/{} | cone_sphere: {}/{} | tight_cone_sphere: {} vs old_linear={} (/{}) | ortho_sphere: {}/{} | single-encoder A/B/C: {}/{}/{}",
        frustum_indirect.index_count,
        grid_pack.total_indices,
        cone_indirect.index_count,
        sphere_pack.total_indices,
        tight_indirect.index_count,
        old_linear_tight_indices,
        sphere_pack.total_indices,
        ortho_indirect.index_count,
        sphere_pack.total_indices,
        res_a.index_count,
        res_b.index_count,
        res_c.index_count,
    );
}
