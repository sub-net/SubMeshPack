use std::sync::mpsc;

use sub_meshpack_core::{
    decode, decode_quantized, encode_with_options, AttrStream, EncodeOptions, GlbMesh,
    NormalPrecision, PrimMesh, QuantizedAttr, QuantizedAttrData, QuantizedPrim, SceneStats,
};
use sub_meshpack_wgpu::{AttrSlot, MeshUnpackPipeline, MeshUnpackRing, VertexLayout};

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
            label: Some("subsmp-headless-test"),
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
        label: Some("subsmp-test-readback"),
        size: size.max(4),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("subsmp-test-readback-enc"),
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

fn make_sphere_with_decorr_and_skinning(rings: usize, segs: usize) -> PrimMesh {
    let mut pos = Vec::new();
    let mut norm = Vec::new();
    let mut uv = Vec::new();
    let mut color = Vec::new();
    let mut joints = Vec::new();
    let mut weights = Vec::new();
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
            pos.extend_from_slice(&[nx * 2.5 - 0.5, ny * 1.7 + 0.3, nz * 2.1 + 1.0]);
            norm.extend_from_slice(&[nx, ny, nz]);
            uv.extend_from_slice(&[u, v]);
            // Strongly correlated grayscale RGB so SMP4 selects RGB channel decorrelation.
            let g = 0.1 + 0.8 * (r * segs + s) as f32 / ((rings + 1) * segs) as f32;
            color.extend_from_slice(&[g, g, g, 1.0]);
            joints.extend_from_slice(&[(r & 3) as u8, (s & 7) as u8, ((r + s) & 15) as u8, 0]);
            let w0 = 40000u16;
            let w1 = 25535u16;
            for w in [w0, w1, 0u16, 0u16] {
                weights.extend_from_slice(&w.to_le_bytes());
            }
        }
    }
    let vcount = ((rings + 1) * segs) as u32;
    for r in 0..rings {
        for s in 0..segs {
            let a = (r * segs + s) as u16;
            let b = (r * segs + (s + 1) % segs) as u16;
            let c = ((r + 1) * segs + s) as u16;
            let d = ((r + 1) * segs + (s + 1) % segs) as u16;
            for vi in [a, c, b, b, c, d] {
                idx.extend_from_slice(&vi.to_le_bytes());
            }
        }
    }
    PrimMesh {
        vertex_count: vcount,
        index_count: (rings * segs * 6) as u32,
        index_comp_type: 5123,
        mode: 4,
        attrs: vec![
            AttrStream {
                name: "POSITION".into(),
                comp_type: 5126,
                ncomp: 3,
                normalized: false,
                count: vcount,
                bytes: f32_bytes(&pos),
            },
            AttrStream {
                name: "NORMAL".into(),
                comp_type: 5126,
                ncomp: 3,
                normalized: false,
                count: vcount,
                bytes: f32_bytes(&norm),
            },
            AttrStream {
                name: "TEXCOORD_0".into(),
                comp_type: 5126,
                ncomp: 2,
                normalized: false,
                count: vcount,
                bytes: f32_bytes(&uv),
            },
            AttrStream {
                name: "COLOR_0".into(),
                comp_type: 5126,
                ncomp: 4,
                normalized: false,
                count: vcount,
                bytes: f32_bytes(&color),
            },
            AttrStream {
                name: "JOINTS_0".into(),
                comp_type: 5121,
                ncomp: 4,
                normalized: false,
                count: vcount,
                bytes: joints,
            },
            AttrStream {
                name: "WEIGHTS_0".into(),
                comp_type: 5123,
                ncomp: 4,
                normalized: true,
                count: vcount,
                bytes: weights,
            },
        ],
        indices: idx,
    }
}

fn make_palette_quad_prim(nquads: usize) -> PrimMesh {
    let palette: Vec<[f32; 4]> = (0..32)
        .map(|k| {
            let r = (k % 8) as f32 / 7.0;
            let g = ((k / 8) % 4) as f32 / 3.0;
            let b = k as f32 / 31.0;
            [r, g, b, 1.0]
        })
        .collect();
    let vcount = (nquads * 4) as u32;
    let mut pos = Vec::with_capacity(nquads * 12);
    let mut norm = Vec::with_capacity(nquads * 12);
    let mut color = Vec::with_capacity(nquads * 16);
    let mut idx = Vec::with_capacity(nquads * 6 * 4);
    for q in 0..nquads {
        let x0 = (q % 32) as f32;
        let z0 = (q / 32) as f32;
        pos.extend_from_slice(&[
            x0,
            0.0,
            z0,
            x0 + 1.0,
            0.0,
            z0,
            x0 + 1.0,
            0.0,
            z0 + 1.0,
            x0,
            0.0,
            z0 + 1.0,
        ]);
        for _ in 0..4 {
            norm.extend_from_slice(&[0.0, 1.0, 0.0]);
        }
        let c0 = palette[(q * 7 + (q / 4)) % palette.len()];
        let c1 = palette[(q * 7 + 1) % palette.len()];
        for c in [c0, c0, c1, c0] {
            color.extend_from_slice(&c);
        }
        let b = (q * 4) as u32;
        for vi in [b, b + 1, b + 2, b, b + 2, b + 3] {
            idx.extend_from_slice(&vi.to_le_bytes());
        }
    }
    PrimMesh {
        vertex_count: vcount,
        index_count: (nquads * 6) as u32,
        index_comp_type: 5125,
        mode: 4,
        attrs: vec![
            AttrStream {
                name: "POSITION".into(),
                comp_type: 5126,
                ncomp: 3,
                normalized: false,
                count: vcount,
                bytes: f32_bytes(&pos),
            },
            AttrStream {
                name: "NORMAL".into(),
                comp_type: 5126,
                ncomp: 3,
                normalized: false,
                count: vcount,
                bytes: f32_bytes(&norm),
            },
            AttrStream {
                name: "COLOR_0".into(),
                comp_type: 5126,
                ncomp: 4,
                normalized: false,
                count: vcount,
                bytes: f32_bytes(&color),
            },
        ],
        indices: idx,
    }
}

fn make_mesh(prims: Vec<PrimMesh>) -> GlbMesh {
    GlbMesh {
        file_bytes: 0,
        json_bytes: 0,
        bin_bytes: 0,
        image_bytes: 0,
        mesh_bytes: 0,
        other_view_bytes: 0,
        scene_stats: SceneStats::default(),
        prims,
        scene: None,
    }
}

#[test]
fn gpu_unpack_matches_cpu_decode_across_all_codecs() {
    let Some((device, queue)) = request_headless_device() else {
        eprintln!("No headless GPU adapter available; skipping live GPU parity test.");
        return;
    };

    let prim0 = make_sphere_with_decorr_and_skinning(16, 25); // 425 verts (odd count!)
    let prim1 = make_palette_quad_prim(256); // 1024 verts with PaletteF32 COLOR_0
    let mesh = make_mesh(vec![prim0, prim1]);

    for (pos_bits, normal_precision) in
        [(16, NormalPrecision::Bits10), (14, NormalPrecision::Bits8)]
    {
        let opts = EncodeOptions {
            pos_bits,
            normal_precision,
            ..EncodeOptions::default()
        };
        let smp = encode_with_options(&mesh, &opts).expect("encode smp4");
        let cpu = decode(&smp).expect("cpu decode");
        let qmesh = decode_quantized(&smp).expect("decode_quantized");

        // Confirm all 4 quantized attribute codecs are actually exercised!
        let mut saw_quant16_plain = false;
        let mut saw_quant16_decorr = false;
        let mut saw_oct = false;
        let mut saw_palette = false;
        let mut saw_raw = false;
        for p in &qmesh.prims {
            for a in &p.attrs {
                match &a.data {
                    QuantizedAttrData::Quant16Soa { decorr: false, .. } => saw_quant16_plain = true,
                    QuantizedAttrData::Quant16Soa { decorr: true, .. } => saw_quant16_decorr = true,
                    QuantizedAttrData::OctNormal { .. } => saw_oct = true,
                    QuantizedAttrData::PaletteF32 { .. } => saw_palette = true,
                    QuantizedAttrData::RawBytes(_) => saw_raw = true,
                }
            }
        }
        assert!(saw_quant16_plain, "expected plain Quant16Soa");
        assert!(saw_quant16_decorr, "expected decorrelated Quant16Soa");
        assert!(saw_oct, "expected OctNormal");
        assert!(saw_palette, "expected PaletteF32");
        assert!(saw_raw, "expected RawBytes");

        let layout = VertexLayout::new(
            60,
            vec![
                AttrSlot::new("POSITION", 0),    // 12B (0..12)
                AttrSlot::new("NORMAL", 12),     // 12B (12..24)
                AttrSlot::new("TEXCOORD_0", 24), // 8B  (24..32)
                AttrSlot::new("COLOR_0", 32),    // 16B (32..48)
                AttrSlot::new("JOINTS_0", 48),   // 4B  (48..52)
                AttrSlot::new("WEIGHTS_0", 52),  // 8B  (52..60)
            ],
        )
        .unwrap();

        let pipeline = MeshUnpackPipeline::new(&device);
        let mut ring = MeshUnpackRing::with_slots(&device, 2);

        let gpu_prims = pipeline
            .decode_smp_to_gpu(&device, &queue, &mut ring, &smp, &layout)
            .expect("decode_smp_to_gpu");
        assert_eq!(gpu_prims.len(), cpu.prims.len());

        for (pi, (gpu_p, cpu_p)) in gpu_prims.iter().zip(cpu.prims.iter()).enumerate() {
            assert_eq!(gpu_p.vertex_count, cpu_p.vertex_count);
            assert_eq!(gpu_p.index_count, cpu_p.index_count);
            let expected_fmt = match cpu_p.index_comp_type {
                5121 | 5123 => Some(wgpu::IndexFormat::Uint16),
                5125 => Some(wgpu::IndexFormat::Uint32),
                _ => None,
            };
            assert_eq!(gpu_p.index_format, expected_fmt);

            // Verify index buffer content matches CPU verbatim.
            if let Some(ref ibo) = gpu_p.index_buffer {
                let ibo_bytes = readback_buffer(&device, &queue, ibo, cpu_p.indices.len() as u64);
                assert_eq!(ibo_bytes, cpu_p.indices, "index mismatch on prim {pi}");
            }

            let vbo_size = u64::from(gpu_p.vertex_count) * u64::from(layout.stride_bytes);
            let vbo_bytes = readback_buffer(&device, &queue, &gpu_p.vertex_buffer, vbo_size);
            let stride = layout.stride_bytes as usize;

            for attr in &cpu_p.attrs {
                let Some(slot) = layout.slot(&attr.name) else {
                    continue;
                };
                let off = slot.offset_bytes as usize;
                let ncomp = attr.ncomp as usize;
                if attr.comp_type == 5126 {
                    let mut max_diff = 0.0f32;
                    for v in 0..cpu_p.vertex_count as usize {
                        for c in 0..ncomp {
                            let gpu_off = v * stride + off + c * 4;
                            let cpu_off = (v * ncomp + c) * 4;
                            let gf = f32::from_le_bytes(
                                vbo_bytes[gpu_off..gpu_off + 4].try_into().unwrap(),
                            );
                            let cf = f32::from_le_bytes(
                                attr.bytes[cpu_off..cpu_off + 4].try_into().unwrap(),
                            );
                            let diff = (gf - cf).abs();
                            if diff > max_diff {
                                max_diff = diff;
                            }
                        }
                    }
                    assert!(
                        max_diff < 1e-5,
                        "prim {pi} attr {} (pos_bits={pos_bits}, oct={normal_precision:?}) max_diff={max_diff}",
                        attr.name
                    );
                } else {
                    let elem_bytes =
                        sub_meshpack_core::glb::comp_type_size(attr.comp_type).unwrap() * ncomp;
                    for v in 0..cpu_p.vertex_count as usize {
                        let gpu_slice = &vbo_bytes[v * stride + off..v * stride + off + elem_bytes];
                        let cpu_slice = &attr.bytes[v * elem_bytes..(v + 1) * elem_bytes];
                        assert_eq!(
                            gpu_slice, cpu_slice,
                            "prim {pi} raw attr {} mismatch at vertex {v}",
                            attr.name
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn gpu_ring_zero_realloc_and_multi_prim_batching() {
    let Some((device, queue)) = request_headless_device() else {
        eprintln!("No headless GPU adapter available; skipping live GPU ring reuse test.");
        return;
    };

    let pipeline = MeshUnpackPipeline::new(&device);
    let mut ring = MeshUnpackRing::with_capacity(&device, 2, 4096, 512, 16);

    // Unpack a single 513-vertex primitive repeatedly: zero GPU buffer reallocs!
    let vcount = 513u32;
    let prim = QuantizedPrim {
        vertex_count: vcount,
        index_count: 0,
        index_comp_type: 0,
        mode: 4,
        indices: Vec::new(),
        attrs: vec![
            QuantizedAttr {
                name: "POSITION".into(),
                comp_type: 5126,
                ncomp: 3,
                normalized: false,
                count: vcount,
                data: QuantizedAttrData::Quant16Soa {
                    channels: vec![
                        (0..vcount as u16).collect(),
                        (0..vcount as u16).map(|i| i.wrapping_mul(3)).collect(),
                        (0..vcount as u16).map(|i| i.wrapping_mul(7)).collect(),
                    ],
                    mins: [-1.0, -2.0, -3.0, 0.0],
                    scales: [1.0 / 65535.0, 2.0 / 65535.0, 3.0 / 65535.0, 0.0],
                    qmask: 0xffff,
                    decorr: true,
                },
            },
            QuantizedAttr {
                name: "NORMAL".into(),
                comp_type: 5126,
                ncomp: 3,
                normalized: false,
                count: vcount,
                data: QuantizedAttrData::OctNormal {
                    qx: (0..vcount as i32)
                        .map(|i| ((i * 17) % 1023 - 511) as i16)
                        .collect(),
                    qy: (0..vcount as i32)
                        .map(|i| ((i * 31) % 1023 - 511) as i16)
                        .collect(),
                    inv_m: 1.0 / 511.0,
                },
            },
        ],
    };
    let layout = VertexLayout::from_prim(&prim).unwrap();
    let vbo_size = u64::from(vcount) * u64::from(layout.stride_bytes);
    let dst_vbo = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("subsmp-ring-test-vbo"),
        size: vbo_size,
        usage: wgpu::BufferUsages::VERTEX
            | wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    for _ in 0..6 {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("subsmp-ring-iter"),
        });
        pipeline
            .unpack_prim_to_gpu(
                &device, &queue, &mut enc, &mut ring, &prim, &layout, &dst_vbo,
            )
            .unwrap();
        queue.submit(std::iter::once(enc.finish()));
    }
    assert_eq!(
        ring.realloc_count(),
        0,
        "expected zero GPU buffer reallocs when capacity fits"
    );

    // Verify too-small VBO and non-STORAGE VBO are rejected cleanly without GPU validation error.
    let small_vbo = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("subsmp-small-vbo"),
        size: 16,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let non_storage_vbo = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("subsmp-no-storage-vbo"),
        size: vbo_size,
        usage: wgpu::BufferUsages::VERTEX,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("subsmp-err-check"),
    });
    assert!(pipeline
        .unpack_prim_to_gpu(&device, &queue, &mut enc, &mut ring, &prim, &layout, &small_vbo)
        .is_err());
    assert!(pipeline
        .unpack_prim_to_gpu(
            &device,
            &queue,
            &mut enc,
            &mut ring,
            &prim,
            &layout,
            &non_storage_vbo
        )
        .is_err());

    // Multi-primitive mesh with 5 prims on a 2-slot ring tests automatic submission batching!
    let five_prims: Vec<PrimMesh> = (0..5)
        .map(|k| make_sphere_with_decorr_and_skinning(4 + k, 8))
        .collect();
    let multi_mesh = make_mesh(five_prims);
    let smp = encode_with_options(&multi_mesh, &EncodeOptions::default()).unwrap();
    let cpu = decode(&smp).unwrap();
    let pos_only = VertexLayout::new(12, vec![AttrSlot::new("POSITION", 0)]).unwrap();
    let gpu_prims = pipeline
        .decode_smp_to_gpu(&device, &queue, &mut ring, &smp, &pos_only)
        .unwrap();
    assert_eq!(gpu_prims.len(), 5);
    for (pi, (gp, cp)) in gpu_prims.iter().zip(cpu.prims.iter()).enumerate() {
        let bytes = readback_buffer(
            &device,
            &queue,
            &gp.vertex_buffer,
            u64::from(gp.vertex_count) * 12,
        );
        let cpu_pos = &cp.attrs[0].bytes;
        assert_eq!(bytes.len(), cpu_pos.len());
        for i in 0..(bytes.len() / 4) {
            let gf = f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
            let cf = f32::from_le_bytes(cpu_pos[i * 4..i * 4 + 4].try_into().unwrap());
            assert!(
                (gf - cf).abs() < 1e-5,
                "multi-prim {pi} float {i}: {gf} vs {cf}"
            );
        }
    }
}
