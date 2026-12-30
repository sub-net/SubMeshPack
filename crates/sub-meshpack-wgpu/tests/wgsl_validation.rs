use naga::valid::{Capabilities, ValidationFlags, Validator};
use sub_meshpack_wgpu::{MESHLET_UNPACK_WGSL, SHADER_MODULES, VERTEX_UNPACK_WGSL};

fn validate_module(
    validator: &mut Validator,
    name: &str,
    src: &str,
    expected_eps: &[&str],
    expected_wg_size: [u32; 3],
) {
    let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|err| {
        panic!(
            "WGSL parse failed for {name}:\n{}",
            err.emit_to_string(src)
        )
    });
    let info = validator.validate(&module).unwrap_or_else(|err| {
        panic!(
            "WGSL validation failed for {name}:\n{}",
            err.emit_to_string(src)
        )
    });

    for &expected in expected_eps {
        let (idx, ep) = module
            .entry_points
            .iter()
            .enumerate()
            .find(|(_, ep)| ep.name == expected)
            .unwrap_or_else(|| panic!("{name} missing compute entry point `{expected}`"));
        assert_eq!(
            ep.stage,
            naga::ShaderStage::Compute,
            "{name}::{expected} must be a compute shader"
        );
        assert_eq!(
            ep.workgroup_size, expected_wg_size,
            "{name}::{expected} must use workgroup_size({expected_wg_size:?})"
        );
        let _ = info.get_entry_point(idx);
    }
}

#[test]
fn wgsl_parses_and_validates_with_baseline_capabilities() {
    assert!(!SHADER_MODULES.is_empty());
    assert!(
        SHADER_MODULES
            .iter()
            .any(|&(name, src)| name == "vertex_unpack.wgsl" && src == VERTEX_UNPACK_WGSL),
        "SHADER_MODULES must include vertex_unpack.wgsl"
    );
    assert!(
        SHADER_MODULES
            .iter()
            .any(|&(name, src)| name == "meshlet_unpack.wgsl" && src == MESHLET_UNPACK_WGSL),
        "SHADER_MODULES must include meshlet_unpack.wgsl"
    );

    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    for &(name, src) in SHADER_MODULES {
        match name {
            "vertex_unpack.wgsl" => validate_module(
                &mut validator,
                name,
                src,
                &[
                    "unpack_quant16",
                    "unpack_oct_normal",
                    "unpack_palette_f32",
                    "unpack_raw_words",
                ],
                [256, 1, 1],
            ),
            "meshlet_unpack.wgsl" => validate_module(
                &mut validator,
                name,
                src,
                &["meshlet_cull_and_unpack"],
                [64, 1, 1],
            ),
            other => panic!("unrecognized shader module in SHADER_MODULES: {other}"),
        }
    }
}
