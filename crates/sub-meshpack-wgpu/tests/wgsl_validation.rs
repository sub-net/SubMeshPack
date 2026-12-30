use naga::valid::{Capabilities, ValidationFlags, Validator};
use sub_meshpack_wgpu::{SHADER_MODULES, VERTEX_UNPACK_WGSL};

#[test]
fn wgsl_parses_and_validates_with_baseline_capabilities() {
    assert!(!SHADER_MODULES.is_empty());
    assert!(
        SHADER_MODULES
            .iter()
            .any(|&(name, src)| name == "vertex_unpack.wgsl" && src == VERTEX_UNPACK_WGSL),
        "SHADER_MODULES must include vertex_unpack.wgsl"
    );

    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    for &(name, src) in SHADER_MODULES {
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

        let expected_eps = [
            "unpack_quant16",
            "unpack_oct_normal",
            "unpack_palette_f32",
            "unpack_raw_words",
        ];
        for expected in expected_eps {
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
                ep.workgroup_size,
                [256, 1, 1],
                "{name}::{expected} must use workgroup_size(256)"
            );
            let _ = info.get_entry_point(idx);
        }
    }
}
