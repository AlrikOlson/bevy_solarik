//! Compile the production glossy path against each fixture's scene and guide I/O.
use super::preprocess;
#[path = "solid_scene.rs"]
mod solid_scene;

pub fn source(with_guides: bool) -> String {
    let defines: &[&str] = if with_guides {
        &["DLSS_RR_GUIDE_BUFFERS"]
    } else {
        &[]
    };
    let module = functions(
        include_str!("../../src/realtime/specular_gi.wesl"),
        defines,
        &[
            "trace_glossy_path",
            "trace_glossy_in_medium",
            "emissive_mis_weight",
            "cached_diffuse_scattering",
            "sample_glossy_direct",
        ],
    );
    let glass = include_str!("../../src/scene/thin_glass.wesl");
    let roulette = include_str!("../../src/scene/path_roulette.wesl");
    format!(
        "{module}\n{glass}\n{roulette}\n{}",
        solid_scene::solid_scene_fixture()
    )
}

/// Select named production functions when the probe owns the surrounding scene and bindings.
pub fn functions(source: &str, defines: &[&str], names: &[&str]) -> String {
    use wesl::syntax::GlobalDeclaration;
    let mut module = preprocess::selected_module(source, defines);
    module.global_directives.clear();
    module.global_declarations.retain(|decl| {
        matches!(decl.node(), GlobalDeclaration::Function(f) if names.contains(&f.ident.name().as_str()))
    });
    assert_eq!(
        module.global_declarations.len(),
        names.len(),
        "missing shader functions {names:?}"
    );
    module.to_string()
}
