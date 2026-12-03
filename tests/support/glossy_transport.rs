//! Compile the production glossy path against each fixture's scene and guide I/O.
use super::preprocess;
use wesl::syntax::GlobalDeclaration;

pub fn source(with_guides: bool) -> String {
    let defines: &[&str] = if with_guides {
        &["DLSS_RR_GUIDE_BUFFERS"]
    } else {
        &[]
    };
    let mut module =
        preprocess::selected_module(include_str!("../../src/realtime/specular_gi.wesl"), defines);
    module.global_directives.clear();
    module.global_declarations.retain(|declaration| {
        matches!(declaration.node(), GlobalDeclaration::Function(f)
            if matches!(f.ident.name().as_str(), "trace_glossy_path" | "emissive_mis_weight" | "nee_mis_weight"))
    });
    let glass = include_str!("../../src/scene/thin_glass.wesl");
    let roulette = include_str!("../../src/scene/path_roulette.wesl");
    format!("{module}\n{glass}\n{roulette}")
}
