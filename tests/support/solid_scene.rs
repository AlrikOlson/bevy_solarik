use super::preprocess::selected_module;

pub fn solid_scene_fixture() -> String {
    use wesl::syntax::GlobalDeclaration;
    let mut module = selected_module(include_str!("../../src/scene/solid_boundary.wesl"), &[]);
    module.global_directives.clear();
    module.global_declarations.retain(|d| match d.node() {
        GlobalDeclaration::Struct(_) => true,
        GlobalDeclaration::Function(f) => {
            matches!(f.ident.name().as_str(), "boundary_offset" | "sample_solid")
        }
        _ => false,
    });
    format!(
        "{}\n{}\n{}\n{}",
        include_str!("../../src/scene/dielectric.wesl"),
        module,
        super::preprocess::select(
            include_str!("../../src/scene/fog.wesl"),
            &["NO_FOG_VOLUMES"]
        ),
        include_str!("solid_scene_fixture.wgsl")
    )
}
