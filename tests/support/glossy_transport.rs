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
    // These transport fixtures count replacement ownership. The physical camera
    // readback tests the primary and previous plane geometry independently.
    let guides = if with_guides {
        r#"
struct MirrorPath { identity: u32 }
struct VirtualSurface { key: u32 }
fn first_mirror(pixel: vec2u, point: vec3f, normal: vec3f) -> MirrorPath { return MirrorPath(1u); }
fn append_mirror(path: MirrorPath, ray: SceneHit, hit: ResolvedRayHitFull) -> MirrorPath { return path; }
fn terminal_surface(path: MirrorPath, ray: SceneHit, hit: ResolvedRayHitFull) -> VirtualSurface { return VirtualSurface(path.identity); }
fn is_mirror(m: ResolvedMaterial) -> bool { return m.metallic == 1.0 && !m.lommel && m.roughness <= MIRROR_ROUGHNESS_THRESHOLD; }
fn replace_primary_surface(pixel: vec2u, hit: ResolvedRayHitFull, surface: VirtualSurface) { replacements += 1u; }
"#
    } else {
        ""
    };
    let glass = include_str!("../../src/scene/thin_glass.wesl");
    let roulette = include_str!("../../src/scene/path_roulette.wesl");
    format!(
        "{module}\n{guides}\n{glass}\n{roulette}\n{}",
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
