// These controlled probes supply synthetic intersections in air. Select the
// production boundary sampling functions alongside this geometry substitute.
const MATERIAL_FLAG_SOLID_DIELECTRIC = 64u;
fn medium_at(position: vec3f) -> vec4f { return AIR; }
fn solid_boundary(ray: SceneHit, position: vec3f, wi: vec3f, medium: vec4f) -> SolidBoundary {
    let normal = faceForward(vec3f(0.0, 0.0, 1.0), wi, vec3f(0.0, 0.0, 1.0));
    return SolidBoundary(normal, AIR, dielectric_interface(wi, normal, medium.w, AIR.w));
}
fn scene_has_solid_media() -> bool { return false; }
