import bevy_render::view::View;
import bevy_pbr::prepass::bindings::PreviousViewUniforms;

// Motion is measured between unjittered images, including when the current
// and previous G-buffers have different subpixel offsets.
fn surface_motion_vector(current: vec3f, previous: vec3f, view: View, previous_view: PreviousViewUniforms) -> vec2f {
    let a = view.unjittered_clip_from_world * vec4f(current, 1.0);
    let b = previous_view.unjittered_clip_from_world * vec4f(previous, 1.0);
    return (a.xy / a.w - b.xy / b.w) * vec2f(0.5, -0.5);
}
