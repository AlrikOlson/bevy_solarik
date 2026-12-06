// Writes the camera image of opaque surfaces from the diffuse and specular
// light that the lighting passes stored without the surfaces' colour factors
// (surface_light.wesl). Where the opaque denoiser filtered that light this
// frame (opaque_filter.wesl), the filtered light replaces the stored light.
import bevy_solarik::realtime::camera_visibility::raster_hidden;
import bevy_solarik::realtime::gbuffer_utils::{gpixel_resolve, camera_outgoing};
import bevy_solarik::realtime::opaque_sampling::{sample_address, address_pixel, SPATIAL_MIRROR};
import bevy_solarik::realtime::realtime_bindings::{
    surface_light, view, view_output, gbuffer, depth_buffer, attachment_pixel, constants,
};
import bevy_solarik::realtime::surface_light::{light_factors, unpack_light, shared_diffuse_source};

// The denoiser's diffuse and specular light of this frame at view-local
// pixels: rgb in scene units and, in a, the number of frames the value
// averages. a is 0 where the denoiser filtered nothing, and a diffuse a of -1
// names another pixel (`shared_diffuse` in surface_light.wesl). Both textures
// are read only when `constants.reset` holds FILTERED_LIGHT.
@group(1) @binding(52) var filtered_diffuse: texture_2d<f32>;
@group(1) @binding(53) var filtered_specular: texture_2d<f32>;

// Bit of `constants.reset`: bindings 52 and 53 hold this frame's filtered light.
const FILTERED_LIGHT: u32 = 0x4000u;

// Filtered diffuse light of view-local `pixel` (rgb) and the number of frames
// it averages (a). a is 0 when the denoiser stored none for the pixel.
fn filtered_diffuse_at(pixel: vec2u) -> vec4f {
    var value = textureLoad(filtered_diffuse, pixel, 0);
    if value.a < 0.0 { value = textureLoad(filtered_diffuse, shared_diffuse_source(pixel, value), 0); }
    return value;
}

// Writes the camera target of every pixel that shows an opaque surface: its
// emission, plus its diffuse light times its diffuse factor, plus its specular
// light times its specular factor. A pixel that copied the lighting rays of
// another pixel (opaque_sampling.wesl) takes that pixel's filtered light. A
// pixel whose opaque surface lies behind glass or foliage gets the value 0;
// the primary pass adds the light that passes through to the camera. A pixel
// without an opaque surface keeps the camera target's value.
@compute @workgroup_size(8, 8)
fn compose(@builtin(global_invocation_id) id: vec3u) {
    let pixel = id.xy;
    if any(pixel >= vec2u(view.main_pass_viewport.zw)) { return; }
    let target_pixel = attachment_pixel(pixel);
    let depth = textureLoad(depth_buffer, target_pixel, 0);
    if depth == 0.0 { return; }
    if raster_hidden(pixel, constants.reset) {
        textureStore(view_output, target_pixel, vec4f(0.0, 0.0, 0.0, 1.0));
        return;
    }
    let surface = gpixel_resolve(textureLoad(gbuffer, target_pixel, 0), depth, pixel,
        view.main_pass_viewport.zw, view.world_from_clip);
    let wo = camera_outgoing(surface.world_position, view.view_from_world, view.clip_from_view);
    let factors = light_factors(surface.material, surface.world_normal, wo);
    var light = unpack_light(textureLoad(surface_light, pixel));
    if (constants.reset & FILTERED_LIGHT) != 0u {
        var source = pixel;
        let address = sample_address(pixel, constants.reset);
        if address != 0u && address < SPATIAL_MIRROR { source = address_pixel(address); }
        let diffuse = filtered_diffuse_at(source);
        if diffuse.a > 0.0 { light.diffuse = diffuse.rgb * view.exposure; }
        let specular = textureLoad(filtered_specular, source, 0);
        if specular.a > 0.0 { light.specular = specular.rgb * view.exposure; }
    }
    let exposed = surface.material.emissive * view.exposure
        + factors.diffuse * light.diffuse + factors.specular * light.specular;
    textureStore(view_output, target_pixel, vec4f(exposed, 1.0));
}
