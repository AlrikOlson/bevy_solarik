import bevy_solarik::realtime::opaque_sampling::HAS_SHADING_MAP;
import bevy_solarik::scene::fog::fog_transmission;
import bevy_solarik::realtime::mirror_motion::{is_mirror, first_mirror, append_mirror, terminal_surface,
    MIRROR_DEPTH, MIRROR_EXACT, MIRROR_REUSED, MIRROR_PRIOR_DEPTH, MIRROR_SPATIAL_CANDIDATE, MIRROR_TEXTURED_EMISSION};
import bevy_solarik::realtime::gbuffer_utils::{gpixel_resolve, camera_outgoing, mirror_pixel};
import bevy_solarik::realtime::realtime_bindings::{view, depth_buffer, gbuffer, attachment_pixel, sky_changed};
import bevy_solarik::realtime::camera_visibility::raster_hidden;
import bevy_solarik::filtered_canopy_scene::forest_set_seed;
import bevy_solarik::scene::brdf::{fresnel, has_zero_scattering};
import bevy_solarik::scene::scene_hit::{scene_hit_is_triangle, scene_hit_is_miss};
import bevy_solarik::scene::raytracing_scene_bindings::{
    trace_glass_ray_filtered, resolve_ray_hit_filtered, scene_hit_material, emitted_radiance, sample_sky,
    primary_ray_cone, advance_ray_cone, ray_max_distance, sky_light, RAY_T_MIN, MATERIAL_FLAG_SOLID_DIELECTRIC, TEXTURE_MAP_NONE,
    MATERIAL_FLAG_ALPHA_BLEND, MATERIAL_FLAG_DIFFUSE_BLEND
};

struct MirrorSettings { seed: u32, visibility: u32, frame: u32, history_valid: u32 }
var<immediate> settings: MirrorSettings;

@group(1) @binding(32) var guides: texture_storage_2d<rgba32uint, write>;
@group(1) @binding(33) var old_guides: texture_2d<u32>;
// The denoiser's specular light of the previous frame and of this frame
// (opaque_filter.wesl). This pass writes the pixels of mirrors.
@group(1) @binding(34) var old_signal: texture_2d<f32>;
@group(1) @binding(35) var signal: texture_storage_2d<rgba16float, write>;
fn store_exact(pixel: vec2u, radiance: vec3f, guide: vec4u) {
    var g = guide;
    if all(radiance >= vec3f(0.0)) && all(radiance < vec3f(65000.0)) {
        textureStore(signal, pixel, vec4f(radiance, 1.0));
        g.w |= MIRROR_EXACT;
    }
    textureStore(guides, pixel, g);
}

@compute @workgroup_size(8,8)
fn mirror_visibility(@builtin(global_invocation_id) id: vec3u) {
    let pixel = id.xy;
    let size = vec2u(view.main_pass_viewport.zw);
    if any(pixel >= size) { return; }
    let p = attachment_pixel(pixel);
    let packed = textureLoad(gbuffer, p, 0);
    if !mirror_pixel(packed) { return; }
    forest_set_seed(vec2u(pixel.x + pixel.y * size.x, settings.seed ^ 0x57a7619bu));
    textureStore(guides, pixel, vec4u(0u));
    let depth = textureLoad(depth_buffer, p, 0);
    if depth == 0.0 || raster_hidden(pixel, settings.visibility) { return; }
    let primary = gpixel_resolve(packed, depth, pixel, vec2f(size), view.world_from_clip);
    var path = first_mirror(pixel, primary.world_position, primary.world_normal);
    if path.identity == 0u { return; }
    // An analytic light or a refractive medium can contribute between hits.
    // Keep full transport for these segments and use only their geometry guides.
    let simple = sky_light.local_light_count == 0u && sky_light.directional_light_count == 0u
        && (sky_light.material_transport_flags & MATERIAL_FLAG_SOLID_DIELECTRIC) == 0u;
    let wo = camera_outgoing(primary.world_position, view.view_from_world, view.clip_from_view);
    let cos_view = dot(wo, primary.world_normal);
    if cos_view < 0.0001 { return; }
    var wi = reflect(-wo, primary.world_normal);
    var origin = primary.world_position + RAY_T_MIN * primary.world_normal;
    var weight = fresnel(primary.material.base_color, cos_view);
    // Light that the mirror reflects towards the camera. `compose` adds the
    // mirror's own emission (compose.wesl).
    var light = vec3f(0.0);
    var cone = primary_ray_cone(view.clip_from_view, vec2f(size), distance(primary.world_position, view.world_position));
    for (var bounce = 0u; bounce < 24u; bounce++) {
        let ray = trace_glass_ray_filtered(origin, wi, RAY_T_MIN, ray_max_distance(), cone);
        @if(!NO_FOG_VOLUMES) if simple {
            let metres = select(ray.t, ray_max_distance(), scene_hit_is_miss(ray));
            weight *= fog_transmission(origin, wi, metres);
        }
        if scene_hit_is_miss(ray) {
            if simple {
                store_exact(pixel, light + weight * sample_sky(wi), vec4u(0u));
            }
            return;
        }
        if !scene_hit_is_triangle(ray) { return; }
        let material = scene_hit_material(ray);
        if (material.flags & (MATERIAL_FLAG_SOLID_DIELECTRIC | MATERIAL_FLAG_ALPHA_BLEND | MATERIAL_FLAG_DIFFUSE_BLEND)) != 0u { return; }
        cone = advance_ray_cone(cone, ray.t);
        let hit = resolve_ray_hit_filtered(ray, wi, cone);
        light += weight * emitted_radiance(hit.material, -wi);
        if is_mirror(hit.material) {
            path = append_mirror(path, ray, hit);
            if path.identity == 0u { return; }
            let cosine = dot(-wi, hit.world_normal);
            if cosine < 0.0001 { return; }
            weight *= fresnel(hit.material.base_color, cosine);
            wi = reflect(wi, hit.world_normal);
            origin = hit.world_position + hit.geometric_world_normal * RAY_T_MIN;
            continue;
        }
        let surface = terminal_surface(path, ray, hit);
        if surface.key == 0u || any(surface.depths <= vec2f(0.0)) || any(surface.depths > vec2f(1.0)) { return; }
        var g = vec4u(bitcast<u32>(surface.depths.x) | MIRROR_DEPTH, surface.key, pack2x16float(surface.grid_motion),
            bitcast<u32>(surface.depths.y) & MIRROR_PRIOR_DEPTH);
        if simple && has_zero_scattering(hit.material) {
            store_exact(pixel, light, g);
            return;
        } else if simple && sky_light.fog_count == 0u && hit.material.roughness >= 0.125 && settings.history_valid != 0u && !sky_changed()
            && ((pixel.x & 1u) + 2u * (pixel.y & 1u)) != (settings.frame & 3u) {
            let q = vec2i(round(vec2f(pixel) - vec2f(size) * unpack2x16float(g.z)));
            if all(q >= vec2i(0)) && all(q < vec2i(size)) {
                let old = textureLoad(old_guides, q, 0);
                let z = bitcast<f32>(old.x & ~MIRROR_DEPTH);
                if (old.x & MIRROR_DEPTH) != 0u && old.y == g.y && (old.w & 3u) < 3u && abs(z-surface.depths.y) <= 0.0025*surface.depths.y {
                    let saved = textureLoad(old_signal, q, 0);
                    if saved.a >= 1.0 {
                        // Bound time since a measured sample even when motion follows the phase pattern.
                        g.w |= MIRROR_REUSED | ((old.w & 3u) + 1u);
                        textureStore(signal, pixel, saved);
                    }
                }
            }
        }
        if settings.history_valid == 0u && any(material.emissive > vec3f(0.0)) && material.emissive_texture_id != TEXTURE_MAP_NONE {
            g.w |= MIRROR_TEXTURED_EMISSION;
        }
        // For a fresh broad lobe on one matte triangle, the current signal is free
        // until reconstruction. Three exact binary16 integers identify that primitive.
        if settings.history_valid == 0u && (settings.visibility & HAS_SHADING_MAP) != 0u
            && view.clip_from_view[3].w == 0.0 && simple && sky_light.fog_count == 0u && bounce == 0u
            && hit.material.roughness >= 0.16 && hit.material.metallic == 0.0
            && !hit.material.lommel && hit.material.gaussian_weight == 0.0 && hit.material.diffuse_transmission == 0.0
            && all(material.emissive == vec3f(0.0)) && cos_view > 0.25
            && abs(dot(hit.world_normal,hit.triangle_world_normal)) >= 0.99999 {
            let primitive = ray.triangle.primitive;
            textureStore(signal, pixel, vec4f(f32(primitive & 2047u), f32((primitive >> 11u) & 2047u),
                f32(primitive >> 22u), 0.0));
            g.w |= MIRROR_SPATIAL_CANDIDATE;
        }
        textureStore(guides, pixel, g);
        return;
    }
    if simple {
        store_exact(pixel, light, vec4u(0u));
    }
}
