import bevy_solarik::scene::fog::fog_transmission;
@if((RAY_MATERIAL_FOOTPRINTS)) import bevy_solarik::scene::raytracing_scene_bindings::trace_glass_ray_filtered;
import bevy_solarik::realtime::optical_denoise::{CameraTerminals, OpticalTerminal, OpticalReceiver, path_event, share_terminals, filtered_receiver};
import bevy_solarik::scene::scene_hit::{SceneHit, scene_hit_is_triangle};
import bevy_solarik::scene::raytracing_scene_bindings::ResolvedRayHitFull;
import bevy_solarik::scene::brdf::has_zero_scattering;
import bevy_solarik::scene::solid_boundary::{medium_at, SolidBoundary, solid_boundary, boundary_offset, may_hit_primary_glass, scene_has_solid_media};
import bevy_solarik::scene::sampling::analytic_light_radiance;
import bevy_pbr::render::utils::{rand_f, rand_u};
import bevy_solarik::scene::path_roulette::apply_russian_roulette;
import bevy_solarik::scene::raytracing_scene_bindings::{constant_absorber, constant_emitter_radiance, sky_light};
import bevy_solarik::scene::dielectric::{medium_transmission, medium_key};
import bevy_solarik::scene::raytracing_scene_bindings::{MATERIAL_FLAG_SOLID_DIELECTRIC, sample_sky};
import bevy_solarik::filtered_canopy_scene::forest_set_seed;
import bevy_solarik::scene::scene_hit::scene_hit_is_miss;
import bevy_solarik::scene::raytracing_scene_bindings::scene_hit_material;
import bevy_solarik::scene::raytracing_scene_bindings::scene_hit_alpha;
@if((RAY_MATERIAL_FOOTPRINTS)) import bevy_solarik::scene::raytracing_scene_bindings::primary_ray_cone;
@if((RAY_MATERIAL_FOOTPRINTS)) import bevy_solarik::scene::raytracing_scene_bindings::advance_ray_cone;
@if((RAY_MATERIAL_FOOTPRINTS)) import bevy_solarik::scene::raytracing_scene_bindings::resolve_ray_hit_filtered;
import bevy_solarik::scene::thin_glass::thin_glass_weights;
import bevy_solarik::scene::thin_glass::offset_thin_glass_ray;
import bevy_solarik::realtime::camera_visibility::{camera_ray, camera_hits, camera_medium, hides_raster, saved_camera_hit, camera_boundary, HAS_CAMERA_HITS};
import bevy_solarik::realtime::gbuffer_utils::{ResolvedGPixel, pixel_angle, lighting_sample_count};
import bevy_solarik::scene::raytracing_scene_bindings::emitted_radiance;
import bevy_solarik::scene::raytracing_scene_bindings::trace_glass_ray;
import bevy_solarik::scene::raytracing_scene_bindings::materials;
import bevy_solarik::scene::raytracing_scene_bindings::material_ids;
import bevy_solarik::scene::raytracing_scene_bindings::MATERIAL_FLAG_ALPHA_BLEND;
import bevy_solarik::scene::raytracing_scene_bindings::MATERIAL_FLAG_DIFFUSE_BLEND;
import bevy_solarik::scene::raytracing_scene_bindings::resolve_material_alpha;
import bevy_solarik::scene::raytracing_scene_bindings::resolve_ray_hit_full;
import bevy_solarik::scene::raytracing_scene_bindings::RAY_T_MIN;
import bevy_solarik::scene::raytracing_scene_bindings::ray_max_distance;
import bevy_solarik::realtime::specular_gi::trace_glossy_path;
import bevy_solarik::realtime::surface_path::shade_surface_path;
import bevy_solarik::realtime::optical_lighting::{shade_optical_endpoint, select_proposal_tile};
import bevy_solarik::realtime::surface_path::focused_receiver_light;
import bevy_solarik::realtime::realtime_bindings::view_output;
import bevy_solarik::realtime::realtime_bindings::depth_buffer;
import bevy_solarik::realtime::realtime_bindings::view;
import bevy_solarik::realtime::realtime_bindings::attachment_pixel;
import bevy_solarik::realtime::realtime_bindings::constants;
@if((DLSS_RR_GUIDE_BUFFERS)) import bevy_solarik::realtime::resolve_dlss_rr_textures::resolve_background_guides;

enable wgpu_ray_query;




var<workgroup> eye_medium: vec4f;

@if(!DEFER_OPTICAL_LIGHTING)
@compute @workgroup_size(8, 8, 1)
fn primary_glass(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) local: u32) {
    if local == 0u { eye_medium = medium_at(view.world_position); }
    workgroupBarrier();
    let reconstruct = (constants.reset & 0x80000000u) != 0u;
    let group = id.xy / 8u;
    select_proposal_tile(group);
    let angle = pixel_angle(view.clip_from_view, view.main_pass_viewport.w);
    let step = select(1u, 2u, reconstruct && angle > 0.0024);
    let pixel = (group / step) * (8u * step) + (id.xy % 8u) * step + group % step;
    var terminals: CameraTerminals;
    let base = measure_camera_ray(pixel, reconstruct, &terminals);
    var color = base.rgb;
    if reconstruct {
        let count = lighting_sample_count(angle);
        let scattering = measure_scattering(terminals.transmitted, terminals.reflected, count);
        terminals.transmitted.receiver.radiance = scattering[0];
        terminals.reflected.receiver.radiance = scattering[1];
        share_terminals(local, terminals);
        workgroupBarrier();
        let t = filtered_receiver(local, terminals.transmitted.receiver, false, f32(step));
        let r = filtered_receiver(local, terminals.reflected.receiver, true, f32(step));
        color += terminals.transmitted.throughput * t.radiance + terminals.reflected.throughput * r.radiance;
    }
    publish_camera_pixel(pixel, color, base.a);
}

fn publish_camera_pixel(physical: vec2u, color: vec3f, coverage: f32) {
    if coverage < 0.0 { return; }
    let attachment = attachment_pixel(physical);
    textureStore(view_output, attachment, vec4f(color * view.exposure, textureLoad(view_output, attachment).a));
@if(DLSS_RR_GUIDE_BUFFERS) {
    if coverage > 0.0 { resolve_background_guides(physical); }
}
}

// The light each of the two terminals scatters toward the camera, from
// `count` samples each. One loop lights the first terminal and then the
// second, each with its own random sequence, because the driver compiles a
// copy of the whole light estimator for each call site that reaches it.
@if(!DEFER_OPTICAL_LIGHTING)
fn measure_scattering(first: OpticalTerminal, second: OpticalTerminal, count: u32) -> array<vec3f, 2> {
    var scattering: array<vec3f, 2>;
    var terminal = first;
    var rng = first.seed;
    var sum = vec3f(0.0);
    for (var sample = 0u; sample < 2u * count; sample++) {
        let index = sample / count;
        if sample == count {
            terminal = second;
            rng = second.seed;
            sum = vec3f(0.0);
        }
        if terminal.receiver.slope == 0.0 { continue; }
        sum += shade_optical_endpoint(terminal.surface, terminal.receiver.outgoing, terminal.medium, &rng);
        if sample + 1u == (index + 1u) * count {
            scattering[index] = focused_receiver_light(terminal.surface, terminal.receiver.outgoing) + sum / f32(count);
        }
    }
    return scattering;
}

fn measure_camera_ray(pixel: vec2u, reconstruct: bool, endpoints: ptr<function, CameraTerminals>) -> vec4f {
    if any(pixel >= vec2u(view.main_pass_viewport.zw)) { return vec4f(0.0, 0.0, 0.0, -1.0); }
@if(DEFER_OPTICAL_LIGHTING) {
    let eye = bitcast<vec4f>(textureLoad(camera_medium, vec2u(0u), 0));
    if view.clip_from_view[3][3] == 0.0 && all(eye.xyz == vec3f(0.0)) && !hides_raster(textureLoad(camera_hits, pixel, 0)) {
        return vec4f(0.0, 0.0, 0.0, -1.0);
    }
}
    let ray = camera_ray(pixel);
    if !may_hit_primary_glass(ray.origin, ray.direction, ray.limit) { return vec4f(0.0,0.0,0.0,-1.0); }
    var rng = pixel.x + pixel.y * u32(view.main_pass_viewport.z) + constants.frame_index;
    forest_set_seed(vec2u(pixel.x+pixel.y*u32(view.main_pass_viewport.z),constants.frame_index^0x71478d15u));
    let background = textureLoad(view_output, attachment_pixel(pixel));
@if(DEFER_OPTICAL_LIGHTING) var medium = bitcast<vec4f>(textureLoad(camera_medium, vec2u(0u), 0));
@if(!DEFER_OPTICAL_LIGHTING) var medium = eye_medium;
    if view.clip_from_view[3][3] != 0.0 { medium = medium_at(ray.origin); }
@if(FULL_COVERAGE_TRIANGLES) {
    if (constants.reset & HAS_CAMERA_HITS) != 0u {
        let first = textureLoad(camera_hits, pixel, 0);
        if !hides_raster(first) {
            // The native visibility pass proved this segment has no optical
            // boundary. Apply any incident-medium absorption to the raster light.
            if all(medium.xyz == vec3f(0.0)) { return vec4f(0.0, 0.0, 0.0, -1.0); }
            let metres = select(ray.limit, bitcast<f32>(first.z), first.x != 0u);
            return vec4f(medium_transmission(medium, metres) * background.rgb / view.exposure, 0.0);
        }
    }
}
    return composite_primary_glass(pixel, ray.origin, ray.direction, ray.limit, background.rgb / view.exposure, medium, &rng, reconstruct, endpoints);
}

fn optical_event(chain: u32, ray: SceneHit, bounce: bool) -> u32 {
    return path_event(chain, ray.triangle.slot, u32(bounce) | (u32(ray.triangle.front_face) << 1u));
}

// The compatible signal is outgoing scattering in the incident medium.
// Exclude sharp and directional material responses that need a narrower footprint.
fn optical_receiver(ray: SceneHit, hit: ResolvedRayHitFull, outgoing: vec3f, medium: vec4f,
    chain: u32, path_length: f32) -> OpticalReceiver {
    let m = hit.material;
    if !scene_hit_is_triangle(ray) || m.roughness <= 0.0225 || m.gaussian_weight > 0.0 || m.lommel
        || m.diffuse_transmission > 0.0 || any(m.base_color > vec3f(1.0)) {
        var local: OpticalReceiver;
        local.outgoing = outgoing;
        return local;
    }
    let color = pack4x8unorm(vec4f(m.base_color, m.metallic));
    let props = pack4x8unorm(vec4f(m.perceptual_roughness, m.reflectance, 0.0, 0.0));
    let material = path_event(color, props, material_ids[ray.triangle.slot]);
    let key = path_event(chain, ray.triangle.slot, bitcast<u32>(medium.w));
    let span = 2.0 * select(1.0, path_length, view.clip_from_view[3][3] == 0.0)
        / (abs(view.clip_from_view[1][1]) * view.main_pass_viewport.w);
    return OpticalReceiver(hit.world_position, key, hit.world_normal, material, outgoing, m.roughness, vec3f(0.0), max(span, 1e-6));
}

// Thin panes split reflected and straight-through light. Closed interfaces
// retain the transmitted silhouette and sample the sum of their reflections.
fn composite_primary_glass(pixel_id: vec2u, initial_origin: vec3f, initial_direction: vec3f, max_distance: f32, background: vec3f, medium: vec4f, rng: ptr<function, u32>, reconstruct: bool, endpoints: ptr<function, CameraTerminals>) -> vec4f {
    var reflection: CameraReflection;
    var origin = initial_origin;
    var direction = initial_direction;
    var incident = medium;
    var limit = max_distance;
    var behind = background;
    var primary = true;
    var collect = reconstruct;
    var chain = 2166136261u;
    var length_so_far = 0.0;
    var weight = vec3f(1.0);
    var main: vec4f;
    loop {
        var terminal: OpticalTerminal;
        let result = follow_interfaces(pixel_id, origin, direction, incident, limit, behind,
            primary, &reflection, rng, collect, chain, length_so_far, &terminal);
        if !primary {
            terminal.throughput *= weight;
            (*endpoints).reflected = terminal;
@if(DEFER_OPTICAL_LIGHTING) {
            if (*endpoints).strong_reflection {
                (*endpoints).transmitted.continuous = (*endpoints).transmitted.continuous && terminal.continuous;
                // Reflection is an independent estimate of the sum over interfaces.
                // Distinct draws belong in the same camera footprint when the
                // deterministic transmitted lobe and receiver still agree.
            }
}
            return vec4f(main.rgb + weight * result.rgb, main.a);
        }
        main = result;
        (*endpoints).transmitted = terminal;
        if reflection.mass == 0.0 { return main; }
@if(DEFER_OPTICAL_LIGHTING) {
        (*endpoints).strong_reflection = reflection.mass >= 0.25;
}
        var importance = 4.0;
        var draw = rand_u(rng);
@if(DEFER_OPTICAL_LIGHTING) {
        let width = constants.geometry_width;
        if width > 1u {
            let phase = vec2u(constants.render_frame, constants.render_frame / constants.shading_width) % width;
            let offset = pixel_id % width;
            if all(offset == phase) { importance = 8.0; }
            // Stratify reflection survival in two dimensions. A randomized
            // permutation keeps every paid ray's marginal probability uniform.
            let cell = pixel_id / width;
            let tile = cell / 8u;
            var scramble = path_event(constants.frame_index, tile.x, tile.y);
            scramble = path_event(scramble, offset.x, offset.y);
            var rank = 0u;
            for (var bit = 0u; bit < 3u; bit++) {
                rank = (rank << 2u) | ((((cell.x ^ cell.y) >> bit) & 1u) << 1u) | ((cell.y >> bit) & 1u);
            }
            draw = (((rank << 26u) ^ rand_u(&scramble)) & 0xfc000000u) | (draw & 0x03ffffffu);
        }
}
        weight = reflection.weight * (importance * reflection.mass);
        if !apply_russian_roulette(&weight, 0u, draw) { return main; }
        weight /= importance;
        primary = false;
        origin = reflection.origin;
        direction = reflection.direction;
        incident = reflection.medium;
        limit = ray_max_distance();
        behind = vec3f(0.0);
        collect = reflection.collect;
        chain = reflection.chain;
        length_so_far = reflection.path_length;
    }
    return main;
}

// Select one of the reflected contributions along the transmitted camera ray.
// Its selection probability is proportional to the largest RGB component.
// A TIR event continues the path directly and needs no additional branch.
struct CameraReflection {
    origin: vec3f,
    direction: vec3f,
    medium: vec4f,
    weight: vec3f,
    mass: f32,
    collect: bool,
    chain: u32,
    path_length: f32,
}

fn follow_interfaces(pixel_id: vec2u, initial_origin: vec3f, initial_direction: vec3f, initial_medium: vec4f,
    max_distance: f32, background: vec3f, primary: bool, reflection: ptr<function, CameraReflection>, rng: ptr<function, u32>,
    reconstruct: bool, initial_chain: u32, initial_path_length: f32, endpoint: ptr<function, OpticalTerminal>) -> vec4f {
    var collect = reconstruct;
    var chain = initial_chain;
    var path_length = initial_path_length;
    var origin = initial_origin;
    var direction = initial_direction;
    var medium = initial_medium;
    var follows_raster = primary;
    var minimum = select(0.0, RAY_T_MIN, primary && !scene_has_solid_media());
    var scatter_position = initial_origin;
@if(RAY_MATERIAL_FOOTPRINTS) {
    var cone = primary_ray_cone(view.clip_from_view, view.main_pass_viewport.zw, distance(initial_origin, view.world_position));
}
    var transmission = vec3(1.0);
    var radiance = vec3(0.0);
    var has_glass = select(1.0, 0.0, primary);
    for (var i = 0u; i <= 32u; i += 1u) {
        var remaining = ray_max_distance();
        if follows_raster { remaining = max_distance - dot(origin - initial_origin, direction); }
        if remaining <= minimum { return vec4(radiance + transmission * background, has_glass); }
        var ray: SceneHit;
@if(FULL_COVERAGE_TRIANGLES) {
        if primary && i == 0u && (constants.reset & HAS_CAMERA_HITS) != 0u {
            ray = saved_camera_hit(pixel_id);
        } else {
            ray = trace_glass_ray(origin, direction, minimum, remaining);
        }
}
@if(!FULL_COVERAGE_TRIANGLES && RAY_MATERIAL_FOOTPRINTS) {
        ray = trace_glass_ray_filtered(origin, direction, minimum, remaining, cone);
}
@if(!FULL_COVERAGE_TRIANGLES && !RAY_MATERIAL_FOOTPRINTS) {
        ray = trace_glass_ray(origin, direction, minimum, remaining);
}
        minimum = RAY_T_MIN;
        let segment = select(ray.t, remaining, scene_hit_is_miss(ray));
        radiance += transmission * analytic_light_radiance(origin, direction, segment, !follows_raster, scatter_position, medium.xyz);
        transmission *= medium_transmission(medium, segment);
        // Bevy composites the primary camera segment in its fog pass. We own the bent path.
        if !follows_raster { transmission *= fog_transmission(origin, direction, segment); }
        if scene_hit_is_miss(ray) {
            if follows_raster { return vec4(radiance + transmission * background, has_glass); }
@if(DEFER_OPTICAL_LIGHTING) {
            if sky_light.intensity == 0.0 && sky_light.directional_light_count == 0u && sky_light.local_light_count == 0u {
                (*endpoint).continuous = true;
                (*endpoint).topology = path_event((*endpoint).topology, 0xffffffffu, 0u);
                (*endpoint).receiver.outgoing = -direction;
                (*endpoint).receiver.slope = 1.0;
            }
}
            return vec4(radiance + transmission * sample_sky(direction), has_glass);
        }
        let material = scene_hit_material(ray);
        path_length += ray.t;
@if(RAY_MATERIAL_FOOTPRINTS) {
        cone = advance_ray_cone(cone, ray.t);
}
        // An opaque surface behind glass ends the path, and the path estimator
        // shades it. The driver compiles a copy of that estimator for each
        // call site, so this surface and a surface with diffuse coverage
        // share the one call below.
        var ends_at_surface = false;
@if(!FULL_COVERAGE_TRIANGLES) {
        var path_surface: ResolvedRayHitFull;
}
        if (material.flags & (MATERIAL_FLAG_ALPHA_BLEND | MATERIAL_FLAG_DIFFUSE_BLEND | MATERIAL_FLAG_SOLID_DIELECTRIC)) == 0u {
            // Raster depth bounds this query. An earlier opaque hit was omitted
            // by raster (e.g. a building's back-facing wall), so sky/background
            // cannot stand in for its radiance. Preserve nonglass pixels.
            if has_glass == 0.0 { return vec4(transmission * background, 0.0); }
@if(DEFER_OPTICAL_LIGHTING) {
            (*endpoint).topology = path_event((*endpoint).topology, ray.triangle.slot, 0u);
}
            if !follows_raster && constant_absorber(material) {
@if(DEFER_OPTICAL_LIGHTING) {
                (*endpoint).topology = path_event((*endpoint).topology, ray.triangle.primitive, 0u);
                (*endpoint).continuous = true;
                (*endpoint).receiver.outgoing = -direction;
                (*endpoint).receiver.slope = 1.0;
}
                return vec4(radiance + transmission * constant_emitter_radiance(ray, material, -direction), has_glass);
            }
@if(RAY_MATERIAL_FOOTPRINTS) {
            let hidden = resolve_ray_hit_filtered(ray, direction, cone);
}
@if(!(RAY_MATERIAL_FOOTPRINTS)) {
            let hidden = resolve_ray_hit_full(ray);
}
            if !follows_raster {
                if has_zero_scattering(hidden.material) {
                    return vec4(radiance + transmission * emitted_radiance(hidden, -direction), has_glass);
                }
                let emitted = emitted_radiance(hidden, -direction);
@if(DEFER_OPTICAL_LIGHTING) {
                // The lighting pass resolves this same triangle and incident ray.
                (*endpoint).receiver = optical_receiver(ray, hidden, -direction, medium, chain, path_length);
                (*endpoint).continuous = (*endpoint).receiver.slope > 0.0;
                (*endpoint).throughput = transmission;
                (*endpoint).medium = medium;
                (*endpoint).seed = rand_u(rng);
                (*endpoint).triangle = vec4u(ray.triangle.slot + 1u, ray.triangle.primitive, bitcast<vec2u>(ray.triangle.barycentrics));
                (*endpoint).front_face = ray.triangle.front_face;
    @if(RAY_MATERIAL_FOOTPRINTS) { (*endpoint).cone = cone; }
                return vec4f(radiance + transmission * emitted, has_glass);
}
@if(!DEFER_OPTICAL_LIGHTING) {
                if collect {
                    let receiver = optical_receiver(ray, hidden, -direction, medium, chain, path_length);
                    if receiver.slope > 0.0 {
                        *endpoint = OpticalTerminal(receiver, transmission, hidden, medium, rand_u(rng));
                        return vec4f(radiance + transmission * emitted, has_glass);
                    }
                }
                let scattered = focused_receiver_light(hidden, -direction) + shade_optical_endpoint(hidden, -direction, medium, rng);
                return vec4f(radiance + transmission * (emitted + scattered), has_glass);
}
            }
@if(!FULL_COVERAGE_TRIANGLES) {
            // The path estimator shades this surface below, where it also
            // shades a surface with diffuse coverage.
            path_surface = hidden;
            ends_at_surface = true;
}
@if(FULL_COVERAGE_TRIANGLES) {
            return vec4(radiance + transmission * background, has_glass);
}
        }
        if !ends_at_surface && i == 32u { break; }
        if !ends_at_surface { has_glass = 1.0; }
        if !ends_at_surface && (material.flags & MATERIAL_FLAG_SOLID_DIELECTRIC) != 0u {
            scatter_position = origin + direction * ray.t;
@if(FULL_COVERAGE_TRIANGLES) {
            var boundary: SolidBoundary;
            if primary && i == 0u && (constants.reset & HAS_CAMERA_HITS) != 0u {
                boundary = camera_boundary(pixel_id, ray, scatter_position, direction, medium);
            } else { boundary = solid_boundary(ray, scatter_position, direction, medium); }
}
@if(!FULL_COVERAGE_TRIANGLES) {
            let boundary = solid_boundary(ray, scatter_position, direction, medium);
}
            let optics = boundary.optics;
            let reflected = reflect(direction, boundary.normal);
            var bounce = optics.fresnel == 1.0;
@if(DEFER_OPTICAL_LIGHTING) {
            let crossing_key = path_event(medium_key(medium), medium_key(boundary.destination), 0u);
}
            if !bounce && primary {
                let weight = transmission * optics.fresnel;
                let mass = max(weight.x, max(weight.y, weight.z));
                if mass > 0.0 {
                    (*reflection).mass += mass;
                    if rand_f(rng) * (*reflection).mass < mass {
                        (*reflection).origin = boundary_offset(scatter_position, boundary.face, reflected);
                        (*reflection).direction = reflected;
                        (*reflection).medium = medium;
                        (*reflection).weight = weight / mass;
                        (*reflection).collect = collect;
                        (*reflection).chain = optical_event(chain, ray, true);
@if(DEFER_OPTICAL_LIGHTING) {
                        if constants.geometry_width > 1u { (*reflection).chain = path_event(chain, crossing_key, 1u); }
}
                        (*reflection).path_length = path_length;
                    }
                }
                transmission *= 1.0 - optics.fresnel;
            } else if !primary {
                bounce = bounce || rand_f(rng) < optics.fresnel;
            }
@if(DEFER_OPTICAL_LIGHTING) {
            (*endpoint).topology = path_event((*endpoint).topology, crossing_key, u32(bounce));
            if constants.geometry_width > 1u {
                chain = path_event(chain, crossing_key, u32(bounce));
            } else { chain = optical_event(chain, ray, bounce); }
}
@if(!DEFER_OPTICAL_LIGHTING) { chain = optical_event(chain, ray, bounce); }
            if bounce {
                direction = reflected;
            } else {
                direction = optics.transmitted;
                transmission *= optics.radiance_scale;
                medium = boundary.destination;
            }
            origin = boundary_offset(scatter_position, boundary.face, direction);
            minimum = 0.0;
            follows_raster = false;
            continue;
        }
@if(!FULL_COVERAGE_TRIANGLES) {
        var alpha = 1.0;
        if !ends_at_surface {
@if(RAY_MATERIAL_FOOTPRINTS) {
            path_surface = resolve_ray_hit_filtered(ray, direction, cone);
}
@if(!(RAY_MATERIAL_FOOTPRINTS)) {
            path_surface = resolve_ray_hit_full(ray);
}
            collect = false;
            alpha = clamp(scene_hit_alpha(ray, path_surface), 0.0, 1.0);
        }
        let hit = path_surface;
        if ends_at_surface || (material.flags & MATERIAL_FLAG_DIFFUSE_BLEND) != 0u {
            var surface_radiance = vec3(0.0);
            if alpha > 0.0 {
                for (var sample = 0u; sample < 4u; sample += 1u) {
                    surface_radiance += shade_surface_path(hit, -direction, rng);
                }
            }
            if ends_at_surface { return vec4(radiance + transmission * (surface_radiance / 4.0), has_glass); }
            radiance += transmission * alpha * (surface_radiance / 4.0);
            transmission *= 1.0 - alpha;
            if all(transmission <= vec3(0.0)) { return vec4(radiance, has_glass); }
            origin = offset_thin_glass_ray(hit.world_position, hit.geometric_world_normal, direction, RAY_T_MIN);
            continue;
        }
        let weights = thin_glass_weights(-direction, hit.geometric_world_normal, hit.material.base_color, alpha, hit.material.reflectance);
        radiance += transmission * alpha * emitted_radiance(hit, -direction);
        if weights.a > 0.0 {
            let wi = reflect(direction, hit.geometric_world_normal);
            let normal = faceForward(hit.geometric_world_normal, direction, hit.geometric_world_normal);
            var surface = ResolvedGPixel(hit.world_position, normal, hit.material);
            // Smooth dielectric delta: owns reflected emission and never PSR.
            surface.material.roughness = 0.0;
            surface.material.metallic = 0.0;
            let reflected = trace_glossy_path(pixel_id, surface, length(hit.world_position - initial_origin), wi, 0.0, true, 1.0, rng);
            radiance += transmission * weights.a * reflected;
        }
        transmission *= weights.rgb;
        if all(transmission <= vec3(0.0)) { return vec4(radiance, has_glass); }
        origin = offset_thin_glass_ray(hit.world_position, hit.geometric_world_normal, direction, RAY_T_MIN);
}
    }
    // A bounded chain cannot assume unvisited panes are transparent.
    return vec4(radiance, has_glass);
}
