// Light carried beneath subsurface materials at camera pixels. The G-buffer
// marks these pixels (bit 30). The direct and indirect lighting passes add
// only their coating (specular) light, because `evaluate_diffuse_brdf` is zero
// for them. Two entry points add the light that enters the surface, scatters
// inside the mesh and leaves at another point.
//
// `subsurface_light` runs before the opaque denoiser. It writes one estimate per
// pixel and frame to `subsurface_samples`:
// 1. One random walk (`scene::subsurface`, the same walk as the reference path
//    tracer) from the pixel's surface to an exit point.
// 2. Direct light at the exit point: 8 light candidates resampled by their
//    unshadowed contribution, then one shadow ray for the selected light.
// 3. Indirect light at the exit point: one cosine-distributed ray. Its hit point
//    supplies the cached reflected light of the world cache, as for diffuse
//    indirect light. Emitters seen by this ray add nothing, because step 2
//    owns them.
// The estimate is stored divided by the pixel's base colour, so that the
// filter in step 4 does not blur colour texture.
//
// `subsurface_resolve` runs after the opaque denoiser, which therefore never
// widens the scattering profile. With denoising on, it:
// 4. averages the estimates of neighbouring pixels within a fraction of the
//    material's shortest mean free path (at most 6 pixels). A pixel without
//    history uses 6 pixels, and the radius returns to that fraction over 4 frames,
// 5. blends that average with the reprojected history of earlier frames,
// then multiplies by the base colour and adds the result to the HDR target.
// The history has no luminance test: in the tail of a scattering profile most
// walks carry no light and a few carry much, and a test that drops the history
// after a bright estimate keeps that estimate and raises the mean. Lighting
// changes are known instead from the scene's history events and, after a light
// or bounded geometry change, from the measured confidence of each 3 x 3 pixel
// block (history_confidence.wesl).
// With denoising off it adds this frame's estimate unchanged.
import bevy_solarik::realtime::history_confidence::{HISTORY_CONFIDENCE, history_confidence};
import bevy_solarik::realtime::realtime_bindings::light_confidence;
import bevy_pbr::deferred::types::unpack_24bit_normal;
import bevy_pbr::render::utils::{rand_f, rand_range_u};
import bevy_render::maths::PI;
import bevy_render::utils::octahedral_decode;
import bevy_solarik::realtime::analytic_direct::{analytic_light_count, sample_analytic_lights};
import bevy_solarik::realtime::camera_visibility::raster_hidden;
import bevy_solarik::realtime::direct_receiver::{DirectReceiver, light_target};
import bevy_solarik::realtime::gbuffer_utils::{gpixel_resolve, camera_outgoing, mirror_pixel, reconstruct_world_position};
import bevy_solarik::realtime::presample_light_tiles::{resolved_light_proposal, light_tile_count};
import bevy_solarik::realtime::realtime_bindings::{view, previous_view, view_output, gbuffer, depth_buffer, motion_vectors,
    attachment_pixel, constants, sky_changed, subsurface_samples, previous_subsurface_history, subsurface_history};
import bevy_solarik::realtime::world_cache_query::{query_two_sided_world_cache_with_support, WORLD_CACHE_CELL_LIFETIME};
import bevy_solarik::scene::brdf::{view_facing_normal, subsurface_entry_weight, evaluate_subsurface_exit, sample_subsurface_exit};
import bevy_solarik::scene::raytracing_scene_bindings::{tlas, materials, material_ids, MATERIAL_FLAG_SUBSURFACE,
    ResolvedMaterial, resolve_triangle_data_full, resolve_ray_hit_full, trace_ray, sample_sky, RAY_T_MIN,
    ray_max_distance, scene_has_subsurface};
import bevy_solarik::scene::sampling::{calculate_resolved_light_contribution, trace_light_transmission, LightContribution};
import bevy_solarik::scene::sky_light::sky_light_share;
import bevy_solarik::scene::scene_hit::scene_hit_is_miss;
import bevy_solarik::scene::subsurface::{subsurface_walk, max_component};
import bevy_solarik::subsurface_gbuffer::subsurface_gpixel;

enable wgpu_ray_query;

// Light candidates resampled at each exit point before its one shadow ray.
const EXIT_LIGHT_CANDIDATES = 8u;
// The entry search accepts subsurface triangles within this distance of the
// raster depth: 0.5% of the camera distance plus 2 mm. It covers raster
// reconstruction error and a ray geometry that lags the raster pose by one frame.
const ENTRY_WINDOW_FRACTION = 0.005;
const ENTRY_WINDOW_METRES = 0.002;

// Bits of `constants.reset` set for these passes (subsurface_history.rs).
const SUBSURFACE_FILTERED = 0x100u;
const SUBSURFACE_HISTORY = 0x200u;
const SUBSURFACE_LIGHTING_CHANGED = 0x400u;

// Spatial filter radius as a fraction of the material's shortest mean free
// path. A history with fewer than SETTLED_FRAMES frames uses the larger
// radius; a settled history uses the smaller one, which widens the scattering
// profile by much less than the profile's own width.
const NEW_FILTER_RADIUS = 1.0;
const SETTLED_FILTER_RADIUS = 0.25;
const SETTLED_FRAMES = 4.0;
const MAX_FILTER_PIXELS = 6.0;
const FILTER_TAPS = 12u;
// Neighbours whose normal differs by more than acos(0.8) = 37 degrees are skipped.
const FILTER_MIN_NORMAL_COSINE = 0.8;
// The history holds at most this many frames. A static view therefore
// averages its estimates with weights that fall by a factor 31/32 per frame.
const MAX_HISTORY_FRAMES = 32.0;
// In a frame with a scene history event (a light, object, material or sky
// change), the history holds at most this many frames, so the subsurface light
// follows the change within 8 frames. A longer history lowers the noise of one
// walk per pixel but lags a light that keeps moving: in the studio replay a
// 32 frame history scaled by the measured confidence raised the face's error
// averaged over frames 10 to 79 from 23% to 75% of its mean luminance.
const CHANGED_HISTORY_FRAMES = 8.0;
// Reprojected history is kept while its normal is within acos(0.9) = 26 degrees.
const HISTORY_MIN_NORMAL_COSINE = 0.9;

// Independent of the seeds of the other lighting passes, which use
// pixel index + frame index directly.
fn subsurface_seed(pixel_index: u32, frame: u32) -> u32 {
    var h = (pixel_index * 0x9e3779b9u) ^ (frame * 0x85ebca6bu + 0x27d4eb2fu);
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    return h;
}

// The pixel shows a subsurface material in this frame: the same test as
// `ResolvedMaterial.subsurface` in `gpixel_resolve`.
fn subsurface_pixel(pixel: vec2u) -> bool {
    let depth = textureLoad(depth_buffer, attachment_pixel(pixel), 0);
    if depth == 0.0 || raster_hidden(pixel, constants.reset) { return false; }
    let packed = textureLoad(gbuffer, attachment_pixel(pixel), 0);
    return subsurface_gpixel(packed) && !mirror_pixel(packed) && scene_has_subsurface();
}

struct SubsurfaceEntry {
    found: bool,
    slot: u32,
    primitive: u32,
    barycentrics: vec2f,
}

// The G-buffer holds no instance identity. A ray from the near plane through
// the pixel finds the nearest subsurface triangle around the raster depth.
fn find_entry(pixel: vec2u, point: vec3f) -> SubsurfaceEntry {
    let near = reconstruct_world_position(pixel, 1.0, view.main_pass_viewport.zw, view.world_from_clip);
    let offset = point - near;
    let distance = length(offset);
    if distance <= 0.0 { return SubsurfaceEntry(false, 0u, 0u, vec2f(0.0)); }
    let window = distance * ENTRY_WINDOW_FRACTION + ENTRY_WINDOW_METRES;
    var query: ray_query;
    rayQueryInitialize(&query, tlas, RayDesc(RAY_FLAG_FORCE_NO_OPAQUE, 1u, max(distance - window, 0.0),
        distance + window, near, offset / distance));
    while rayQueryProceed(&query) {
        let candidate = rayQueryGetCandidateIntersection(&query);
        if candidate.kind == RAY_QUERY_INTERSECTION_TRIANGLE
            && (materials[material_ids[candidate.instance_custom_data]].flags & MATERIAL_FLAG_SUBSURFACE) != 0u {
            rayQueryConfirmIntersection(&query);
        }
    }
    let hit = rayQueryGetCommittedIntersection(&query);
    return SubsurfaceEntry(hit.kind == RAY_QUERY_INTERSECTION_TRIANGLE, hit.instance_custom_data,
        hit.primitive_index, hit.barycentrics);
}

// Direct light leaving through the exit lobe, per unit of light that reached
// the exit point.
fn exit_direct_light(position: vec3f, normal: vec3f, geometric_normal: vec3f, material: ResolvedMaterial,
        first_proposal: u32, rng: ptr<function, u32>) -> vec3f {
    // A white Lambertian receiver: cos θ / π is the exit lobe without the coating.
    let receiver = DirectReceiver(position, normal, normal, vec3f(1.0), vec3f(0.0), 0.0, 0.0);
    var endpoint: vec4f;
    var wi: vec3f;
    var energy: vec3f;
    // The light tiles hold the analytic lights too, and where the sky image is
    // sampled as a light they hold its directions: one resampled proposal
    // then covers both.
    let count = analytic_light_count();
    if count != 0u && sky_light_share() == 0.0 {
        let sample = sample_analytic_lights(receiver, count, rng);
        endpoint = sample.endpoint;
        wi = sample.wi;
        energy = sample.energy;
    } else {
        if light_tile_count() == 0u { return vec3f(0.0); }
        var total = 0.0;
        var selected_importance = 0.0;
        var selected: LightContribution;
        for (var i = 0u; i < EXIT_LIGHT_CANDIDATES; i++) {
            let proposal = resolved_light_proposal(first_proposal + rand_range_u(1024u, rng));
            let light = calculate_resolved_light_contribution(proposal, position, normal);
            let importance = light_target(receiver, light.radiance, light.wi) * light.inverse_pdf;
            if importance > 0.0 {
                total += importance;
                if selected_importance == 0.0 || rand_f(rng) * total < importance {
                    selected = light;
                    endpoint = proposal.world_position;
                    selected_importance = importance;
                }
            }
        }
        if selected_importance == 0.0 { return vec3f(0.0); }
        wi = selected.wi;
        energy = selected.radiance * selected.inverse_pdf
            * (total / (f32(EXIT_LIGHT_CANDIDATES) * selected_importance));
    }
    let lobe = evaluate_subsurface_exit(wi, normal, material);
    if lobe <= 0.0 || all(energy <= vec3f(0.0)) { return vec3f(0.0); }
    let side = select(-1.0, 1.0, dot(geometric_normal, wi) >= 0.0);
    let visibility = trace_light_transmission(position + side * RAY_T_MIN * geometric_normal, endpoint);
    return energy * visibility.rgb * lobe;
}

// Reflected light arriving at the exit point, per unit of light that reached it.
fn exit_indirect_light(position: vec3f, normal: vec3f, geometric_normal: vec3f, material: ResolvedMaterial,
        rng: ptr<function, u32>) -> vec3f {
    let sample = sample_subsurface_exit(normal, material, rng);
    if all(sample.throughput <= vec3f(0.0)) || dot(sample.wi, geometric_normal) <= 0.0 { return vec3f(0.0); }
    let ray = trace_ray(position + geometric_normal * RAY_T_MIN, sample.wi, RAY_T_MIN, ray_max_distance(), RAY_FLAG_NONE);
    if scene_hit_is_miss(ray) {
        // Where the sky image is sampled as a light, `exit_direct_light` owns
        // its light, as it owns an emitting mesh.
        if sky_light_share() > 0.0 { return vec3f(0.0); }
        return sample.throughput * sample_sky(sample.wi);
    }
    let hit = resolve_ray_hit_full(ray);
    if any(hit.material.emissive != vec3f(0.0)) { return vec3f(0.0); }
    let cached = query_two_sided_world_cache_with_support(hit.world_position, hit.geometric_world_normal,
        hit.material.diffuse_transmission, view.world_position, ray.t, WORLD_CACHE_CELL_LIFETIME, rng);
    if cached.w < 0.0 { return vec3f(0.0); }
    return sample.throughput * cached.rgb * hit.material.base_color / PI;
}

// Light per unit of base colour. A channel whose base colour is zero carries no light.
fn demodulate(light: vec3f, base_color: vec3f) -> vec3f {
    return select(vec3f(0.0), light / base_color, base_color > vec3f(1e-4));
}

@compute @workgroup_size(8, 8, 1)
fn subsurface_light(@builtin(global_invocation_id) id: vec3u, @builtin(workgroup_id) group: vec3u) {
    let pixel = id.xy;
    if any(pixel >= vec2u(view.main_pass_viewport.zw)) || !subsurface_pixel(pixel) { return; }
    let depth = textureLoad(depth_buffer, attachment_pixel(pixel), 0);
    let packed = textureLoad(gbuffer, attachment_pixel(pixel), 0);
    let surface = gpixel_resolve(packed, depth, pixel, view.main_pass_viewport.zw, view.world_from_clip);

    var rng = subsurface_seed(pixel.x + pixel.y * u32(view.main_pass_viewport.z), constants.frame_index);
    var tile_rng = (group.x * 5782582u + group.y) ^ (constants.frame_index * 0x9e3779b9u);
    let first_proposal = rand_range_u(max(light_tile_count(), 1u), &tile_rng) * 1024u;

    let wo = camera_outgoing(surface.world_position, view.view_from_world, view.clip_from_view);
    let normal = view_facing_normal(surface.world_normal, wo);
    let entry_weight = subsurface_entry_weight(dot(normal, wo), surface.material);
    // Every subsurface pixel writes an estimate, so the resolve pass never reads an older one.
    var estimate = vec3f(0.0);
    var shortest_free_path = 0.0;
    if entry_weight > 0.0 {
        var carried: vec3f;
        var exit_position = surface.world_position;
        var exit_normal = normal;
        var exit_geometric_normal = normal;
        var exit_material = surface.material;
        let entry = find_entry(pixel, surface.world_position);
        if entry.found {
            let b = entry.barycentrics;
            let triangle = resolve_triangle_data_full(entry.slot, entry.primitive, vec3f(1.0 - b.x - b.y, b));
            let facing = faceForward(triangle.triangle_world_normal, -wo, triangle.triangle_world_normal);
            let walk = subsurface_walk(entry.slot, entry.primitive, triangle.world_position, normal, facing, wo,
                surface.material, &rng);
            carried = entry_weight * walk.throughput;
            exit_position = walk.surface.world_position;
            exit_normal = walk.surface.world_normal;
            exit_geometric_normal = walk.surface.geometric_world_normal;
            exit_material = walk.surface.material;
            shortest_free_path = 1.0 / max_component(materials[material_ids[entry.slot]].medium.xyz);
        } else {
            // The ray geometry does not hold this surface yet: shade it as a
            // diffuse surface whose albedo is its multiple-scattering colour.
            carried = entry_weight * surface.material.base_color;
        }
        if any(carried > vec3f(0.0)) {
            let light = exit_direct_light(exit_position, exit_normal, exit_geometric_normal, exit_material,
                first_proposal, &rng)
                + exit_indirect_light(exit_position, exit_normal, exit_geometric_normal, exit_material, &rng);
            // Exposed units, as in the HDR target, keep demodulated values within half-float range.
            estimate = demodulate(carried * light * view.exposure, surface.material.base_color);
        }
    }
    textureStore(subsurface_samples, pixel, vec4f(estimate, shortest_free_path));
}

fn packed_normal(word: u32) -> vec3f {
    return octahedral_decode(unpack_24bit_normal(word));
}

// Steps 4 and 5: the filtered, accumulated estimate of this pixel, which is
// also written as this frame's history.
fn accumulate(pixel: vec2u, depth: f32, position: vec3f, normal: vec3f, wo: vec3f, center: vec4f) -> vec3f {
    let size = view.main_pass_viewport.zw;
    let pixel_span = max(1e-9, 2.0 * abs((view.clip_from_world * vec4f(position, 1.0)).w)
        / (abs(view.clip_from_view[1][1]) * size.y));
    let plane_tolerance = max(0.001 * distance(view.world_position, position), pixel_span);

    // Step 5 first: the kept history length selects the filter radius.
    var history = vec4f(0.0);
    if (constants.reset & SUBSURFACE_HISTORY) != 0u {
        let motion = textureLoad(motion_vectors, attachment_pixel(pixel), 0).xy;
        let q = vec2i(round(vec2f(pixel) - size * motion));
        if all(q >= vec2i(0)) && all(q < vec2i(size)) {
            let saved = textureLoad(previous_subsurface_history, vec2u(q), 0);
            let colour_count = vec4f(unpack2x16float(saved.x), unpack2x16float(saved.y));
            if colour_count.w >= 1.0 && saved.z != 0u {
                let old_point = reconstruct_world_position(vec2u(q), bitcast<f32>(saved.z), size,
                    previous_view.world_from_clip);
                let lateral = 3.0 * pixel_span / max(abs(dot(wo, normal)), 0.1);
                if abs(dot(old_point - position, normal)) <= plane_tolerance
                    && length(old_point - position) <= lateral
                    && dot(packed_normal(saved.w), normal) >= HISTORY_MIN_NORMAL_COSINE {
                    history = colour_count;
                }
            }
        }
    }

    let changed = (constants.reset & SUBSURFACE_LIGHTING_CHANGED) != 0u || sky_changed();
    var longest = select(MAX_HISTORY_FRAMES, CHANGED_HISTORY_FRAMES, changed);
    // In the frames around a light or bounded geometry change the history
    // length also scales with the measured confidence of this pixel: 1 frame
    // at confidence 0, the full length at confidence 1.
    if (constants.reset & HISTORY_CONFIDENCE) != 0u && !sky_changed() {
        longest = 1.0 + (longest - 1.0) * history_confidence(light_confidence, pixel);
    }
    // Frames of history this frame keeps.
    let kept = min(history.w, longest - 1.0);

    // Step 4: a disc of FILTER_TAPS neighbours, rotated randomly each frame.
    // Without kept history the disc starts at MAX_FILTER_PIXELS and shrinks
    // linearly to the profile-limited radius over SETTLED_FRAMES frames: a reset
    // frame trades a wider profile for less noise, as the opaque denoiser does.
    let fraction = select(SETTLED_FILTER_RADIUS, NEW_FILTER_RADIUS, kept < SETTLED_FRAMES);
    let unsettled = MAX_FILTER_PIXELS * max(0.0, 1.0 - kept / SETTLED_FRAMES);
    let radius = min(max(fraction * center.a / pixel_span, unsettled), MAX_FILTER_PIXELS);
    let world_radius = radius * pixel_span;
    var sum = center.rgb;
    var total = 1.0;
    if radius >= 1.0 {
        var rng = subsurface_seed(pixel.x + pixel.y * u32(size.x), constants.frame_index ^ 0x5bd1e995u);
        let phase = 6.2831853 * rand_f(&rng);
        for (var i = 0u; i < FILTER_TAPS; i++) {
            let r2 = (f32(i) + 0.5) / f32(FILTER_TAPS);
            let angle = phase + f32(i) * 2.3999632;
            let q = vec2i(round(vec2f(pixel) + radius * sqrt(r2) * vec2f(cos(angle), sin(angle))));
            if any(q < vec2i(0)) || any(q >= vec2i(size)) || all(q == vec2i(pixel)) { continue; }
            if !subsurface_pixel(vec2u(q)) { continue; }
            let point = reconstruct_world_position(vec2u(q), textureLoad(depth_buffer, attachment_pixel(vec2u(q)), 0),
                size, view.world_from_clip);
            if distance(point, position) > 2.0 * world_radius + plane_tolerance
                || dot(packed_normal(textureLoad(gbuffer, attachment_pixel(vec2u(q)), 0).a), normal)
                    < FILTER_MIN_NORMAL_COSINE { continue; }
            let weight = 1.0 - 0.75 * r2;
            sum += weight * textureLoad(subsurface_samples, vec2u(q)).rgb;
            total += weight;
        }
    }
    var colour = sum / total;

    let count = 1.0 + kept;
    colour = mix(colour, history.rgb, 1.0 - 1.0 / count);
    textureStore(subsurface_history, pixel, vec4u(pack2x16float(colour.rg), pack2x16float(vec2f(colour.b, count)),
        bitcast<u32>(depth), textureLoad(gbuffer, attachment_pixel(pixel), 0).a));
    return colour;
}

@compute @workgroup_size(8, 8, 1)
fn subsurface_resolve(@builtin(global_invocation_id) id: vec3u) {
    let pixel = id.xy;
    if any(pixel >= vec2u(view.main_pass_viewport.zw)) { return; }
    let filtered = (constants.reset & SUBSURFACE_FILTERED) != 0u;
    if !subsurface_pixel(pixel) {
        // Clears this pixel's history, so that a later frame never reprojects an older one.
        if filtered { textureStore(subsurface_history, pixel, vec4u(0u)); }
        return;
    }
    let depth = textureLoad(depth_buffer, attachment_pixel(pixel), 0);
    let surface = gpixel_resolve(textureLoad(gbuffer, attachment_pixel(pixel), 0), depth, pixel,
        view.main_pass_viewport.zw, view.world_from_clip);
    let center = textureLoad(subsurface_samples, pixel);
    var light = center.rgb;
    if filtered {
        let wo = camera_outgoing(surface.world_position, view.view_from_world, view.clip_from_view);
        // The stored and neighbouring G-buffer normals are compared with the
        // unflipped normal; the plane tests do not depend on its sign.
        light = accumulate(pixel, depth, surface.world_position, surface.world_normal, wo, center);
    }
    let output_pixel = attachment_pixel(pixel);
    let previous = textureLoad(view_output, output_pixel);
    textureStore(view_output, output_pixel, vec4f(previous.rgb + light * surface.material.base_color, previous.a));
}
