//! Direct source radiance per unit of extinction in a finite medium.
import package::volumetric_fog::transmission::unit_box_interval;
import package::render::mesh_view_bindings::{lights, clustered_lights, view,
    atmosphere, atmosphere_transmittance_texture, atmosphere_transmittance_sampler};
import package::render::mesh_view_types::{DIRECTIONAL_LIGHT_FLAGS_VOLUMETRIC_BIT,
    DIRECTIONAL_LIGHT_FLAGS_SHADOWS_ENABLED_BIT, POINT_LIGHT_FLAGS_VOLUMETRIC_BIT,
    POINT_LIGHT_FLAGS_SHADOWS_ENABLED_BIT, POINT_LIGHT_FLAGS_SPOT_LIGHT_BIT,
    POINT_LIGHT_FLAGS_SPOT_LIGHT_Y_NEGATIVE};
import package::render::shadows::{get_cascade_index, world_to_directional_light_local,
    fetch_spot_shadow, fetch_point_shadow};
import package::render::shadow_sampling::sample_shadow_map_hardware;
import package::render::clustered_forward as clustering;
import package::render::pbr_lighting::getDistanceAttenuation;
import package::atmosphere::{
    functions::{calculate_visible_sun_ratio, clamp_to_surface},
    bruneton_functions::transmittance_lut_r_mu_to_uv,
};

struct VolumetricFog {
    clip_from_local: mat4x4<f32>,
    uvw_from_world: mat4x4<f32>,
    world_from_uvw: mat4x4<f32>,
    fog_color: vec3<f32>,
    light_tint: vec3<f32>,
    ambient_color: vec3<f32>,
    ambient_intensity: f32,
    step_count: u32,
    grid_side: u32,
    absorption: f32,
    scattering: f32,
    density_factor: f32,
    filter_mode: u32,
    density_texture_offset: vec3<f32>,
    scattering_asymmetry: f32,
    light_intensity: f32,
    jitter_strength: f32,
}

@group(1) @binding(0) var<uniform> volumetric_fog: VolumetricFog;

@if(DENSITY_TEXTURE) {
@group(1) @binding(2) var density_texture: texture_3d<f32>;
@group(1) @binding(3) var density_sampler: sampler;
}

@if(FOG_INJECTION)
@group(2) @binding(3) var active_lights: texture_2d<u32>;

const INV_4PI: f32 = 0.07957747154594767;

fn density_at(uvw: vec3f) -> f32 {
    @if(DENSITY_TEXTURE) {
        return volumetric_fog.density_factor * max(0.0, textureSampleLevel(density_texture,
            density_sampler, uvw + volumetric_fog.density_texture_offset, 0.0).r);
    }
    @else { return volumetric_fog.density_factor; }
}

fn albedo() -> vec3f {
    return volumetric_fog.fog_color * (volumetric_fog.scattering /
        (volumetric_fog.absorption + volumetric_fog.scattering));
}

fn phase(cos_theta: f32) -> f32 {
    let g = clamp(volumetric_fog.scattering_asymmetry, -0.999, 0.999);
    let denom = max(1e-6, 1.0 + g * g - 2.0 * g * clamp(cos_theta, -1.0, 1.0));
    return INV_4PI * (1.0 - g * g) / (denom * sqrt(denom));
}

fn shadow_transmission(uvw: vec3f, to_light: vec3f, limit: f32) -> f32 {
    let d = (volumetric_fog.uvw_from_world * vec4f(to_light, 0.0)).xyz;
    let metres = max(0.0, unit_box_interval(uvw, d, limit).y);
    var density = volumetric_fog.density_factor;
    @if(DENSITY_TEXTURE) {
        // Midpoints integrate a bounded light segment, including when the lamp is inside.
        const STEPS = 12u;
        var sum = 0.0;
        for (var i = 0u; i < STEPS; i++) {
            sum += density_at(uvw + ((f32(i) + 0.5) / f32(STEPS)) * metres * d);
        }
        density = sum / f32(STEPS);
    }
    return exp(-metres * density * (volumetric_fog.absorption + volumetric_fog.scattering));
}

struct Source {
    toward_eye: vec3f,
    angular_mean: vec3f,
}

fn direct_source(uvw: vec3f, P: vec3f, eye_ray: vec3f, view_z: f32, frag_xy: vec2f, in_frustum: bool) -> Source {
    var source: Source;
    for (var i = 0u; i < lights.n_directional_lights; i++) {
        let light = &lights.directional_lights[i];
        if (((*light).flags & DIRECTIONAL_LIGHT_FLAGS_VOLUMETRIC_BIT) == 0u) { continue; }
        let L = (*light).direction_to_light.xyz;
        var visibility = 1.0;
        if (((*light).flags & DIRECTIONAL_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u) {
            let cascade = get_cascade_index(i, view_z);
            if cascade < (*light).num_cascades {
                let local = world_to_directional_light_local(i, cascade,
                    vec4f(P + (*light).shadow_depth_bias * L, 1.0));
                if local.w != 0.0 {
                    visibility = sample_shadow_map_hardware(local.xy, local.z,
                        i32((*light).depth_texture_base_index + cascade));
                }
            }
        }
        if visibility > 0.0 {
            var energy = (*light).color.rgb * visibility * shadow_transmission(uvw, L, 3.4e38);
            @if(ATMOSPHERE) {
                let at = clamp_to_surface(atmosphere, (atmosphere.world_to_atmosphere * vec4f(P, 1.0)).xyz);
                let r = length(at);
                let mu = dot(L, at / r);
                let uv = transmittance_lut_r_mu_to_uv(atmosphere, r, mu);
                energy *= textureSampleLevel(atmosphere_transmittance_texture,
                    atmosphere_transmittance_sampler, uv, 0.0).rgb *
                    calculate_visible_sun_ratio(atmosphere, r, mu, (*light).sun_disk_angular_size);
            }
            source.toward_eye += energy * phase(dot(L, eye_ray));
            source.angular_mean += energy * INV_4PI;
        }
    }

    var first = 0u;
    var end = 0u;
    var clustered = true;
    @if(FOG_INJECTION) {
        let count = textureLoad(active_lights, vec2i(0), 0).r;
        clustered = in_frustum && count > 8u;
        end = count;
    }
    if clustered {
        let cluster = clustering::view_fragment_cluster_index(frag_xy, min(-1e-5, view_z),
            view.clip_from_view[3].w == 1.0);
        let ranges = clustering::unpack_clusterable_object_index_ranges(cluster);
        first = ranges.first_point_light_index_offset;
        end = ranges.first_rect_light_index_offset;
    }
    for (var i = first; i < end; i++) {
        var id = 0u;
        if clustered { id = clustering::get_clusterable_object_id(i); }
        @if(FOG_INJECTION) {
            if !clustered {
                let w = textureDimensions(active_lights, 0).x;
                id = textureLoad(active_lights, vec2i(vec2u((i + 1u) % w, (i + 1u) / w)), 0).r;
            }
        }
        let light = &clustered_lights.data[id];
        if (((*light).flags & POINT_LIGHT_FLAGS_VOLUMETRIC_BIT) == 0u) { continue; }
        let delta = (*light).position_radius.xyz - P;
        let distance_sq = dot(delta, delta);
        let distance = sqrt(max(distance_sq, 1e-12));
        let L = delta / distance;
        var visibility = getDistanceAttenuation(distance_sq, (*light).color_inverse_square_range.w);
        let shadowed = ((*light).flags & POINT_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u;
        if (((*light).flags & POINT_LIGHT_FLAGS_SPOT_LIGHT_BIT) != 0u) {
            let data = (*light).light_custom_data;
            var direction = vec3f(data.x, sqrt(max(0.0, 1.0 - dot(data.xy, data.xy))), data.y);
            if (((*light).flags & POINT_LIGHT_FLAGS_SPOT_LIGHT_Y_NEGATIVE) != 0u) { direction.y = -direction.y; }
            let cone = saturate(dot(-direction, L) * data.z + data.w);
            visibility *= cone * cone;
            if visibility > 0.0 && shadowed {
                visibility *= fetch_spot_shadow(id, vec4f(P, 1.0), vec3f(0.0), (*light).shadow_map_near_z, frag_xy);
            }
        } else if visibility > 0.0 && shadowed {
            visibility *= fetch_point_shadow(id, vec4f(P, 1.0), vec3f(0.0), frag_xy);
        }
        if visibility > 0.0 {
            let energy = (*light).color_inverse_square_range.rgb * visibility * shadow_transmission(uvw, L, distance);
            source.toward_eye += energy * phase(dot(L, eye_ray));
            source.angular_mean += energy * INV_4PI;
        }
    }
    let scale = albedo() * volumetric_fog.light_tint * volumetric_fog.light_intensity * view.exposure;
    source.toward_eye *= scale;
    source.angular_mean *= scale;
    return source;
}
