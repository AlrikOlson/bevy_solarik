import bevy_solarik::lommel_math::lommel_scattering;
import bevy_solarik::gaussian_math::gaussian_specular;
import bevy_solarik::gaussian_math::dielectric_ior;
import bevy_solarik::gaussian_math::dielectric_fresnel;
import bevy_pbr::render::pbr_lighting::D_GGX;
import bevy_pbr::render::pbr_lighting::V_SmithGGXCorrelated;
import bevy_pbr::render::pbr_lighting::specular_multiscatter;
import bevy_pbr::render::pbr_functions::calculate_diffuse_color;
import bevy_pbr::render::pbr_functions::calculate_F0;
import bevy_pbr::render::utils::rand_f;
import bevy_pbr::render::utils::sample_cosine_hemisphere;
import bevy_render::maths::PI;
import bevy_render::maths::orthonormalize;
import bevy_solarik::scene::sampling::sample_ggx_vndf;
import bevy_solarik::scene::sampling::ggx_vndf_pdf;
import bevy_solarik::scene::sampling::ggx_vndf_sample_invalid;
import bevy_solarik::scene::raytracing_scene_bindings::ResolvedMaterial;
import bevy_solarik::scene::raytracing_scene_bindings::MIRROR_ROUGHNESS_THRESHOLD;
import bevy_solarik::scene::coating::coating_sample;

enable wgpu_ray_query;



struct BrdfSample {
    wi: vec3<f32>,
    throughput: vec3<f32>,
    // Density of a continuous sample in inverse steradians. A mirror has no solid-angle density.
    solid_angle_pdf: f32,
    sampled_roughness: f32,
    is_delta: bool,
    // The diffuse share entered a subsurface material: `wi` is unused, and the
    // caller continues the path from the end of a walk beneath the surface.
    subsurface: bool,
}

// A surface point seen from `wo` faces `wo`. Interpolated and mapped shading
// normals can point past the viewer's horizon at grazing angles, where every
// lobe is zero: the silhouette of a normal-mapped surface is then outlined in
// black pixels. The facets such a normal stands for are hidden behind others
// that tilt towards the viewer about as far, so the normal is mirrored into
// the visible hemisphere. A normal that already faces `wo` is unchanged.
fn view_facing_normal(shading_normal: vec3<f32>, wo: vec3<f32>) -> vec3<f32> {
    let cosine = dot(shading_normal, wo);
    return shading_normal - 2.0 * min(cosine, 0.0) * wo;
}

// A black dielectric with zero interface reflectance has no scattering lobes.
// Its emitted radiance is handled separately at the hit.
fn has_zero_scattering(material: ResolvedMaterial) -> bool {
    return all(material.base_color == vec3f(0.0))
        && material.reflectance == 0.0 && material.metallic == 0.0;
}

fn has_continuous_scattering(material: ResolvedMaterial) -> bool {
    return material.lommel || material.roughness > MIRROR_ROUGHNESS_THRESHOLD || material.metallic < 1.0;
}

fn diffuse_sampling_probability(NdotV: f32, material: ResolvedMaterial) -> f32 {
    if material.lommel { return 1.0; }
    let coating = coating_sample(NdotV, material.perceptual_roughness, material.reflectance);
    // Select by the energy available to each lobe in this outgoing direction.
    // A dark coated base still needs frequent reflected-light samples.
    let luma = vec3f(0.2126, 0.7152, 0.0722);
    let diffuse = (1.0 - material.metallic) * dot(material.base_color, luma) * (1.0 - coating.x);
    let reflected = dot(specular_albedo(coating, material), luma);
    if diffuse <= 0.0 { return 0.0; }
    if reflected <= 0.0 { return 1.0; }
    return clamp(diffuse / (diffuse + reflected), 1e-6, 1.0 - 1e-6);
}

// Fraction of evenly arriving light that the specular lobe reflects towards
// the outgoing direction (the lobe's directional albedo). `coating` is the
// coating sample of that direction: its x is the albedo of the dielectric
// lobe, and its z and w scale and offset the conductor's reflectance at normal
// incidence. The conductor's albedo includes the multiple-scattering factor of
// `specular_multiscatter`.
fn specular_albedo(coating: vec4f, material: ResolvedMaterial) -> vec3f {
    let metal = (material.base_color * coating.z + coating.w) *
        (1.0 + material.base_color * (1.0 / max(coating.z + coating.w, 1e-6) - 1.0));
    return mix(vec3f(coating.x), metal, material.metallic);
}

fn evaluate_and_sample_brdf(wo: vec3f, normal: vec3f, material: ResolvedMaterial, rng: ptr<function, u32>) -> BrdfSample {
    return sample_brdf_lobes(wo, normal, material, false, rng);
}

// ReSTIR shades the diffuse primary lobe in a separate pass.
fn sample_specular_brdf(wo: vec3f, normal: vec3f, material: ResolvedMaterial, rng: ptr<function, u32>) -> BrdfSample {
    return sample_brdf_lobes(wo, normal, material, true, rng);
}

fn sample_brdf_lobes(wo: vec3f, shading_normal: vec3f, material: ResolvedMaterial, specular_only: bool, rng: ptr<function, u32>) -> BrdfSample {
    let normal = view_facing_normal(shading_normal, wo);
    let NdotV = dot(normal, wo);
    if NdotV < 0.0001 || (specular_only && material.lommel) { return BrdfSample(); }

    var diffuse_probability = 0.0;
    var diffuse_selected = false;
    if !specular_only {
        diffuse_probability = diffuse_sampling_probability(NdotV, material);
        let draw = rand_f(rng);
        diffuse_selected = draw < diffuse_probability || diffuse_probability == 1.0;
    }

    if diffuse_selected && material.subsurface {
        let weight = subsurface_entry_weight(NdotV, material) / diffuse_probability;
        return BrdfSample(vec3f(0.0), vec3f(weight), 0.0, 1.0, false, true);
    }

    var wi: vec3f;
    if diffuse_selected {
        var side = normal;
        if material.diffuse_transmission > 0.0 {
            if rand_f(rng) < material.diffuse_transmission { side = -normal; }
        }
        wi = sample_cosine_hemisphere(side, rng);
    } else if material.roughness <= MIRROR_ROUGHNESS_THRESHOLD {
        let weight = material_fresnel(material, saturate(NdotV)) / (1.0 - diffuse_probability);
        return BrdfSample(reflect(-wo, normal), weight, 0.0, 0.0, true, false);
    } else {
        let basis = orthonormalize(normal);
        let outgoing = transpose(basis) * wo;
        let incoming = sample_ggx_vndf(outgoing, material.roughness, rng);
        if ggx_vndf_sample_invalid(incoming) { return BrdfSample(); }
        wi = basis * incoming;
        if specular_only {
            let pdf = ggx_vndf_pdf(outgoing, incoming, material.roughness);
            if pdf <= 0.0 { return BrdfSample(); }
            let weight = evaluate_specular_brdf(wo, wi, normal, material) / pdf;
            return BrdfSample(wi, weight, pdf, material.roughness, false, false);
        }
    }

    let pdf = evaluate_brdf_pdf(wo, wi, normal, material);
    if pdf <= 0.0 { return BrdfSample(); }
    let weight = evaluate_brdf(wo, wi, normal, material) / pdf;
    return BrdfSample(wi, weight, pdf, select(material.roughness, 1.0, diffuse_selected), false, false);
}

// Directional evaluation returns the continuous scattering times the incident cosine.
fn evaluate_brdf(
    wo: vec3<f32>,
    wi: vec3<f32>,
    world_normal: vec3<f32>,
    material: ResolvedMaterial,
) -> vec3<f32> {
    return evaluate_diffuse_brdf(wo, wi, world_normal, material) + evaluate_specular_brdf(wo, wi, world_normal, material);
}

fn evaluate_diffuse_brdf(wo: vec3<f32>, wi: vec3<f32>, shading_normal: vec3<f32>, material: ResolvedMaterial) -> vec3<f32> {
    let world_normal = view_facing_normal(shading_normal, wo);
    let diffuse_color = calculate_diffuse_color(material.base_color, material.metallic, 0.0, 0.0) / PI;

    let NdotL = dot(world_normal, wi);
    let NdotV = dot(world_normal, wo);
    if material.lommel { return lommel_scattering(material.base_color, NdotL, NdotV); }
    // A subsurface material's diffuse light leaves from other points; see `sample_brdf_lobes`.
    if material.subsurface { return vec3(0.0); }
    if abs(NdotL) < 0.0001 || NdotV < 0.0001 { return vec3(0.0); }
    if material.metallic == 1.0 { return vec3(0.0); }
    // Normalize the reciprocal diffuse lobe by its hemispherical escape probability.
    let entry = coating_sample(abs(NdotL), material.perceptual_roughness, material.reflectance);
    let exit = coating_sample(NdotV, material.perceptual_roughness, material.reflectance);
    var layering = (1.0 - entry.x) * (1.0 - exit.x) / max(1.0 - exit.y, 1e-6);

    if material.gaussian_weight > 0.0 {
        let ior = dielectric_ior(material.reflectance);
        let transmission = (1.0-dielectric_fresnel(abs(NdotL),ior))*(1.0-dielectric_fresnel(NdotV,ior));
        layering = mix(layering, transmission, material.gaussian_weight);
    }
    let side_weight = select(1.0 - material.diffuse_transmission, material.diffuse_transmission, NdotL < 0.0);
    return diffuse_color * layering * abs(NdotL) * side_weight;
}

fn evaluate_specular_brdf(wo: vec3<f32>, wi: vec3<f32>, shading_normal: vec3<f32>, material: ResolvedMaterial) -> vec3<f32> {
    if material.lommel || material.roughness <= MIRROR_ROUGHNESS_THRESHOLD { return vec3(0.0); }
    let world_normal = view_facing_normal(shading_normal, wo);
    if dot(world_normal, wi) < 0.0001 { return vec3(0.0); }
    let H = normalize(wi + wo);
    let NdotL = dot(world_normal, wi);
    let NdotH = dot(world_normal, H);
    let LdotH = dot(wi, H);
    let NdotV = dot(world_normal, wo);
    if NdotL < 0.0001 || NdotH < 0.0001 || LdotH < 0.0001 || NdotV < 0.0001 { return vec3(0.0); }

    let D = D_GGX(material.roughness, NdotH);
    let Vs = V_SmithGGXCorrelated(material.roughness, NdotV, NdotL);
    let F_ab = coating_sample(NdotV, material.perceptual_roughness, material.reflectance).zw;
    let dielectric_F0 = calculate_F0(material.base_color, 0.0, vec3(material.reflectance));
    let physical = dielectric_fresnel(LdotH, dielectric_ior(material.reflectance));
    let dielectric = specular_multiscatter(D, Vs, vec3f(physical), dielectric_F0, F_ab, 1.0);
    let metal = specular_multiscatter(D, Vs, fresnel(material.base_color, LdotH), material.base_color, F_ab, 1.0);
    let ggx = mix(dielectric, metal, material.metallic) * NdotL;
    if material.gaussian_weight <= 0.0 { return ggx; }
    let gaussian = gaussian_specular(material.roughness, dielectric_ior(material.reflectance), NdotV, NdotL, NdotH, LdotH);
    return mix(ggx, vec3(gaussian), material.gaussian_weight);
}

fn material_fresnel(material: ResolvedMaterial, cosine: f32) -> vec3f {
    let dielectric = dielectric_fresnel(cosine, dielectric_ior(material.reflectance));
    return mix(vec3f(dielectric), fresnel(material.base_color, cosine), material.metallic);
}

fn fresnel(f0: vec3<f32>, LdotH: f32) -> vec3<f32> {
    // A normalized dot product can exceed one by an ulp on the GPU.
    let grazing = 1.0 - saturate(LdotH);
    let square = grazing * grazing;
    return f0 + (1.0 - f0) * square * square * grazing;
}

// Solid-angle PDF shared by continuation sampling and light-sample MIS.
fn evaluate_brdf_pdf(wo: vec3<f32>, wi: vec3<f32>, shading_normal: vec3<f32>, material: ResolvedMaterial) -> f32 {
    let world_normal = view_facing_normal(shading_normal, wo);
    let NdotV = dot(world_normal, wo);
    if NdotV < 0.0001 { return 0.0; }
    let NdotL = dot(world_normal, wi);
    let diffuse_weight = diffuse_sampling_probability(NdotV, material);
    let side_weight = select(1.0 - material.diffuse_transmission, material.diffuse_transmission, NdotL < 0.0);
    // A subsurface walk never leaves from the entry point, so it adds no density here.
    let diffuse_pdf = select(diffuse_weight * side_weight * abs(NdotL) / PI, 0.0, material.subsurface);
    // GGX has support only on the reflection hemisphere.
    if diffuse_weight == 1.0 { return diffuse_pdf; }
    return diffuse_pdf + (1.0 - diffuse_weight) * specular_brdf_pdf(wo, wi, world_normal, material.roughness);
}

// Share of the light arriving from `wo` that passes the coating into a
// subsurface material. The walk supplies the colour, so this is the diffuse
// layering's view-side factor without it. Cycles subtracts the same specular
// albedo before its walk.
fn subsurface_entry_weight(NdotV: f32, material: ResolvedMaterial) -> f32 {
    let coating = coating_sample(NdotV, material.perceptual_roughness, material.reflectance);
    return (1.0 - coating.x) * (1.0 - material.metallic);
}

// Radiance leaving a subsurface material's exit point towards `wi`, per unit
// of light that reached the exit, times the cosine. The coating transmits
// 1 − E(cos θ) and the division by 1 − E_avg makes the lobe integrate to 1, as
// Cycles' Lambertian exit does. With E = 0 this is cos θ / π.
fn evaluate_subsurface_exit(wi: vec3f, normal: vec3f, material: ResolvedMaterial) -> f32 {
    let NdotL = dot(normal, wi);
    if NdotL < 0.0001 { return 0.0; }
    let coating = coating_sample(NdotL, material.perceptual_roughness, material.reflectance);
    return (1.0 - coating.x) / max(1.0 - coating.y, 1e-6) * NdotL / PI;
}

// Density of `sample_subsurface_exit` per steradian.
fn subsurface_exit_pdf(wi: vec3f, normal: vec3f) -> f32 {
    return max(dot(normal, wi), 0.0) / PI;
}

// Cosine-distributed continuation from a subsurface exit point.
fn sample_subsurface_exit(normal: vec3f, material: ResolvedMaterial, rng: ptr<function, u32>) -> BrdfSample {
    let wi = sample_cosine_hemisphere(normal, rng);
    let pdf = dot(normal, wi) / PI;
    let exit = evaluate_subsurface_exit(wi, normal, material);
    if exit <= 0.0 { return BrdfSample(); }
    return BrdfSample(wi, vec3f(exit / pdf), pdf, 1.0, false, false);
}

// Conditional density when only the reflection lobe has a continuation ray.
// The caller supplies a shading normal facing the outgoing direction.
fn specular_brdf_pdf(wo: vec3f, wi: vec3f, normal: vec3f, roughness: f32) -> f32 {
    if roughness <= MIRROR_ROUGHNESS_THRESHOLD || dot(normal, wo) < 0.0001 || dot(normal, wi) <= 0.0 { return 0.0; }
    let to_tangent = transpose(orthonormalize(normal));
    return ggx_vndf_pdf(to_tangent * wo, to_tangent * wi, roughness);
}
