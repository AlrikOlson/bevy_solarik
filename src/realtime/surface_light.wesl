// Light that the opaque surface at each camera pixel reflects towards the
// camera, as the lighting passes store it.
//
// The direct, indirect and specular passes estimate two parts per pixel:
//   diffuse:  the light the diffuse lobe reflects, divided by the surface's
//             diffuse factor;
//   specular: the light the specular lobe reflects, divided by the surface's
//             specular factor.
// `light_factors` gives both factors. Dividing a lighting estimate by a factor
// that holds the surface's colour is called demodulation. Two pixels of one
// surface whose base colour texels differ then estimate the same two
// quantities, so the shading map copies the estimates from one such pixel to
// another and the opaque denoiser (opaque_filter.wesl) averages them over
// such pixels. `compose` (compose.wesl) multiplies each pixel's estimates by
// the factors of its own surface and adds the surface's emission.
//
// The texture `surface_light` holds both parts at view-local pixels, in exposed
// units (scene values times `view.exposure`), as six 16-bit floats in three
// 32-bit words: diffuse red and green; diffuse blue and specular red; specular
// green and blue.
//
// The fourth word holds the occluder sample of the pixel as the bits of a
// 32-bit float. The indirect pass draws one direction per pixel and frame and
// traces a ray of length t metres along it. The sample is w / t, in 1/metres,
// where w is the cosine-weighted density of the direction divided by the
// density the pass drew it from; it is 0 for a ray that left the scene and for
// a direction below the surface. The mean of the samples is therefore the
// mean of 1 / t over cosine-distributed directions, whatever part of the sky
// the pass prefers. The word is NO_RAY for a pixel that drew no direction.
// The opaque denoiser averages the samples; the reciprocal of that average is
// the occluder distance, the harmonic mean distance to the surfaces the point
// sees, which is short where another surface lies close to the pixel's
// surface. The denoiser averages light over a radius proportional to it.
import bevy_solarik::realtime::realtime_bindings::{surface_light, view};
import bevy_solarik::scene::brdf::{material_fresnel, specular_albedo};
import bevy_solarik::scene::coating::coating_sample;
import bevy_solarik::scene::raytracing_scene_bindings::{ResolvedMaterial, MIRROR_ROUGHNESS_THRESHOLD};

struct SurfaceLight {
    diffuse: vec3f,
    specular: vec3f,
}

struct LightFactors {
    diffuse: vec3f,
    specular: vec3f,
}

// Largest finite value of a 16-bit float. `pack2x16float` is defined only up to it.
const HALF_MAX = 65504.0;

// Fourth word of a pixel for which the indirect pass traced no ray this frame.
const NO_RAY: u32 = 0xffffffffu;

// Smallest specular factor. A lobe that reflects a smaller fraction stores its
// light divided by this constant, and `compose` multiplies by the same
// constant, so the product is the lobe's light at every factor.
const MIN_SPECULAR_FACTOR = 0.001;

// Smallest weight that the lighting passes give a colour channel of a
// surface's diffuse lobe when they choose which light sample to keep
// (`sampling_colour`). 0.04 is the reflectance of charcoal, one of the darkest
// common materials.
const SAMPLING_COLOUR_FLOOR = 0.04;

// The factor that the diffuse lobe's light is proportional to. The Lommel
// lobe is not proportional to the base colour, so its factor is 1 and its
// stored light keeps the colour.
fn diffuse_factor(material: ResolvedMaterial) -> vec3f {
    if material.lommel { return vec3f(1.0); }
    return material.base_color * (1.0 - material.metallic);
}

// `material` with a diffuse factor of 1. The diffuse BRDF of the result is the
// diffuse BRDF of `material` divided by `diffuse_factor(material)`. A surface
// with a metalness of 1 has no diffuse lobe; it is returned unchanged and its
// diffuse BRDF is zero.
fn without_diffuse_factor(material: ResolvedMaterial) -> ResolvedMaterial {
    var plain = material;
    if !material.lommel && material.metallic < 1.0 {
        plain.base_color = vec3f(1.0);
        plain.metallic = 0.0;
    }
    return plain;
}

// The weight per colour channel that a lighting pass gives the diffuse lobe of
// a surface with diffuse colour `colour` when it chooses which light sample to
// keep. A pixel's stored diffuse light is used by neighbouring pixels whose
// base colour differs, so a pixel with a dark or saturated base colour must
// still be able to keep a light sample of every colour. With the colour itself
// as the weight, a black texel kept no sample and stored zero diffuse light.
fn sampling_colour(colour: vec3f) -> vec3f {
    return max(colour, vec3f(SAMPLING_COLOUR_FLOOR));
}

// The diffuse factor and the specular factor of a surface with shading normal
// `normal` seen from direction `wo`.
//
// The specular factor is the fraction of evenly arriving light that the
// specular lobe reflects towards `wo` (the lobe's directional albedo). For a
// lobe at or below the mirror roughness threshold it is the Fresnel
// reflectance of the mirrored direction, so the stored specular light of such
// a surface is the radiance arriving along that direction. A mirror (metalness
// 1 at or below the mirror roughness threshold) has the factor 1: the mirror
// pass and the mirror filter store and compare its reflected light with the
// Fresnel colour.
fn light_factors(material: ResolvedMaterial, normal: vec3f, wo: vec3f) -> LightFactors {
    var factors = LightFactors(diffuse_factor(material), vec3f(1.0));
    let sharp = material.roughness <= MIRROR_ROUGHNESS_THRESHOLD;
    if material.lommel || (sharp && material.metallic == 1.0) { return factors; }
    // The BRDF mirrors a shading normal that faces away from `wo` (view_facing_normal).
    let n_dot_v = abs(dot(normal, wo));
    var reflected: vec3f;
    if sharp {
        reflected = material_fresnel(material, saturate(n_dot_v));
    } else {
        reflected = specular_albedo(coating_sample(n_dot_v, material.perceptual_roughness, material.reflectance), material);
    }
    factors.specular = max(reflected, vec3f(MIN_SPECULAR_FACTOR));
    return factors;
}

// The three light words of `light`, and NO_RAY as the occluder sample.
fn pack_light(light: SurfaceLight) -> vec4u {
    let diffuse = clamp(light.diffuse, vec3f(0.0), vec3f(HALF_MAX));
    let specular = clamp(light.specular, vec3f(0.0), vec3f(HALF_MAX));
    return vec4u(pack2x16float(diffuse.rg), pack2x16float(vec2f(diffuse.b, specular.r)),
        pack2x16float(specular.gb), NO_RAY);
}

fn unpack_light(words: vec4u) -> SurfaceLight {
    let low = unpack2x16float(words.x);
    let middle = unpack2x16float(words.y);
    return SurfaceLight(vec3f(low, middle.x), vec3f(middle.y, unpack2x16float(words.z)));
}

// Stores the light of view-local `pixel` and removes its occluder sample.
// `light` is in scene units.
fn store_light(pixel: vec2u, light: SurfaceLight) {
    textureStore(surface_light, pixel,
        pack_light(SurfaceLight(light.diffuse * view.exposure, light.specular * view.exposure)));
}

// Adds `light`, in scene units, to the stored light of view-local `pixel`. The
// pixel's occluder sample stays.
fn add_light(pixel: vec2u, light: SurfaceLight) {
    let words = textureLoad(surface_light, pixel);
    let stored = unpack_light(words);
    var sum = pack_light(SurfaceLight(
        stored.diffuse + light.diffuse * view.exposure, stored.specular + light.specular * view.exposure));
    sum.w = words.w;
    textureStore(surface_light, pixel, sum);
}

// Stores `sample`, in 1/metres, as the occluder sample of view-local `pixel`.
// The pixel's stored light stays.
fn store_occluder_sample(pixel: vec2u, sample: f32) {
    var words = textureLoad(surface_light, pixel);
    words.w = bitcast<u32>(max(sample, 0.0));
    textureStore(surface_light, pixel, words);
}

// Gives view-local pixel `receiver` the stored light of view-local pixel `donor`.
fn copy_light(receiver: vec2u, donor: vec2u) {
    textureStore(surface_light, receiver, textureLoad(surface_light, donor));
}

// The opaque denoiser stores filtered diffuse light as rgb with the number of
// frames it averages in a. A pixel that shows the filtered diffuse light of
// another pixel stores this value instead: a is -1 and (r, g) is the offset in
// pixels to that pixel.
fn shared_diffuse(offset: vec2i) -> vec4f {
    return vec4f(vec2f(offset), 0.0, -1.0);
}

// The pixel whose filtered diffuse light `pixel` shows, when `texel` is the
// value that `shared_diffuse` stored at `pixel`.
fn shared_diffuse_source(pixel: vec2u, texel: vec4f) -> vec2u {
    return vec2u(vec2i(pixel) + vec2i(texel.xy));
}
