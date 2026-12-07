import bevy_render::maths::PI;
import bevy_pbr::render::utils::rand_f;
import bevy_pbr::render::utils::sample_cosine_hemisphere;
import bevy_solarik::scene::sky_table::{sample_sky_table, sky_table_pdf, sky_table_total};
import bevy_solarik::scene::sky_light::sky_light_share;

// A direction for a diffuse surface under a sky image, and the reciprocal of
// its probability density per steradian.
struct SkyMixtureSample {
    direction: vec3<f32>,
    inverse_pdf: f32,
}

// Draws the direction from the scene's sky table (`sky_table.wesl`) with a
// probability of 50% and from the cosine lobe around `normal` otherwise. The
// density is the mixture of both densities, whichever of the two was drawn,
// and it holds for a ray that hits geometry as for a ray that leaves the
// scene. A scene without sky light draws from the cosine lobe only, and so
// does a scene whose sky image is sampled as a light (`sky_light.wesl`):
// there the light samples of direct light bring the sky's light, and a ray
// that leaves the scene brings none.
fn sample_sky_mixture(normal: vec3<f32>, rng: ptr<function, u32>) -> SkyMixtureSample {
    let sky_probability = select(0.0, 0.5, sky_table_total() > 0.0 && sky_light_share() == 0.0);
    var direction: vec3<f32>;
    if rand_f(rng) < sky_probability {
        direction = sample_sky_table(rng);
    } else {
        direction = sample_cosine_hemisphere(normal, rng);
    }
    let pdf = sky_probability * sky_table_pdf(direction)
        + (1.0 - sky_probability) * max(dot(normal, direction), 0.0) / PI;
    return SkyMixtureSample(direction, 1.0 / max(pdf, 1e-20));
}
