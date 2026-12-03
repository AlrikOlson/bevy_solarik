# Put a sky over your scene

Start with a ground-level camera. Give it an atmosphere to look through and give the renderer the same sky to light the ground. Those are two separate connections. A visible blue sky alone does not tell you whether a shaded surface receives skylight.

## Application setup

Install `AtmospherePlugin` after Bevy’s render plugins. Call this function with the entity of your existing Solarik camera. It allocates one environment cube and connects it to the ray-traced lighting.

```rust
use bevy::prelude::*;
use bevy_solarik::{
    atmosphere::{AtmosphereCamera, AtmosphereEnvironment, AtmosphereState},
    prelude::SolarikSkyLight,
};

fn add_daylight(world: &mut World, camera: Entity) {
    let sky = AtmosphereEnvironment::new(&mut world.resource_mut::<Assets<Image>>());
    world.insert_resource(SolarikSkyLight { image: Some(sky.image.clone()), intensity: 1.0 });
    world.insert_resource(sky);
    world.insert_resource(AtmosphereState::default());
    world.entity_mut(camera).insert(AtmosphereCamera);
}
```

Look at the horizon and at the shaded side of a building. If only the background changes, check the cubemap handle in `SolarikSkyLight`. The GPU needs filterable RGBA32F and RGBA16F read/write storage. The camera uses HDR, a depth prepass and MSAA off.

**1. Set the sun to 32°.** At EV100 13 the clear sky is blue above a pale horizon. The sun is above this camera’s top edge.

![A blue daytime sky meets a pale horizon above level ground](images/guides/atmosphere-day.png)

**2. Lower the sun to 3°.** Keep the camera and exposure fixed. The warm band now sits at the horizon and the sun is visible on the right.

![The same horizon turns amber around a low bright sun](images/guides/atmosphere-sunset.png)

## Units and light consumers

| Input or output | Units and use |
| --- | --- |
| Sun and moon | Supply top-of-atmosphere lux, direction and angular radius. |
| Sky cube | Unexposed linear RGB in cd/m². The cube excludes the sun and moon disks. |
| Local observer | Height in metres above ground. The ground-mode range is 1–20,000 m. |
| Direct light on surfaces | In local ground mode read `sun_illuminance_rgb()` and `moon_illuminance_rgb()` when state changes. Put the largest RGB channel in the Bevy light’s illuminance and divide the linear colour by that value when positive. |
| Visible disks | Use matching angular diameters on the corresponding directional lights. The application controls camera exposure. |

The ground model uses an Earth radius of 6,360 km and a 100 km atmosphere. Sky and aerial transport use precomputed lookup fields. [Hillaire’s method](https://sebh.github.io/publications/egsr2020.pdf) · [Bruneton’s atmosphere model](https://ebruneton.github.io/precomputed_atmospheric_scattering/).

## Optional spherical-world mode (development)

Insert `PlanetaryAtmosphere` for a planet with a finite shell. Give the observer, sun direction and optional eclipse occluder one body-fixed coordinate frame. Set `world_centre` relative to the render origin so the lighting pass can trace sunlight from each surface through the same atmosphere. One environment map has one observer.

For a camera-relative world, compute the centre from high-precision positions before the f32 conversion. Keep direct sources at their planetary input irradiance when applying per-surface air attenuation. Feeding an already attenuated observer value into that path can apply the loss twice.

## Add clouds or an eclipse

Choose the cloud base and top in metres. The layer must fit inside the atmosphere and span at least 500 m. A positive `cloud_coverage` enables it. Supply a cubemap for authored weather, or use the built-in procedural cover. The cube’s four channels have distinct jobs.

| Channel | Value |
| --- | --- |
| R | Fraction of the footprint covered by cloud. |
| G | Local cloud top as a fraction between shell base and top. |
| B | Extinction scale. The configured extinction range is 0–0.2 per metre. |
| A | Local thickness as a fraction of the distance from the global base to the local top. |

A weather map can cast a directional-light shadow on the ground. Clouds and clear sky are integrated over separate intervals. The scattering approximation treats neighbouring columns independently, so it misses horizontal transport into cloud sides. A spherical occluder can mask part or all of a finite source.

## Update and ordering contract

| Data | Dimensions / format | Rebuilt when |
|---|---|---|
| Transmittance | 256×64 RGBA32F | Medium changes |
| Multiple scattering | 32×32 RGBA32F | Medium changes |
| Sky view | 512×256 RGBA32F | Sun, moon, observer or atmosphere state changes |
| Lighting cube | 256×256×6 RGBA32F | Sky changes or output image is replaced |
| Aerial scattering and RGB transmittance | Two 32³ RGBA16F textures | Each rendered camera frame |

Generation runs before environment filtering and sky sampling. Steady state skips the sky-generation passes. The background draws after opaque geometry. Aerial perspective composites after surface lighting using opaque depth, so a transparent layer inherits the background distance. Secondary rays sample the environment and do not individually integrate every air or cloud segment.

## Playground controls

The separate Bistro rig accepts this scene configuration. `timeline` follows the authored sun. The fixed `day`, `golden-hour`, `twilight` and `night` presets use elevations of 40°, 3°, −6° and −18°.

```toml
[atmosphere]
preset = "timeline" # also day, golden-hour, twilight, night
rayleigh = 1.0      # 0..8
mie = 1.0          # 0..16
ozone = 1.0        # 0..8
mie_g = 0.8        # 0..0.95
aerial_distance = 2000.0 # metres, 100..20000
stars = 1.0        # 0..4
quality = "high"  # high or balanced
```

For a lamp-only measurement, zero the sky environment, sun and moon scales. Set the same day and night exposure. The rig’s local artistic fog is an independent switch.

## Optional physical dry profiles

Set `AtmosphereState.physical` for a different dry medium. Supply molecular and aerosol extinction in inverse metres and lengths in metres. Gas can use an exponential profile or a temperature lapse with an isothermal cap. Aerosols can use an exponential scale height or a Gaussian layer.

The input checks bound extinction to 0–0.1 per metre, scale heights to 100 m–100 km, temperature to 50–2,000 K and lapse to 0–20 K/km. Albedo is 0–1, and asymmetry is 0–0.95. [Profile fields and validation](../src/atmosphere/profile.rs).

## Conservative dense columns and direct surface illumination

For conservative Gaussian decks the atmosphere derives the coupled direct and diffuse flux in a vertical column. The pressure datum is independent of the geometry floor. Moving that floor alone should leave the light on a surface unchanged. Absorbing profiles use the thin-medium path. Horizontal transport and polarization lie outside this approximation. [Delta-Eddington model](https://ntrs.nasa.gov/citations/19770033965) · [Two-stream limits](https://arxiv.org/abs/1405.0026).

## Measured cost at 4K

These are historical Bistro measurements on an RTX 4090 with Vulkan driver 591.86, at 3840 × 2160. The application column includes capture scheduling and readbacks. It cannot be used as a play-mode frame budget.

| Run | Atmosphere GPU median / p95, ms | All sky GPU median / p95, ms | Application frame median / p95, ms |
|---|---:|---:|---:|
| Fixed 1 | 0.236 / 0.254 | 1.050 / 1.075 | 77.53 / 83.93 |
| Fixed 2 | 0.236 / 0.252 | 1.052 / 1.368 | 88.77 / 91.19 |
| Fixed 3 | 0.238 / 0.257 | 1.053 / 1.300 | 79.74 / 82.71 |
| Moving 1 | 0.382 / 0.401 | 1.191 / 1.512 | 83.33 / 89.28 |
| Moving 2 | 0.381 / 0.397 | 1.187 / 1.493 | 87.16 / 90.49 |
| Moving 3 | 0.385 / 0.404 | 1.192 / 1.524 | 87.37 / 90.32 |

At 1920 × 1080 the separately measured planetary view with a weather map took 3.2 ms looking at the disk and 8.5 ms along the limb. The ray traverses more cloud near the horizon.

## Verification

```sh
cargo test --locked --test atmosphere --test atmosphere_luts --test cloud_shadow --test light_medium -- --include-ignored --test-threads=1
```

At 60 local sky directions the largest single-scattering radiance errors were 0.30% away from the horizon and 0.87% at grazing angles. The orbital clear-air control measured a 0.158% maximum and a 0.000756 absolute transmission error. These checks use an independent double-precision integration.

A separate slab comparison uses 40,000 CPU photon paths. The maximum albedo difference was 0.020. Low sun angles in thin cloud had substantially larger radiance error. [Numerical fixtures](../tests/atmosphere_luts.rs) · [Bistro capture settings](readme-captures.md).

[Full historical sky integration controls, physical-column equations and per-run capture settings](https://github.com/AlrikOlson/bevy_solarik/blob/1b271e68f5f6f83eec0a3a3cf09c7eb00529c90b/docs/atmosphere.md).
