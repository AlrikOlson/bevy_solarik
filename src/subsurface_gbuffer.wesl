// Deferred G-buffer bit 30: the surface's diffuse light is carried beneath it.
// Bits 24-26 are Bevy's deferred flags; 27-29 mark Gaussian, Lommel and leaf surfaces.
const SUBSURFACE_GBUFFER_BIT: u32 = 0x40000000u;

fn subsurface_gpixel(gpixel: vec4<u32>) -> bool {
    return (gpixel.a & SUBSURFACE_GBUFFER_BIT) != 0u;
}
