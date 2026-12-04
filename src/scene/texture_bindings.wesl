enable wgpu_binding_array;

// WGPU assigns each descriptor array a Metal argument-buffer slot. All dimensions
// can use the same filtering samplers; the scene publishes the offsets of each range.
@group(0) @binding(2) var textures: binding_array<texture_2d<f32>>;
@group(0) @binding(3) var samplers: binding_array<sampler>;
@group(0) @binding(21) var detail_textures: binding_array<texture_2d_array<f32>>;
@group(0) @binding(22) var density_images: binding_array<texture_3d<f32>>;
