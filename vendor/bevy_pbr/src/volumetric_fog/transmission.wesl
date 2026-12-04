// The ray parameter stays in world metres even for a rotated, non-uniformly scaled volume.
fn slab(origin: f32, direction: f32, limit: f32) -> vec2f {
    if direction == 0.0 {
        if origin < 0.0 || origin > 1.0 { return vec2f(1.0, 0.0); }
        return vec2f(0.0, limit);
    }
    let t = (vec2f(0.0, 1.0) - origin) / direction;
    return vec2f(min(t.x, t.y), max(t.x, t.y));
}

fn unit_box_interval(p: vec3f, d: vec3f, limit: f32) -> vec2f {
    let x = slab(p.x, d.x, limit);
    let y = slab(p.y, d.y, limit);
    let z = slab(p.z, d.z, limit);
    return vec2f(max(0.0, max(x.x, max(y.x, z.x))), min(limit, min(x.y, min(y.y, z.y))));
}

fn density(image: texture_3d<f32>, density_sampler: sampler, uvw: vec3f) -> f32 {
    return max(0.0, textureSampleLevel(image, density_sampler, uvw, 0.0).r);
}

// Inside one trilinear interpolation cell, the field along a line is cubic. Two-point
// Gauss–Legendre quadrature integrates that cubic. A nearest-filter cell needs one sample.
fn mean_density(image: texture_3d<f32>, density_sampler: sampler, filter_mode: u32, start: vec3f, span: vec3f) -> f32 {
    let dims = vec3f(textureDimensions(image, 0));
    let scale = dims * select(1.0, 2.0, filter_mode == 2u);
    let grid = fract(start) * scale - select(0.0, 0.5, filter_mode == 1u);
    let velocity = span * scale;
    let moving = velocity != vec3f(0.0);
    // On an axis-aligned segment the interpolation is piecewise linear. Its midpoint
    // contributes the exact mean of a cell with one hardware texture sample.
    let midpoint_exact = filter_mode == 0u || dot(vec3f(moving), vec3f(1.0)) <= 1.0;
    let safe = select(vec3f(1.0), velocity, moving);
    let boundary = select(ceil(grid) - 1.0, floor(grid) + 1.0, velocity > vec3f(0.0));
    var next = select(vec3f(2.0), max(vec3f(0.0), (boundary - grid) / safe), moving);
    let stride = abs(1.0 / safe);
    var begin = 0.0;
    var integral = 0.0;
    loop {
        let end = min(1.0, min(next.x, min(next.y, next.z)));
        let width = end - begin;
        let mid = begin + width * 0.5;
        if midpoint_exact {
            integral += width * density(image, density_sampler, start + mid * span);
        } else {
            let node = width * 0.2886751346;
            integral += 0.5 * width * (density(image, density_sampler, start + (mid - node) * span)
                + density(image, density_sampler, start + (mid + node) * span));
        }
        if end >= 1.0 { break; }
        // Advance all axes sharing a boundary, including at an edge or corner.
        next += select(vec3f(0.0), stride, next <= vec3f(end));
        begin = end;
    }
    return integral;
}
