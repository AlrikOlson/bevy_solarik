// Orthographic material spheres lit by a procedural studio environment.
// Every sphere uses the production mixed BSDF and the same incident radiance.
const PREVIEW_SAMPLES = 4096u;

fn studio_radiance(wi: vec3f) -> vec3f {
    let sky = mix(vec3f(0.12,0.10,0.085),vec3f(0.34,0.42,0.55),smoothstep(-0.20,0.60,wi.y));
    let key = normalize(vec3f(-0.55,0.64,0.55));
    let right = normalize(cross(vec3f(0,1,0),key));
    let up = cross(key,right);
    let z = dot(wi,key);
    let panel = z > 0.0 && abs(dot(wi,right)) < 0.34*z && abs(dot(wi,up)) < 0.17*z;
    let fill = normalize(vec3f(0.85,0.0,0.25));
    let fill_z = dot(wi,fill);
    let strip = fill_z > 0.0 && abs(dot(wi,normalize(cross(UP,fill)))) < 0.50*fill_z
        && abs(dot(wi,normalize(cross(vec3f(0,1,0),fill)))) < 0.06*fill_z;
    return sky + vec3f(9.0,7.8,6.7)*f32(panel) + vec3f(2.2,3.2,5.0)*f32(strip);
}

@compute @workgroup_size(8,8)
fn material_spheres(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= vec2u(view.viewport.zw)) { return; }
    var rng = initialize(id.xy);
    let size = view.viewport.w;
    let cell = floor((f32(id.x)+0.5)/size);
    let xy = vec2f(2.0*fract((f32(id.x)+0.5)/size)-1.0, 1.0-2.0*(f32(id.y)+0.5)/size)/0.845;
    let r2 = dot(xy,xy);
    var rgb = mix(vec3f(0.055,0.066,0.082),vec3f(0.14,0.15,0.17),(1.0-xy.y*0.6)*0.5);
    if r2 < 1.0 {
        let n = vec3f(xy,sqrt(1.0-r2));
        var m = receiver().material;
        m.metallic = 0.5*cell;
        rgb = vec3f(0);
        for (var i = 0u; i < PREVIEW_SAMPLES; i += 1u) {
            let s = evaluate_and_sample_brdf(UP,n,m,&rng);
            rgb += s.throughput * studio_radiance(s.wi);
        }
        rgb /= f32(PREVIEW_SAMPLES);
    }
    visits[pixel] = 1u;
    write_control(id.xy,rgb);
}
