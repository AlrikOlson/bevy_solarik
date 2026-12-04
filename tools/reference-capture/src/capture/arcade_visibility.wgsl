enable wgpu_ray_query;
@group(0) @binding(5) var scene: acceleration_structure;
@group(0) @binding(6) var<storage, read> transforms: array<mat4x4f>;
struct Camera { pose: mat4x4f, size: vec2u }
@group(1) @binding(0) var<storage,read> camera: Camera;
@group(1) @binding(1) var<storage,read_write> pixels: array<vec2u>;

const MISS = 0xffffffffu;
struct Hit { distance: f32, object: u32, triangle: u32 }
fn trace(eye: vec3f, ray: vec3f, near: f32) -> Hit {
    var q: ray_query;
    rayQueryInitialize(&q,scene,RayDesc(0u,0x7Fu,near,100.,eye,ray));
    while rayQueryProceed(&q) {}
    let h = rayQueryGetCommittedIntersection(&q);
    return Hit(h.t,select(MISS,h.instance_custom_data,h.kind!=RAY_QUERY_INTERSECTION_NONE),h.primitive_index);
}
fn surface(id: u32) -> u32 {
    if id == MISS { return 0u; }
    let origin=transforms[id][3].xyz;
    if abs(origin.y)<.001 {
        let lane = round(origin.x/3.0 + 1.5);
        let row = round(-origin.z/3.0);
        return 1u + u32(row) * 4u + u32(lane);
    }
    if distance(origin,vec3f(5.86,2.1,-12.0))<.001 { return 201u; }
    if abs(origin.y-1.45)<.001 { return 200u; }
    return 254u;
}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=camera.size) {return;}
    let size=vec2f(camera.size);
    let uv=(vec2f(id.xy)+.5)/size;
    let direction=normalize((camera.pose*vec4f((uv*2.-1.)*vec2f(size.x/size.y,-1.)*tan(radians(27.)),-1.,0.)).xyz);
    let eye=camera.pose[3].xyz;
    let hit=trace(eye,direction,.1/dot(direction,-camera.pose[2].xyz));
    let tag=surface(hit.object);
    var reflected=0u;
    if tag==201u {
        let ray=reflect(direction,vec3f(1.,0.,0.));
        reflected=surface(trace(eye+hit.distance*direction,ray,.0002).object);
    }
    // Geometric depth complexity counts intersections along a pixel independently
    // of driver early-Z and meshlet HZB rejection. Cap at 16 for this diagnostic.
    var layers=0u;
    var next=hit;
    while next.object!=MISS && layers<16u {
        layers++;
        next=trace(eye,direction,next.distance+.0005);
    }
    pixels[id.y*camera.size.x+id.x]=vec2u(tag | (reflected<<8u) | (layers<<16u),hit.triangle);
}
