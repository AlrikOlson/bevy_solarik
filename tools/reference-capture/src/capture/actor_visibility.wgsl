enable wgpu_ray_query;
@group(0) @binding(5) var scene: acceleration_structure;
@group(0) @binding(6) var<storage, read> transforms: array<mat4x4f>;
@group(1) @binding(0) var<storage, read> camera: mat4x4f;
@group(1) @binding(1) var<storage, read_write> masks: array<u32>;

struct Hit { point: vec3f, id: u32 }
const NONE = 0xffffffffu;
fn trace_scene(origin:vec3f, direction:vec3f, limit:f32, mask:u32) -> Hit {
    var q:ray_query;
    rayQueryInitialize(&q,scene,RayDesc(0u,mask,0.0002,limit,origin,direction));
    while rayQueryProceed(&q) {}
    let hit=rayQueryGetCommittedIntersection(&q);
    return Hit(origin+hit.t*direction,select(NONE,hit.instance_custom_data,hit.kind!=RAY_QUERY_INTERSECTION_NONE));
}
fn part(id:u32) -> u32 {
    if id==NONE {return 0u;}
    let origin=transforms[id][3].xyz;
    if distance(origin,vec3f(-.55,1.59,.02))<.001 {return 1u;}
    if distance(origin,vec3f(-.29,1.22,.04))<.001 {return 2u;}
    return 0u;
}
// Camera, mirror and the centre of the key softbox are the authored studio shot.
// Each byte identifies the face or sleeve on one physically different ray path.
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3u) {
    if id.x>=320u || id.y>=180u {return;}
    let uv=(vec2f(id.xy)+.5)/vec2f(320.,180.);
    let ray=normalize((camera*vec4f((uv*2.-1.)*vec2f(320./180.,-1.)*tan(radians(18.)),-1.,0.)).xyz);
    let hit=trace_scene(camera[3].xyz,ray,100.,0x7Fu);
    var mask=part(hit.id);
    if hit.id!=NONE {
        let xform=transforms[hit.id];
        let center=xform[3].xyz;
        if distance(center,vec3f(.60,1.08,-.81))>.045 && distance(center,vec3f(.60,1.08,-.81))<.07 {
            let reflected=reflect(ray,normalize(xform[2].xyz));
            mask |= part(trace_scene(hit.point,reflected,100.,0x7Fu).id)<<8u;
        }
        if distance(center,vec3f(0.,-.06,0.))<.001 || distance(center,vec3f(0.,1.55,-1.35))<.001 {
            let light=vec3f(-1.66,2.37,1.45)-hit.point;
            mask |= part(trace_scene(hit.point,normalize(light),length(light),0xFFu).id)<<16u;
        }
    }
    masks[id.y*320u+id.x]=mask;
}
