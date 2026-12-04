import bevy_solarik::scene::raytracing_scene_bindings::ResolvedRayHitFull;

// A sample of outgoing scattered radiance at the end of one optical path.
// Fresnel weights, segment absorption, surface emission and coverage stay at
// the original pixel. Transmission and reflection never share populations.
struct OpticalReceiver {
    position: vec3f, chain: u32,
    normal: vec3f, material: u32,
    outgoing: vec3f, slope: f32,
    radiance: vec3f, pixel_span: f32,
}

struct OpticalTerminal {
    receiver: OpticalReceiver,
    throughput: vec3f,
    @if(!DEFER_OPTICAL_LIGHTING) surface: ResolvedRayHitFull,
    medium: vec4f,
    seed: u32,
    @if(DEFER_OPTICAL_LIGHTING) triangle: vec4u, // slot + 1, primitive, barycentrics
    @if(DEFER_OPTICAL_LIGHTING) front_face: bool,
    @if(DEFER_OPTICAL_LIGHTING) cone: vec2f,
    @if(DEFER_OPTICAL_LIGHTING) topology: u32,
    @if(DEFER_OPTICAL_LIGHTING) continuous: bool,
}
struct CameraTerminals {
    transmitted: OpticalTerminal,
    reflected: OpticalTerminal,
    @if(DEFER_OPTICAL_LIGHTING) strong_reflection: bool,
}

fn path_event(previous: u32, slot: u32, mode: u32) -> u32 {
    let hit = (previous ^ slot) * 16777619u;
    return (hit ^ mode) * 16777619u;
}

var<workgroup> transmitted: array<OpticalReceiver, 64>;
var<workgroup> reflected: array<OpticalReceiver, 64>;

fn share_terminals(lane: u32, endpoints: CameraTerminals) {
    transmitted[lane] = endpoints.transmitted.receiver;
    reflected[lane] = endpoints.reflected.receiver;
}

fn receiver_weight(a: OpticalReceiver, b: OpticalReceiver, pixel_distance: f32, step: f32) -> f32 {
    if b.slope == 0.0 || a.chain != b.chain || a.material != b.material { return 0.0; }
    let width = min(a.pixel_span, b.pixel_span);
    let delta = b.position - a.position;
    if abs(dot(delta, a.normal)) > 0.25 * width { return 0.0; }
    let incidence = max(0.1, abs(dot(a.normal, a.outgoing)));
    if length(delta) * incidence > 2.0 * (1.0 + step * pixel_distance) * width { return 0.0; }
    let angle = length(a.outgoing - b.outgoing) + 2.0 * length(a.normal - b.normal);
    return saturate(1.0 - angle / min(a.slope, b.slope)) * exp2(-0.03 * pixel_distance * pixel_distance);
}

fn group_receiver(lane: u32, reflection: bool) -> OpticalReceiver {
    if reflection { return reflected[lane]; }
    return transmitted[lane];
}

fn lane_xy(lane: u32) -> vec2u { return vec2u(lane & 7u, lane >> 3u); }

fn filtered_receiver(lane: u32, center: OpticalReceiver, reflection: bool, step: f32) -> OpticalReceiver {
    if center.slope == 0.0 { return center; }
    let xy = vec2f(lane_xy(lane));
    var total = 0.0;
    var sum = vec3f(0.0);
    for (var i = 0u; i < 64u; i++) {
        let neighbor = group_receiver(i, reflection);
        let weight = receiver_weight(center, neighbor, distance(vec2f(lane_xy(i)), xy), step);
        sum += weight * neighbor.radiance;
        total += weight;
    }
    var result = center;
    result.radiance = sum / max(total, 1e-8);
    return result;
}
