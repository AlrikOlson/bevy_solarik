// Compare the resident mip, including queue writes and render-to-texture producers.
// Each workgroup owns one persistent digest. Large faces use the same bounded
// set of tiles and each lane streams additional texels.
@group(0) @binding(0) var source: texture_2d_array<f32>;
@group(0) @binding(1) var<storage, read_write> signatures: array<vec2u>;
struct Changes { dirty: atomic<u32>, revision: u32 }
@group(0) @binding(2) var<storage, read_write> changes: Changes;
@group(0) @binding(3) var<storage, read_write> commands: array<u32, 6>;
var<immediate> new_source: u32;
var<workgroup> digests: array<vec2u, 64>;

fn mix_word(x: u32) -> u32 {
    var v = (x ^ (x >> 16u)) * 0x7feb352du;
    v = (v ^ (v >> 15u)) * 0x846ca68bu;
    return v ^ (v >> 16u);
}

@compute @workgroup_size(8, 8)
fn observe(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) lane: u32,
    @builtin(workgroup_id) tile: vec3u, @builtin(num_workgroups) groups: vec3u) {
    let size = textureDimensions(source);
    let stride = groups.xy * 8u;
    var digest = vec2u(0u);
    for (var y = id.y; y < size.y; y += stride.y) {
        for (var x = id.x; x < size.x; x += stride.x) {
            let rgb = bitcast<vec3u>(textureLoad(source, vec2u(x, y), id.z, 0).rgb);
            let index = y * size.x + x;
            let a = mix_word(rgb.x ^ index);
            let b = mix_word(rgb.y ^ a);
            let c = mix_word(rgb.z ^ b);
            digest += vec2u(c, mix_word(rgb.z + index) ^ mix_word(rgb.x + b));
        }
    }
    digests[lane] = digest;
    workgroupBarrier();
    for (var step = 32u; step != 0u; step /= 2u) {
        if lane < step { digests[lane] += digests[lane + step]; }
        workgroupBarrier();
    }
    if lane == 0u {
        let i = (tile.z * groups.y + tile.y) * groups.x + tile.x;
        if any(signatures[i] != digests[0]) {
            signatures[i] = digests[0];
            atomicStore(&changes.dirty, 1u);
        }
    }
}

@compute @workgroup_size(1)
fn publish() {
    let dirty = atomicExchange(&changes.dirty, 0u) != 0u || new_source != 0u;
    if dirty { changes.revision += 1u; }
    // Two native indirect dispatch records: conditional CDF rows and marginal.
    commands[0] = select(0u, 768u, dirty);
    commands[1] = 1u;
    commands[2] = 1u;
    commands[3] = u32(dirty);
    commands[4] = 1u;
    commands[5] = 1u;
}
