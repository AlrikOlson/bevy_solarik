// Detects a change of the sky image's texels and schedules the build passes of
// the sampling table (`sky_table.wesl`). The comparison covers every texel of
// the resident mip level, so it sees an asset upload, a queue write and a
// render pass that draws into the image.
//
// `observe`: each workgroup owns one stored signature. Its 64 invocations
// together visit a regular subset of the texels, so that all workgroups
// together visit every texel, and sum a hash of each texel's bits and
// position. A signature that differs from the stored one sets `dirty`.
//
// `publish`: when `dirty` is set or the scene bound another image, sampler or
// intensity, adds 1 to `revision` and writes the two indirect dispatch records
// that run the build passes; otherwise both records dispatch nothing.
@group(0) @binding(0) var source: texture_2d_array<f32>;
@group(0) @binding(1) var<storage, read_write> signatures: array<vec2u>;
struct Changes { dirty: atomic<u32>, revision: u32 }
@group(0) @binding(2) var<storage, read_write> changes: Changes;
@group(0) @binding(3) var<storage, read_write> commands: array<u32, 6>;
struct Publication {
    // 1 when the scene bound another image, sampler or intensity, or a build pass was recompiled.
    new_source: u32,
    // Workgroups of the pass that sums the table's rows.
    row_groups: u32,
}
var<immediate> publication: Publication;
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
    let dirty = atomicExchange(&changes.dirty, 0u) != 0u || publication.new_source != 0u;
    if dirty { changes.revision += 1u; }
    // Two indirect dispatch records: the rows of the table, then its sum over rows.
    commands[0] = select(0u, publication.row_groups, dirty);
    commands[1] = 1u;
    commands[2] = 1u;
    commands[3] = u32(dirty);
    commands[4] = 1u;
    commands[5] = 1u;
}
