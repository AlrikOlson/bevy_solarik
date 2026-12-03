//! Motion consumed by temporal reconstruction must exclude both projection jitters.
#[path = "support/preprocess.rs"]
mod preprocess;
#[path = "support/transport_capture.rs"]
mod transport_capture;
use bevy_math::{Mat4, Vec3};

#[test]
#[ignore = "requires a compute adapter with RGBA32Float storage"]
fn reconstructed_guides_measure_only_camera_and_surface_motion() {
    let body = preprocess::selected_module(include_str!("../src/scene/motion_vectors.wesl"), &[]);
    let fixture = r#"
struct View { unjittered_clip_from_world: mat4x4f, clip_from_world: mat4x4f }
alias PreviousViewUniforms = View;
struct Camera { viewport:vec4f, base:mat4x4f, eye:vec4f }
@group(0) @binding(0) var<storage> cases:array<vec4u>;
@group(0) @binding(1) var<storage,read_write> visits:array<u32>;
@group(1) @binding(0) var film:texture_storage_2d<rgba32float,write>;
@group(1) @binding(1) var hdr:texture_storage_2d<rgba16float,write>;
@group(1) @binding(2) var<uniform> camera:Camera;
@compute @workgroup_size(8,8,1)
fn motion(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy >= vec2u(camera.viewport.zw)) {return;}
    let mode=cases[id.y].x;
    var current=View(camera.base,camera.base);
    var previous=View(camera.base,camera.base);
    if mode==2u { previous.unjittered_clip_from_world[3].x = 0.25; }
    current.clip_from_world[3].x = 0.015;
    previous.clip_from_world[3].y = -0.02;
    var point=vec3f(0.24,0.35,-1.5);
    let old=point;
    if mode==1u { point += vec3f(0.5,-0.25,0); }
    let m=surface_motion_vector(point,old,current,previous);
    let color=vec4f(m,0.0,1.0);
    visits[id.x+id.y*u32(camera.viewport.z)]=1u;
    textureStore(film,id.xy,color);textureStore(hdr,id.xy,color);
}
"#;
    let (_, frames) = futures_lite::future::block_on(transport_capture::render(
        format!("{body}\n{fixture}"),
        &["motion"],
        64,
        &[[0; 4], [1, 0, 0, 0], [2, 0, 0, 0]],
        Mat4::IDENTITY,
        Vec3::ZERO,
        "SOLARIK_MOTION_GUIDE_CAPTURE",
    ));
    let frame = &frames[0];
    assert_eq!(frame.entry, "motion");
    assert!(frame.visits.iter().all(|n| *n == 1));
    for (row, expected) in
        frame
            .colors
            .as_chunks::<64>()
            .0
            .iter()
            .zip([[0.0, 0.0], [0.25, 0.125], [-0.125, 0.0]])
    {
        assert!(
            row.iter()
                .all(|p| (p[0] - expected[0]).abs() < 1e-6 && (p[1] - expected[1]).abs() < 1e-6)
        );
    }
}
