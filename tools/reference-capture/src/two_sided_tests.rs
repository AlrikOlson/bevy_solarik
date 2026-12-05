//! A double-sided surface seen from its back face must receive the same light
//! as its front face. Bevy's mesh shaders give the back face of a
//! double-sided material the normal that points toward the camera, and
//! Solarik's direct light starts each shadow ray on the side that normal
//! points to. Every Solarik ray mesh has tangents; before this test, a mesh
//! with tangents and no normal map kept its front-face normal on the back
//! face, and its shadow rays started behind the surface, which blocked them.
use super::kitchen_sun::luminance;
use super::*;
use std::ops::Range;

const SIZE: UVec2 = UVec2::new(320, 180);
/// Realtime frames averaged after 30 frames to settle.
const FRAMES: usize = 30;

/// Pixel rows and columns covering the central 0.5 m x 0.5 m of a `TwoSided`
/// square centred at `centre`.
fn central_pixels(view: &scene::View, centre: Vec3) -> (Range<usize>, Range<usize>) {
    let from_world = view.transform.to_matrix().inverse();
    let tan = (view.fov_degrees.to_radians() / 2.0).tan();
    let aspect = SIZE.x as f32 / SIZE.y as f32;
    let pixel = |point: Vec3| {
        let v = from_world.transform_point3(point);
        let x = v.x / -v.z / (tan * aspect);
        let y = v.y / -v.z / tan;
        (
            ((1.0 - y) * 0.5 * SIZE.y as f32) as usize,
            ((x + 1.0) * 0.5 * SIZE.x as f32) as usize,
        )
    };
    let (top, left) = pixel(centre + Vec3::new(-0.25, 0.25, 0.0));
    let (bottom, right) = pixel(centre + Vec3::new(0.25, -0.25, 0.0));
    (top..bottom, left..right)
}

#[test]
#[ignore = "renders on an offscreen GPU"]
fn a_double_sided_back_face_receives_the_light_of_its_front_face() -> Result<()> {
    let mut game = Renderer::new(&[Mode::Realtime])?;
    let run = game.start(Subject::TwoSided, Mode::Realtime, SIZE, 17, Coverage::Fixed)?;
    for _ in 0..30 {
        game.frame()?;
    }
    let mut image = vec![0.0f64; (SIZE.x * SIZE.y) as usize];
    for _ in 0..FRAMES {
        game.frame()?;
        let count = game.sample_count(&run).ok_or("camera not ready")?;
        for (total, pixel) in image.iter_mut().zip(game.linear_frame(&run, count)?) {
            *total += luminance(&pixel) / FRAMES as f64;
        }
    }
    let view = Subject::TwoSided.view()?;
    let region_mean = |centre: Vec3| {
        let (rows, columns) = central_pixels(&view, centre);
        let count = (rows.len() * columns.len()) as f64;
        rows.flat_map(|row| columns.clone().map(move |column| (row, column)))
            .map(|(row, column)| image[row * SIZE.x as usize + column])
            .sum::<f64>()
            / count
    };
    let front = region_mean(scene::TWO_SIDED_CENTRE);
    let back = region_mean(-scene::TWO_SIDED_CENTRE);
    eprintln!("front face {front:.4}, back face {back:.4}");
    assert!(front > 0.05, "the front face is unlit: {front:.4}");
    assert!(
        (back / front - 1.0).abs() <= 0.05,
        "the back face receives {:.3} of the front face's light",
        back / front
    );
    Ok(())
}
