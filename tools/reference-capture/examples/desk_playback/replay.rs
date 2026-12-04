use bevy::prelude::*;
use std::{env, path::PathBuf};

pub const FRAMES: u32 = 120;
pub const EDIT: u32 = 32;
pub const CUT: u32 = 72;
pub const SHOTS: [u32; 15] = [0, 30, 31, 32, 33, 34, 35, 38, 45, 71, 72, 73, 75, 76, 90];
pub const PAPER_PROBE: Vec3 = Vec3::new(0.64, 0.056, 0.27);
pub const PAPER_EDGE: Vec3 = Vec3::new(-0.045, 0.055, 0.37);
pub const FOV: f32 = 35.0;

pub const USAGE: &str = "desk_playback --isolated-display --out NEW_DIRECTORY [--profile full|low] [--path approach|crossing] [--launch cold|warm] [--capture]";

#[derive(Clone, Copy, PartialEq)]
pub enum Profile {
    Full,
    Low,
}

impl Profile {
    pub fn dimensions(self) -> (u32, u32) {
        match self {
            Self::Full => (1920, 1080),
            Self::Low => (1280, 720),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Low => "low",
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum Path {
    Approach,
    Crossing,
}

impl Path {
    pub fn name(self) -> &'static str {
        match self {
            Self::Approach => "approach",
            Self::Crossing => "crossing",
        }
    }

    pub fn seed(self) -> u32 {
        match self {
            Self::Approach => 17,
            Self::Crossing => 811,
        }
    }

    pub fn pose(self, frame: u32) -> Transform {
        let (start, near, across) = match self {
            Self::Approach => (
                Vec3::new(1.85, 1.55, 3.25),
                Vec3::new(1.34, 1.48, 2.57),
                Vec3::new(-1.28, 1.55, 2.68),
            ),
            Self::Crossing => (
                Vec3::new(-1.58, 1.79, 3.16),
                Vec3::new(-0.94, 1.54, 2.54),
                Vec3::new(1.46, 1.30, 2.71),
            ),
        };
        let aim = Vec3::new(0.08, 0.62, 0.0);
        let eye = match frame {
            0..24 => start.lerp(near, frame as f32 / 24.0),
            24..48 => near,
            48..72 => near + Vec3::Y * (0.18 * (frame - 48) as f32 / 24.0),
            72..96 => across,
            _ => across.lerp(start, (frame.min(FRAMES - 1) - 96) as f32 / 23.0),
        };
        Transform::from_translation(eye).looking_at(aim, Vec3::Y)
    }
}

#[derive(Clone)]
pub struct Options {
    pub out: PathBuf,
    pub profile: Profile,
    pub path: Path,
    pub launch: String,
    pub capture: bool,
}

impl Options {
    pub fn parse() -> Result<Option<Self>, String> {
        let mut profile = Profile::Full;
        let mut path = Path::Approach;
        let mut launch = String::from("cold");
        let mut capture = false;
        let mut isolated_display = false;
        let mut out = None;
        let mut args = env::args().skip(1);
        while let Some(key) = args.next() {
            match key.as_str() {
                "--help" | "-h" => return Ok(None),
                "--capture" => capture = true,
                "--isolated-display" => isolated_display = true,
                "--out" => out = args.next().map(PathBuf::from),
                "--launch" => {
                    launch = args
                        .next()
                        .filter(|s| s == "cold" || s == "warm")
                        .ok_or("--launch expects cold or warm")?;
                }
                "--profile" => {
                    profile = match args.next().as_deref() {
                        Some("full") => Profile::Full,
                        Some("low") => Profile::Low,
                        _ => return Err("--profile expects full or low".into()),
                    }
                }
                "--path" => {
                    path = match args.next().as_deref() {
                        Some("approach") => Path::Approach,
                        Some("crossing") => Path::Crossing,
                        _ => return Err("--path expects approach or crossing".into()),
                    }
                }
                _ => return Err(format!("Unknown option {key}. {USAGE}")),
            }
        }
        let out = out.ok_or(USAGE)?;
        solarik_reference::require_isolated_display(isolated_display)?;
        Ok(Some(Self {
            out,
            profile,
            path,
            launch,
            capture,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_camera_holds_for_the_edit_and_has_a_settled_post_cut_control() {
        for path in [Path::Approach, Path::Crossing] {
            assert_eq!(path.pose(EDIT - 1), path.pose(EDIT + 3));
            assert_ne!(path.pose(CUT - 1), path.pose(CUT));
            assert_eq!(path.pose(CUT + 4), path.pose(90));
            assert!(SHOTS.contains(&(CUT + 4)) && SHOTS.contains(&90));
        }
        assert_ne!(Path::Approach.pose(32), Path::Crossing.pose(32));
    }
}
