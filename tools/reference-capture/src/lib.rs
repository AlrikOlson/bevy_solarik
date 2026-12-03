//! Scenes shared by the capture tool and the windowed playback example.
pub mod scene;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
