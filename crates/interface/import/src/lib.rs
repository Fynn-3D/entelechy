//! The importer's readers (glTF/GLB, `.safetensors` neural weights, `.ply`
//! 3D Gaussian Splats, symphonia audio, standard MIDI, SVG, TrueType and
//! OpenType fonts), a library so the exporter's tests can read back what it
//! wrote. The font, MIDI, PLY and texture readers are always there; the rest
//! are the `audio`, `models` and `vector` features, on by default.

#[cfg(feature = "audio")]
pub mod audio;
pub mod font;
#[cfg(feature = "models")]
pub mod gltf;
pub mod midi;
pub mod ply;
#[cfg(feature = "models")]
pub mod safetensors;
#[cfg(feature = "vector")]
pub mod svg;
pub mod texture;
