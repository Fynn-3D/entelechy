//! `entelechy-import`: outside files as the Host's files, outside the
//! runtime. A model becomes vertex and triangle rows and a PNG; a
//! compressed sound a WAV; a score a notes Field; a drawing the segments
//! and shapes the `vector` package draws.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use entelechy_import::{audio, font, gltf, midi, ply, safetensors, svg, texture};

const USAGE: &str = "\
usage:
  entelechy-import <file> [--out <dir>] [--rate <fps>] [--chars <text>]
                   [--format bc7|bc5|bc4|bc1] [--container ktx2|dds|field]
                   [--quality <1..100>] [--max-size <px>] [--channel r|g|b|a]
                   [--no-mips] [--normal] [--f16] [--split] [--raw-scale] [--raw-opacity]
      A model (.gltf, .glb) becomes <stem>.vertices.field, <stem>.triangles.field
      and, when it has one in PNG, <stem>.albedo.png. A model with a skin also
      becomes <stem>.weights.field and <stem>.skeleton.field, and one
      <stem>.<name>.clip.field per animation, sampled at --rate frames a second
      (30 by default), which the `animation` package poses a mesh from; neural
      weights (.safetensors) become <stem>.weights.field (Rows<Float>, or
      Rows<Float as f16> with --f16) and <stem>.tensors.json (plus one
      <stem>.<tensor>.field per tensor with --split); a 3D Gaussian Splatting
      point cloud (.ply) becomes <stem>.splats.field (Rows<Gaussian3D>, pass
      --raw-scale / --raw-opacity if already linear) for the `neural` package; an image
      (.png, .ppm, .pgm, .field, .ktx2, .dds) becomes a mipmapped hardware block-compressed texture
      <stem>.ktx2 (or --container dds, or --container field for a compact dct+zlib
      .field that promotes to hardware BC on GPU load) in --format (bc7/bc5/bc4/bc1,
      chosen by channel count by default; pass --quality 1..100 for dct+zlib,
      --max-size <px> to downscale, --channel r|g|b|a to extract one channel,
      --no-mips for a single mip level, or --normal for normal-map renormalization); a sound (.mp3, .ogg, .flac,
      .m4a, .aac, .mka, .wav) becomes <stem>.wav at its own rate; a score (.mid,
      .midi) becomes <stem>.notes.field, a row a note with its seconds, its key,
      how hard it was struck and its channel; a drawing (.svg) becomes
      <stem>.segments.field, <stem>.shapes.field, <stem>.stops.field and
      <stem>.view.field, which the `vector` package draws; a font (.ttf, .otf)
      becomes <stem>.glyphs.field, <stem>.segments.field and
      <stem>.metrics.field, the glyphs of --chars or of every character it
      maps, for a scene's Kernels to lay out. Files go to --out, the
      source's directory by default.";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "--help" || a == "-h") {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    }
    let result = import(&args);
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}

fn import(args: &[String]) -> Result<(), String> {
    let mut source = None;
    let mut out = None;
    let mut rate = 30.0f32;
    let mut chars = None;
    let mut format = None;
    let mut container = "ktx2".to_owned();
    let mut generate_mips = true;
    let mut normal_map = false;
    let mut quality = 88u8;
    let mut max_size = None;
    let mut channel = None;
    let mut f16_storage = false;
    let mut split_tensors = false;
    let mut raw_scale = false;
    let mut raw_opacity = false;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--out" => out = Some(PathBuf::from(iter.next().ok_or("--out needs a directory")?)),
            "--rate" => {
                let text = iter.next().ok_or("--rate needs frames a second")?;
                rate = text
                    .parse::<f32>()
                    .ok()
                    .filter(|v| *v > 0.0 && v.is_finite())
                    .ok_or_else(|| format!("--rate takes frames a second, found `{text}`"))?;
            }
            "--chars" => chars = Some(iter.next().ok_or("--chars needs the characters")?.clone()),
            "--format" => {
                let text = iter
                    .next()
                    .ok_or("--format needs one of bc7, bc5, bc4, bc1")?;
                format = Some(entelechy_host::BlockFormat::parse(text).ok_or_else(|| {
                    format!("--format takes bc7, bc5, bc4, or bc1, found `{text}`")
                })?);
            }
            "--container" => {
                container = iter
                    .next()
                    .ok_or("--container needs `ktx2`, `dds`, or `field`")?
                    .to_ascii_lowercase();
            }
            "--quality" => {
                let text = iter.next().ok_or("--quality needs an integer 1..=100")?;
                quality = text
                    .parse::<u8>()
                    .ok()
                    .filter(|&v| (1..=100).contains(&v))
                    .ok_or_else(|| format!("--quality takes 1..=100, found `{text}`"))?;
            }
            "--max-size" => {
                let text = iter
                    .next()
                    .ok_or("--max-size needs a positive pixel size")?;
                max_size = Some(text.parse::<u32>().ok().filter(|&v| v > 0).ok_or_else(|| {
                    format!("--max-size takes a positive integer, found `{text}`")
                })?);
            }
            "--channel" => {
                let text = iter.next().ok_or("--channel needs r, g, b, or a")?;
                channel = Some(match text.to_ascii_lowercase().as_str() {
                    "r" | "x" | "0" => 0,
                    "g" | "y" | "1" => 1,
                    "b" | "z" | "2" => 2,
                    "a" | "w" | "3" => 3,
                    _ => return Err(format!("--channel takes r, g, b, or a, found `{text}`")),
                });
            }
            "--no-mips" => generate_mips = false,
            "--normal" => normal_map = true,
            "--f16" => f16_storage = true,
            "--split" => split_tensors = true,
            "--raw-scale" => raw_scale = true,
            "--raw-opacity" => raw_opacity = true,
            other if other.starts_with("--") => return Err(format!("unknown flag {other}")),
            other => {
                if source.replace(PathBuf::from(other)).is_some() {
                    return Err("import takes one file".into());
                }
            }
        }
    }
    let source = source.ok_or("import needs a file")?;
    let out = out.unwrap_or_else(|| {
        source
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."))
    });
    let extension = source
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    match extension.as_str() {
        "gltf" | "glb" => {
            let imported = gltf::import(&source, &out, rate)?;
            for file in &imported.files {
                println!("wrote {}", file.display());
            }
            let (lo, hi) = imported.bounds;
            println!(
                "{} vertices, {} triangles in {} parts, bounds ({:.3}, {:.3}, {:.3}) to ({:.3}, {:.3}, {:.3}){}",
                imported.vertices,
                imported.triangles,
                imported.parts,
                lo[0],
                lo[1],
                lo[2],
                hi[0],
                hi[1],
                hi[2],
                if imported.texture.is_some() {
                    ", texture in PNG"
                } else {
                    ", no texture"
                }
            );
            if imported.joints > 0 {
                let clips: Vec<String> = imported
                    .clips
                    .iter()
                    .map(|(name, frames)| format!("{name} ({frames} frames)"))
                    .collect();
                println!(
                    "{} joints, {} at {} frames a second{}",
                    imported.joints,
                    if clips.is_empty() {
                        "no clips".to_owned()
                    } else {
                        clips.join(", ")
                    },
                    imported.rate,
                    if clips.is_empty() {
                        ""
                    } else {
                        "; a scene reads a clip through the `animation` package"
                    }
                );
            }
            for note in &imported.notes {
                println!("note: {note}");
            }
        }
        "mid" | "midi" => {
            let imported = midi::import(&source, &out)?;
            println!("wrote {}", imported.file.display());
            let channels: std::collections::BTreeSet<i32> =
                imported.notes.iter().map(|note| note.channel).collect();
            let lowest = imported
                .notes
                .iter()
                .map(|note| note.pitch)
                .min()
                .unwrap_or(0);
            let highest = imported
                .notes
                .iter()
                .map(|note| note.pitch)
                .max()
                .unwrap_or(0);
            println!(
                "{} note(s) over {:.2} s from {} track(s), keys {lowest} to {highest}, channel(s) {}",
                imported.notes.len(),
                imported.seconds,
                imported.tracks,
                channels
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            for note in &imported.left_out {
                println!("note: {note}");
            }
        }
        "mp3" | "ogg" | "oga" | "flac" | "m4a" | "aac" | "mka" | "mkv" | "wav" => {
            let imported = audio::import(&source, &out)?;
            println!(
                "wrote {}: {} frames, {} channel(s) at {} Hz",
                imported.file.display(),
                imported.frames,
                imported.channels,
                imported.rate
            );
        }
        "svg" => {
            let imported = svg::import(&source, &out)?;
            for file in &imported.files {
                println!("wrote {}", file.display());
            }
            println!(
                "{} shape(s) of {} segment(s), {} by {} units",
                imported.shapes, imported.segments, imported.size.0, imported.size.1
            );
            for note in &imported.notes {
                println!("note: {note}");
            }
        }
        "ttf" | "otf" => {
            let imported = font::import(&source, &out, chars.as_deref())?;
            for file in &imported.files {
                println!("wrote {}", file.display());
            }
            println!(
                "{} glyph(s) of {} segment(s)",
                imported.glyphs, imported.segments
            );
            if !imported.missing.is_empty() {
                println!(
                    "note: the font lacks {}",
                    imported.missing.iter().collect::<String>()
                );
            }
            for note in &imported.notes {
                println!("note: {note}");
            }
        }
        "png" | "ppm" | "pgm" | "field" | "ktx2" | "dds" => {
            let imported = texture::import(
                &source,
                &out,
                &texture::Options {
                    format,
                    container,
                    generate_mips,
                    normal_map,
                    quality,
                    max_size,
                    channel,
                },
            )?;
            println!(
                "wrote {}: {}x{} ({} layer(s), {} mip(s), {}, {} bytes)",
                imported.file.display(),
                imported.width,
                imported.height,
                imported.layers,
                imported.mips,
                imported.format,
                imported.bytes
            );
        }
        "safetensors" => {
            let imported = safetensors::import(
                &source,
                &out,
                safetensors::SafeTensorsOptions {
                    f16_storage,
                    split: split_tensors,
                },
            )?;
            println!("wrote {}", imported.weights_file.display());
            println!("wrote {}", imported.manifest_file.display());
            for f in &imported.split_files {
                println!("wrote {}", f.display());
            }
            println!(
                "{} tensor(s), {} total scalar(s) ({})",
                imported.tensors.len(),
                imported.total_elements,
                if imported.f16_storage { "f16" } else { "f32" }
            );
        }
        "ply" => {
            let imported = ply::import(
                &source,
                &out,
                ply::PlyOptions {
                    raw_scale,
                    raw_opacity,
                },
            )?;
            println!("wrote {}", imported.file.display());
            let (lo, hi) = imported.bounds;
            println!(
                "{} Gaussian splat(s), bounds ({:.3}, {:.3}, {:.3}) to ({:.3}, {:.3}, {:.3}){}{}",
                imported.count,
                lo[0],
                lo[1],
                lo[2],
                hi[0],
                hi[1],
                hi[2],
                if imported.has_sh_dc {
                    ", SH-DC color"
                } else {
                    ""
                },
                if imported.has_rot_scale {
                    ", anisotropic covariance"
                } else {
                    ""
                }
            );
        }
        other => {
            return Err(format!(
                "`.{other}` is not a format import knows; models are .gltf/.glb, neural weights .safetensors, 3D Gaussian splats .ply, images .png/.ppm/.pgm, sounds .mp3/.ogg/.flac/.m4a/.aac/.mka/.wav, scores .mid, drawings .svg, fonts .ttf/.otf"
            ));
        }
    }
    Ok(())
}
