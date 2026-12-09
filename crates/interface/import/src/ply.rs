//! 3D Gaussian Splatting (`.ply`) importer (zero external dependencies).
//!
//! Reads standard 3DGS `.ply` point clouds (`binary_little_endian`,
//! `binary_big_endian`, or `ascii`) carrying position (`x, y, z`), log-scale
//! (`scale_0..2`), rotation quaternion (`rot_0..3`), logit opacity (`opacity`),
//! and Spherical Harmonics DC color (`f_dc_0..2`, or fallback RGB `red/green/blue`),
//! emitting one GPU-aligned `Rows<Gaussian3D>` `.field` matching
//! `packages/neural.entpkg/kernels/splat.ent`:
//!
//! - `pos_opacity: Vec4` (`[x, y, z, opacity]`)
//! - `scale_pad:   Vec4` (`[sx, sy, sz, 0.0]`)
//! - `rot:         Vec4` (`[qx, qy, qz, qw]` unit quaternion)
//! - `color_sh:    Vec4` (`[r, g, b, 1.0]` linear/display RGB in `[0, 1]`)

use std::path::{Path, PathBuf};

use entelechy_host::{Domain, FieldData, Scalar, Schema};

/// Standard 0th-order Spherical Harmonics basis constant `1 / (2 * sqrt(pi))`.
const SH_C0: f32 = 0.282_094_8;

/// One decoded 3D Gaussian splat matching `neural.entpkg`'s `Gaussian3D` layout.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gaussian3D {
    /// World-space center `(x, y, z)`.
    pub pos: [f32; 3],
    /// Linear opacity in `[0, 1]`.
    pub opacity: f32,
    /// Linear positive semi-axis scales `(sx, sy, sz)`.
    pub scale: [f32; 3],
    /// Normalized unit quaternion `(x, y, z, w)`.
    pub rot: [f32; 4],
    /// Base RGB color `(r, g, b)` decoded from `f_dc_0..2` or RGB properties.
    pub color: [f32; 3],
}

/// Options controlling `.ply` 3D Gaussian Splatting import.
#[derive(Clone, Copy, Debug, Default)]
pub struct PlyOptions {
    /// Treat `scale_0..2` as linear scales instead of standard 3DGS log-scales.
    pub raw_scale: bool,
    /// Treat `opacity` as linear `[0, 1]` instead of standard 3DGS logit-opacity.
    pub raw_opacity: bool,
}

/// Output produced by [`import`].
#[derive(Clone, Debug)]
pub struct ImportedPly {
    /// Written `<stem>.splats.field` path (`Rows<Gaussian3D>`, 16 floats/row).
    pub file: PathBuf,
    /// Number of 3D Gaussian splats imported.
    pub count: usize,
    /// Axis-aligned bounding box `(min, max)` of splat centers.
    pub bounds: ([f32; 3], [f32; 3]),
    /// Whether Spherical Harmonics DC coefficients (`f_dc_0..2`) were present.
    pub has_sh_dc: bool,
    /// Whether explicit 3DGS covariance properties (`scale_*`, `rot_*`) were present.
    pub has_rot_scale: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PlyFormat {
    Ascii,
    BinaryLe,
    BinaryBe,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PropType {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl PropType {
    fn parse(token: &str) -> Option<Self> {
        match token {
            "char" | "int8" => Some(Self::I8),
            "uchar" | "uint8" => Some(Self::U8),
            "short" | "int16" => Some(Self::I16),
            "ushort" | "uint16" => Some(Self::U16),
            "int" | "int32" => Some(Self::I32),
            "uint" | "uint32" => Some(Self::U32),
            "float" | "float32" => Some(Self::F32),
            "double" | "float64" => Some(Self::F64),
            _ => None,
        }
    }

    fn byte_len(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }
}

#[derive(Clone, Debug)]
struct Property {
    name: String,
    ty: PropType,
}

/// Parses a `.ply` byte buffer into [`Gaussian3D`] splats.
pub fn read(bytes: &[u8], options: PlyOptions) -> Result<(Vec<Gaussian3D>, bool, bool), String> {
    let header_end = find_header_end(bytes)
        .ok_or_else(|| "invalid .ply file: missing `end_header` terminator".to_owned())?;
    let header_text = std::str::from_utf8(&bytes[..header_end])
        .map_err(|e| format!(".ply header is not valid UTF-8: {e}"))?;

    let mut lines = header_text.lines();
    let first = lines.next().map(str::trim).unwrap_or("");
    if first != "ply" {
        return Err("file does not start with `ply` magic header".into());
    }

    let mut format = None;
    let mut vertex_count: Option<usize> = None;
    let mut in_vertex = false;
    let mut vertex_props: Vec<Property> = Vec::new();

    for raw_line in lines {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with("comment") || line.starts_with("obj_info") {
            continue;
        }
        if line == "end_header" {
            break;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts.as_slice() {
            ["format", "ascii", ..] => format = Some(PlyFormat::Ascii),
            ["format", "binary_little_endian", ..] => format = Some(PlyFormat::BinaryLe),
            ["format", "binary_big_endian", ..] => format = Some(PlyFormat::BinaryBe),
            ["element", "vertex", count] => {
                let n = count
                    .parse::<usize>()
                    .map_err(|_| format!("invalid vertex count `{count}` in .ply header"))?;
                vertex_count = Some(n);
                in_vertex = true;
            }
            ["element", _, _] => {
                in_vertex = false;
            }
            ["property", "list", ..] => {
                if in_vertex {
                    return Err("list properties on `vertex` elements are not supported".into());
                }
            }
            ["property", ty_tok, name] if in_vertex => {
                let ty = PropType::parse(ty_tok)
                    .ok_or_else(|| format!("unsupported .ply property type `{ty_tok}`"))?;
                vertex_props.push(Property {
                    name: (*name).to_owned(),
                    ty,
                });
            }
            _ => {}
        }
    }

    let format = format.ok_or_else(|| "missing `format` line in .ply header".to_owned())?;
    let count = vertex_count.ok_or_else(|| "missing `element vertex` in .ply header".to_owned())?;
    if vertex_props.is_empty() {
        return Err(".ply `vertex` element has no properties".into());
    }

    let find = |n: &str| vertex_props.iter().position(|p| p.name == n);
    let ix = find("x").ok_or_else(|| ".ply vertex missing `x`".to_owned())?;
    let iy = find("y").ok_or_else(|| ".ply vertex missing `y`".to_owned())?;
    let iz = find("z").ok_or_else(|| ".ply vertex missing `z`".to_owned())?;

    let is0 = find("scale_0");
    let is1 = find("scale_1");
    let is2 = find("scale_2");
    let has_rot_scale = is0.is_some() && is1.is_some() && is2.is_some();

    let ir0 = find("rot_0");
    let ir1 = find("rot_1");
    let ir2 = find("rot_2");
    let ir3 = find("rot_3");

    let iop = find("opacity").or_else(|| find("alpha"));
    let iop_is_logit = find("opacity").is_some() && !options.raw_opacity;

    let idc0 = find("f_dc_0");
    let idc1 = find("f_dc_1");
    let idc2 = find("f_dc_2");
    let has_sh_dc = idc0.is_some() && idc1.is_some() && idc2.is_some();

    let ired = find("red").or_else(|| find("r"));
    let igreen = find("green").or_else(|| find("g"));
    let iblue = find("blue").or_else(|| find("b"));
    let rgb_is_u8 = ired.is_some_and(|i| vertex_props[i].ty == PropType::U8);

    let payload = &bytes[header_end..];
    let mut splats = Vec::with_capacity(count);
    let mut row_vals = vec![0.0f32; vertex_props.len()];

    match format {
        PlyFormat::Ascii => {
            let body = std::str::from_utf8(payload)
                .map_err(|e| format!("ASCII .ply body is not valid UTF-8: {e}"))?;
            let mut body_lines = body.lines().filter(|l| !l.trim().is_empty());
            for row_idx in 0..count {
                let line = body_lines.next().ok_or_else(|| {
                    format!("ASCII .ply truncated at vertex {row_idx} of {count}")
                })?;
                let mut toks = line.split_whitespace();
                for (pi, slot) in row_vals.iter_mut().enumerate() {
                    let tok = toks.next().ok_or_else(|| {
                        format!(
                            "ASCII .ply vertex {row_idx} missing property `{}`",
                            vertex_props[pi].name
                        )
                    })?;
                    *slot = tok.parse::<f32>().map_err(|_| {
                        format!(
                            "ASCII .ply vertex {row_idx} invalid float `{tok}` for `{}`",
                            vertex_props[pi].name
                        )
                    })?;
                }
                splats.push(build_gaussian(
                    &row_vals,
                    ix,
                    iy,
                    iz,
                    (is0, is1, is2),
                    (ir0, ir1, ir2, ir3),
                    iop,
                    iop_is_logit,
                    (idc0, idc1, idc2),
                    (ired, igreen, iblue),
                    rgb_is_u8,
                    options.raw_scale,
                ));
            }
        }
        PlyFormat::BinaryLe | PlyFormat::BinaryBe => {
            let le = format == PlyFormat::BinaryLe;
            let stride: usize = vertex_props.iter().map(|p| p.ty.byte_len()).sum();
            let needed = count
                .checked_mul(stride)
                .ok_or_else(|| ".ply binary size overflows".to_owned())?;
            if payload.len() < needed {
                return Err(format!(
                    ".ply binary payload has {} bytes, need {needed} for {count} vertices",
                    payload.len()
                ));
            }
            let mut cursor = 0usize;
            for _ in 0..count {
                for (pi, prop) in vertex_props.iter().enumerate() {
                    let sz = prop.ty.byte_len();
                    row_vals[pi] = read_binary_prop(&payload[cursor..cursor + sz], prop.ty, le);
                    cursor += sz;
                }
                splats.push(build_gaussian(
                    &row_vals,
                    ix,
                    iy,
                    iz,
                    (is0, is1, is2),
                    (ir0, ir1, ir2, ir3),
                    iop,
                    iop_is_logit,
                    (idc0, idc1, idc2),
                    (ired, igreen, iblue),
                    rgb_is_u8,
                    options.raw_scale,
                ));
            }
        }
    }

    Ok((splats, has_sh_dc, has_rot_scale))
}

/// Converts a slice of [`Gaussian3D`] splats into a Host [`FieldData`]
/// matching `Rows<Gaussian3D>` (`16 * Float` per element).
pub fn field(splats: &[Gaussian3D]) -> Result<FieldData, String> {
    let schema = Schema::new(vec![Scalar::Float; 16]);
    let count = splats.len().max(1);
    let mut words = Vec::with_capacity(count * 16);
    if splats.is_empty() {
        words.resize(16, 0.0f32.to_bits());
    } else {
        for g in splats {
            let elems = [
                g.pos[0], g.pos[1], g.pos[2], g.opacity, g.scale[0], g.scale[1], g.scale[2], 0.0,
                g.rot[0], g.rot[1], g.rot[2], g.rot[3], g.color[0], g.color[1], g.color[2], 1.0,
            ];
            words.extend(elems.iter().map(|v| v.to_bits()));
        }
    }
    let domain = Domain::Rows(
        u32::try_from(count).map_err(|_| format!("splat count {count} exceeds u32 domain"))?,
    );
    FieldData::from_values(schema, domain, &words).map_err(|e| e.to_string())
}

/// Reads `path` (`.ply`) and writes `<stem>.splats.field` into `out_dir`.
pub fn import(path: &Path, out_dir: &Path, options: PlyOptions) -> Result<ImportedPly, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let (splats, has_sh_dc, has_rot_scale) = read(&bytes, options)?;
    let data = field(&splats)?;
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("scene")
        .to_owned();
    std::fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    let file = out_dir.join(format!("{stem}.splats.field"));
    std::fs::write(
        &file,
        entelechy_formats::file::encode_data_compressed(&data),
    )
    .map_err(|e| format!("{}: {e}", file.display()))?;

    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for g in &splats {
        for a in 0..3 {
            lo[a] = lo[a].min(g.pos[a]);
            hi[a] = hi[a].max(g.pos[a]);
        }
    }
    if splats.is_empty() {
        lo = [0.0; 3];
        hi = [0.0; 3];
    }

    Ok(ImportedPly {
        file,
        count: splats.len(),
        bounds: (lo, hi),
        has_sh_dc,
        has_rot_scale,
    })
}

/// Encodes [`Gaussian3D`] splats into a standard 3DGS `binary_little_endian`
/// `.ply` archive (with log-scales, logit opacity, `(w, x, y, z)` rotation, and
/// SH DC color).
pub fn encode_binary_le(splats: &[Gaussian3D]) -> Vec<u8> {
    let header = format!(
        "ply\n\
         format binary_little_endian 1.0\n\
         element vertex {}\n\
         property float x\n\
         property float y\n\
         property float z\n\
         property float f_dc_0\n\
         property float f_dc_1\n\
         property float f_dc_2\n\
         property float opacity\n\
         property float scale_0\n\
         property float scale_1\n\
         property float scale_2\n\
         property float rot_0\n\
         property float rot_1\n\
         property float rot_2\n\
         property float rot_3\n\
         end_header\n",
        splats.len()
    );
    let mut out = Vec::with_capacity(header.len() + splats.len() * 14 * 4);
    out.extend_from_slice(header.as_bytes());
    for g in splats {
        let op = g.opacity.clamp(1.0e-5, 1.0 - 1.0e-5);
        let logit_op = (op / (1.0 - op)).ln();
        let fields = [
            g.pos[0],
            g.pos[1],
            g.pos[2],
            (g.color[0] - 0.5) / SH_C0,
            (g.color[1] - 0.5) / SH_C0,
            (g.color[2] - 0.5) / SH_C0,
            logit_op,
            g.scale[0].max(1.0e-6).ln(),
            g.scale[1].max(1.0e-6).ln(),
            g.scale[2].max(1.0e-6).ln(),
            // Standard 3DGS PLY stores quaternion as (w, x, y, z) in rot_0..rot_3.
            g.rot[3],
            g.rot[0],
            g.rot[1],
            g.rot[2],
        ];
        for v in fields {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn build_gaussian(
    vals: &[f32],
    ix: usize,
    iy: usize,
    iz: usize,
    scales: (Option<usize>, Option<usize>, Option<usize>),
    rots: (Option<usize>, Option<usize>, Option<usize>, Option<usize>),
    iop: Option<usize>,
    iop_is_logit: bool,
    sh_dc: (Option<usize>, Option<usize>, Option<usize>),
    rgb: (Option<usize>, Option<usize>, Option<usize>),
    rgb_is_u8: bool,
    raw_scale: bool,
) -> Gaussian3D {
    let pos = [vals[ix], vals[iy], vals[iz]];
    let scale = match scales {
        (Some(a), Some(b), Some(c)) => {
            if raw_scale {
                [vals[a].max(1e-6), vals[b].max(1e-6), vals[c].max(1e-6)]
            } else {
                [
                    vals[a].clamp(-20.0, 10.0).exp(),
                    vals[b].clamp(-20.0, 10.0).exp(),
                    vals[c].clamp(-20.0, 10.0).exp(),
                ]
            }
        }
        _ => [0.02, 0.02, 0.02],
    };
    let rot = match rots {
        // Standard 3DGS PLY orders quaternion as (rot_0=w, rot_1=x, rot_2=y, rot_3=z).
        (Some(w), Some(x), Some(y), Some(z)) => {
            let (qx, qy, qz, qw) = (vals[x], vals[y], vals[z], vals[w]);
            let len = (qx * qx + qy * qy + qz * qz + qw * qw).sqrt();
            if len > 1.0e-8 && len.is_finite() {
                [qx / len, qy / len, qz / len, qw / len]
            } else {
                [0.0, 0.0, 0.0, 1.0]
            }
        }
        _ => [0.0, 0.0, 0.0, 1.0],
    };
    let opacity = match iop {
        Some(i) if iop_is_logit => 1.0 / (1.0 + (-vals[i].clamp(-20.0, 20.0)).exp()),
        Some(i) => vals[i].clamp(0.0, 1.0),
        None => 1.0,
    };
    let color = match sh_dc {
        (Some(a), Some(b), Some(c)) => [
            (0.5 + SH_C0 * vals[a]).clamp(0.0, 1.0),
            (0.5 + SH_C0 * vals[b]).clamp(0.0, 1.0),
            (0.5 + SH_C0 * vals[c]).clamp(0.0, 1.0),
        ],
        _ => match rgb {
            (Some(r), Some(g), Some(b)) => {
                let s = if rgb_is_u8 { 1.0 / 255.0 } else { 1.0 };
                [
                    (vals[r] * s).clamp(0.0, 1.0),
                    (vals[g] * s).clamp(0.0, 1.0),
                    (vals[b] * s).clamp(0.0, 1.0),
                ]
            }
            _ => [1.0, 1.0, 1.0],
        },
    };
    Gaussian3D {
        pos,
        opacity,
        scale,
        rot,
        color,
    }
}

fn find_header_end(bytes: &[u8]) -> Option<usize> {
    let needle = b"end_header";
    let limit = bytes.len().min(64 * 1024);
    for i in 0..limit.saturating_sub(needle.len()) {
        if &bytes[i..i + needle.len()] == needle {
            let after = i + needle.len();
            if after < bytes.len() && bytes[after] == b'\n' {
                return Some(after + 1);
            }
            if after + 1 < bytes.len() && bytes[after] == b'\r' && bytes[after + 1] == b'\n' {
                return Some(after + 2);
            }
        }
    }
    None
}

fn read_binary_prop(slice: &[u8], ty: PropType, le: bool) -> f32 {
    match ty {
        PropType::I8 => f32::from(slice[0] as i8),
        PropType::U8 => f32::from(slice[0]),
        PropType::I16 => {
            let b: [u8; 2] = slice.try_into().unwrap();
            f32::from(if le {
                i16::from_le_bytes(b)
            } else {
                i16::from_be_bytes(b)
            })
        }
        PropType::U16 => {
            let b: [u8; 2] = slice.try_into().unwrap();
            f32::from(if le {
                u16::from_le_bytes(b)
            } else {
                u16::from_be_bytes(b)
            })
        }
        PropType::I32 => {
            let b: [u8; 4] = slice.try_into().unwrap();
            (if le {
                i32::from_le_bytes(b)
            } else {
                i32::from_be_bytes(b)
            }) as f32
        }
        PropType::U32 => {
            let b: [u8; 4] = slice.try_into().unwrap();
            (if le {
                u32::from_le_bytes(b)
            } else {
                u32::from_be_bytes(b)
            }) as f32
        }
        PropType::F32 => {
            let b: [u8; 4] = slice.try_into().unwrap();
            if le {
                f32::from_le_bytes(b)
            } else {
                f32::from_be_bytes(b)
            }
        }
        PropType::F64 => {
            let b: [u8; 8] = slice.try_into().unwrap();
            (if le {
                f64::from_le_bytes(b)
            } else {
                f64::from_be_bytes(b)
            }) as f32
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_binary_3dgs_ply_and_reads_ascii_point_cloud() {
        let splats = vec![
            Gaussian3D {
                pos: [1.0, 2.0, -3.5],
                opacity: 0.85,
                scale: [0.05, 0.12, 0.08],
                rot: [0.0, 0.70710677, 0.0, 0.70710677],
                color: [0.9, 0.3, 0.1],
            },
            Gaussian3D {
                pos: [-0.5, 0.0, 1.25],
                opacity: 0.4,
                scale: [0.2, 0.2, 0.2],
                rot: [0.0, 0.0, 0.0, 1.0],
                color: [0.1, 0.8, 0.95],
            },
        ];

        let encoded = encode_binary_le(&splats);
        let dir = std::env::temp_dir().join(format!("entelechy-import-ply-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let ply_path = dir.join("cloud.ply");
        std::fs::write(&ply_path, &encoded).unwrap();

        let imported = import(&ply_path, &dir, PlyOptions::default()).expect("import binary ply");
        assert_eq!(imported.count, 2);
        assert!(imported.has_sh_dc);
        assert!(imported.has_rot_scale);

        let field_bytes = std::fs::read(&imported.file).unwrap();
        let data = entelechy_formats::file::decode(&field_bytes).unwrap();
        assert_eq!(data.domain(), Domain::Rows(2));
        assert_eq!(data.schema().scalars().len(), 16);
        let words: Vec<f32> = data.values().iter().map(|&w| f32::from_bits(w)).collect();
        // Verify splat 0 pos/opacity/scale/rot/color!
        assert!((words[0] - 1.0).abs() < 1e-5);
        assert!((words[3] - 0.85).abs() < 1e-4);
        assert!((words[4] - 0.05).abs() < 1e-4);
        assert!((words[9] - 0.70710677).abs() < 1e-4);
        assert!((words[11] - 0.70710677).abs() < 1e-4);
        assert!((words[12] - 0.9).abs() < 1e-4);
        assert!((words[13] - 0.3).abs() < 1e-4);

        // Also test ASCII point cloud `.ply` with uchar RGB.
        let ascii = "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n0.5 -1.0 2.0 255 128 0\n";
        let (parsed, has_sh, has_rs) = read(ascii.as_bytes(), PlyOptions::default()).unwrap();
        assert_eq!(parsed.len(), 1);
        assert!(!has_sh);
        assert!(!has_rs);
        assert!((parsed[0].pos[0] - 0.5).abs() < 1e-6);
        assert!((parsed[0].color[0] - 1.0).abs() < 1e-4);
        assert!((parsed[0].color[1] - 128.0 / 255.0).abs() < 1e-4);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
