//! The codecs importer, exporter and session share: PNG, PPM, WAV and
//! MIDI to and from Host Fields, a light's IES photometry to one, the
//! inflate PNG needs, base64, base122, and the layouts of a font's Fields.
//! [`read`] and [`encode`] choose by a file's extension. Each is pure
//! bytes in, bytes or a Field out, depending on the Host alone.
//!
//! A format belongs here when it decodes to a numerical Field, needs
//! nothing outside the workspace, and is read live as a scene input.
//! Application formats are read as bytes ([`read_bytes`]) and parsed by
//! a Kernel; the rest are converted by `entelechy-import` or a bridge.

#![warn(missing_docs)]

pub mod base122;
pub mod base64;
pub mod dct;
pub mod deflate;
pub mod directory;
pub mod file;
pub mod font;
pub mod ies;
pub mod inflate;
pub mod midi;
pub mod png;
pub mod ppm;
pub mod rig;
pub mod table;
pub mod texture;
pub mod wav;

use std::path::Path;

use entelechy_host::{BlockFormat, Domain, Encoding, FieldData, Scalar, Schema, Shape};

/// The extensions [`read`] and [`encode`] know, as an error names them.
const KNOWN: &str =
    "use .field, .png, .ktx2, .dds, .ppm, .pgm, .wav, .mid, or a data table, .csv or .json";

/// The formats a scene's input reads besides those [`encode`] writes.
const READ_TOO: &str = "or a light's photometry, .ies";

/// A picture's sample (`0..=1`, clamped) as the byte every 8-bit form of
/// it holds: what a PNG or PPM writes and the pointer a scene draws
/// shows.
pub fn byte(sample: f32) -> u8 {
    (sample.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// The frames a second a WAV is written at by default.
pub const DEFAULT_RATE: u32 = 48_000;

/// The quarter notes a minute a MIDI file is written at by default.
pub const DEFAULT_BEATS: f32 = 120.0;

/// The extensions [`encode`] writes.
pub const WRITTEN: [&str; 11] = [
    "field", "png", "ktx2", "dds", "ppm", "pgm", "wav", "mid", "midi", "csv", "json",
];

/// Whether [`encode`] writes a file of `path`'s extension; the error says
/// which extensions it writes.
pub fn writable(path: &Path) -> Result<(), String> {
    if WRITTEN.contains(&extension(path).as_str()) {
        return Ok(());
    }
    Err(format!(
        "{} names no format Entelechy writes; {KNOWN}",
        path.display()
    ))
}

/// A file's extension, lowercased; empty when it has none.
pub fn extension(path: &Path) -> String {
    path.extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default()
}

/// Reads a file as `Rows<Int>`, one byte (0 to 255) an element, for a
/// Kernel to parse.
pub fn read_bytes(path: &Path) -> Result<(FieldData, String), String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    decode_bytes(&bytes)
}

/// Bytes already read, as [`read_bytes`] takes a file's.
pub fn decode_bytes(bytes: &[u8]) -> Result<(FieldData, String), String> {
    if bytes.is_empty() {
        return Err("the file is empty; a Field has no empty extent".into());
    }
    let words: Vec<u32> = bytes.iter().map(|byte| u32::from(*byte)).collect();
    let data = FieldData::from_storage(
        Schema::new(vec![Scalar::Int]),
        Domain::Rows(words.len() as u32),
        words,
    )
    .map_err(|e| e.to_string())?;
    let detail = format!("{} byte(s)", bytes.len());
    Ok((data, detail))
}

/// Reads a file: `.field` as the Host writes it; `.png`, `.ppm`, `.pgm`
/// as a pixel grid, or a `Grid<Float>` of luminance when `want` says so;
/// `.wav` as rows of one or two floats; `.mid` as rows of
/// [`midi::Note`]; `.ies` as rows of candela a degree ([`ies`]). Returns the Field and a line describing it.
pub fn read(path: &Path, want: Option<&str>) -> Result<(FieldData, String), String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    decode(&bytes, path, want, usize::MAX)
}

/// Whether [`fits`] inspects the leading bytes of a file with `path`'s
/// extension before reading the rest. Formats that return `false` need no
/// separate header read.
pub fn needs_head_check(path: &Path) -> bool {
    matches!(extension(path).as_str(), "field" | "ktx2" | "dds")
}

/// Whether `start`, a file's first bytes, holds all its header says of
/// the Field it decodes to: always, but for a Field file whose header
/// runs past them.
pub fn header_whole(start: &[u8], path: &Path) -> bool {
    match extension(path).as_str() {
        "field" => crate::file::header_whole(start),
        "ktx2" | "dds" => start.len() >= crate::texture::HEADER_BYTES,
        _ => true,
    }
}

/// Whether the Field in a file `start` begins holds `words` words at
/// most, where its first bytes say (a `.field`'s whole header,
/// [`header_whole`]); a reader asks before it reads the rest.
pub fn fits(start: &[u8], path: &Path, words: usize) -> Result<(), String> {
    let ext = extension(path);
    let needed = match ext.as_str() {
        "field" => crate::file::words(start).map_err(|e| e.to_string())?,
        "ktx2" | "dds" => crate::texture::words(start, &ext)?,
        _ => return Ok(()),
    };
    if needed > words {
        return Err(entelechy_host::HostError::BudgetExceeded {
            requested: needed,
            available: words,
        }
        .to_string());
    }
    Ok(())
}

/// The line a Field read from a file is described by: its shape, its
/// count and its layout.
pub fn describe(data: &FieldData) -> String {
    format!(
        "{} {} {}",
        data.domain().shape(),
        data.domain().count(),
        data.schema()
    )
}

/// [`read`] on bytes already read; `path`'s extension names the format.
/// A compressed picture that would hold more than `words` words is
/// refused before it is inflated.
pub fn decode(
    bytes: &[u8],
    path: &Path,
    want: Option<&str>,
    words: usize,
) -> Result<(FieldData, String), String> {
    let gray = want.is_some_and(|ty| without_encoding(ty) == "Grid<Float>");
    match extension(path).as_str() {
        "field" => {
            fits(bytes, path, words)?;
            let data = crate::file::decode(bytes).map_err(|e| e.to_string())?;
            let detail = describe(&data);
            Ok((data, detail))
        }
        "png" => {
            let (data, detail) = if want.and_then(want_encoding) == Some(Encoding::Unorm8) {
                let data =
                    png::decode_field_unorm8(bytes, gray, words).map_err(|e| e.to_string())?;
                let wide = Schema::new(data.schema().scalars().to_vec());
                let detail = format!("{} {} {wide}", data.domain().shape(), data.domain().count());
                (data, detail)
            } else {
                let data = png::decode_field(bytes, gray, words).map_err(|e| e.to_string())?;
                let detail = describe(&data);
                (data, detail)
            };
            Ok((data, detail))
        }
        "ktx2" => {
            let data = texture::decode_ktx2(bytes, words)?;
            let fmt = data.blocks().map(|b| b.format().name()).unwrap_or("bc");
            let detail = format!("{} ({fmt})", describe(&data));
            Ok((data, detail))
        }
        "dds" => {
            let data = texture::decode_dds(bytes, words)?;
            let fmt = data.blocks().map(|b| b.format().name()).unwrap_or("bc");
            let detail = format!("{} ({fmt})", describe(&data));
            Ok((data, detail))
        }
        "ppm" | "pgm" => {
            let data = ppm::decode_field(bytes).map_err(|e| e.to_string())?;
            let data = if gray && data.schema().is_pixel() {
                let words = data
                    .storage()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|p| {
                        (f32::from_bits(p[0]) * 0.2126
                            + f32::from_bits(p[1]) * 0.7152
                            + f32::from_bits(p[2]) * 0.0722)
                            .to_bits()
                    })
                    .collect();
                FieldData::from_storage(Schema::new(vec![Scalar::Float]), data.domain(), words)
                    .map_err(|e| e.to_string())?
            } else {
                data
            };
            let detail = describe(&data);
            Ok((data, detail))
        }
        "wav" => {
            let sound = wav::decode(bytes).map_err(|e| e.to_string())?;
            let detail = format!("{} at {} Hz", describe(&sound.field), sound.rate);
            Ok((sound.field, detail))
        }
        "mid" | "midi" => {
            let song = midi::read(bytes)?;
            let data = midi::field(&song)?;
            let detail = format!("{} ({} track(s))", describe(&data), song.tracks);
            Ok((data, detail))
        }
        "ies" => {
            let profile = ies::read(bytes)?;
            let data = ies::field(&profile)?;
            let detail = format!(
                "{} (peak {} cd, {} plane(s))",
                describe(&data),
                profile.peak,
                profile.planes
            );
            Ok((data, detail))
        }
        "csv" | "json" => Err(format!(
            "{} is a data table: it is read as the Kernel reading it lays out its element, as a scene's input",
            path.display()
        )),
        _ => Err(format!("unknown Field file format; {KNOWN}, {READ_TOO}")),
    }
}

/// A `Rows<Int>` of bytes (0 to 255) as those bytes: the inverse of
/// [`read_bytes`].
pub fn encode_bytes(data: &FieldData) -> Result<Vec<u8>, String> {
    if data.schema().scalars() != [Scalar::Int] || data.domain().shape() != Shape::Rows {
        return Err(format!(
            "written as bytes, the output must be a Rows<Int>, not {} {}",
            data.domain().shape(),
            data.schema()
        ));
    }
    data.values()
        .iter()
        .enumerate()
        .map(|(row, word)| {
            u8::try_from(*word as i32).map_err(|_| {
                format!(
                    "row {row} holds {}, which is not a byte (0 to 255)",
                    *word as i32
                )
            })
        })
        .collect()
}

/// A Field as the file `extension` names. `rate` is a WAV's frames a
/// second or a MIDI file's quarter notes a minute; `names` the name of
/// each number of an element, as a data table's columns name them, which
/// only a table needs.
pub fn encode(
    data: &FieldData,
    extension: &str,
    rate: Option<u32>,
    names: Option<&[String]>,
) -> Result<Vec<u8>, EncodeError> {
    let unfit = |why: &'static str| Err(EncodeError::Unfit(why));
    let domain = data.domain();
    let floats = |words: &[u32]| -> Vec<f32> { words.iter().map(|w| f32::from_bits(*w)).collect() };
    match extension {
        "field" => Ok(crate::file::encode_data_compressed(data)),
        "csv" | "json" => {
            let names = names.ok_or(EncodeError::Unnamed)?;
            table::encode(data, names, extension).map_err(EncodeError::Table)
        }
        "ppm" => {
            if !data.schema().is_picture(domain) {
                return unfit("not a grid of pixels");
            }
            let Ok(image) = data.to_image() else {
                return unfit("not a grid of pixels");
            };
            Ok(ppm::encode(&image))
        }
        "pgm" => {
            if data.schema().value_words() != 1 || domain.shape() != Shape::Grid {
                return unfit("not a Grid<Float>");
            }
            Ok(ppm::encode_gray(
                domain.width(),
                domain.height(),
                &floats(&data.values()),
            ))
        }
        "png" => {
            if domain.shape() != Shape::Grid {
                return unfit("not a grid");
            }
            let schema = data.schema();
            let all_floats = schema.scalars().iter().all(|s| *s == Scalar::Float);
            let values = floats(&data.values());
            let pixels: Vec<[f32; 4]> = if schema.is_pixel() {
                values
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|p| [p[0], p[1], p[2], p[3]])
                    .collect()
            } else if all_floats && schema.value_words() == 3 {
                values
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|p| [p[0], p[1], p[2], 1.0])
                    .collect()
            } else if all_floats && schema.value_words() == 2 {
                values
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|p| [p[0], p[1], 0.0, 1.0])
                    .collect()
            } else if all_floats && schema.value_words() == 1 {
                values.iter().map(|v| [*v, *v, *v, 1.0]).collect()
            } else {
                return unfit("neither pixels nor a 1-, 2- or 3-channel float Grid");
            };
            Ok(png::encode(domain.width(), domain.height(), &pixels))
        }
        "ktx2" | "dds" => {
            if domain.shape() == Shape::Rows {
                return unfit("not a grid or volume");
            }
            let format = data
                .blocks()
                .map(|b| b.format())
                .or_else(|| BlockFormat::for_channels(data.schema().value_words()))
                .ok_or(EncodeError::Unfit(
                    "neither 1-, 2-, nor 4-channel float texels",
                ))?;
            let blocks = texture::compress_field(data, format)
                .map_err(|_| EncodeError::Unfit("not block-compressible"))?;
            let encoded = if extension == "ktx2" {
                texture::encode_ktx2(domain, &blocks)
            } else {
                texture::encode_dds(domain, &blocks)
            };
            encoded.map_err(|_| EncodeError::Unfit("not a valid compressed texture"))
        }
        "wav" => {
            let channels = data.schema().value_words();
            if domain.shape() != Shape::Rows || channels > 2 || data.schema().is_pixel() {
                return unfit("not rows of one or two floats");
            }
            Ok(wav::encode(
                &data.values(),
                channels,
                rate.unwrap_or(DEFAULT_RATE),
            ))
        }
        "mid" | "midi" => {
            if domain.shape() != Shape::Rows || data.schema() != &midi::schema() {
                return unfit("not rows of a note (start, duration, pitch, velocity, channel)");
            }
            let notes: Vec<midi::Note> = data
                .values()
                .chunks_exact(midi::schema().value_words())
                .map(midi::note)
                .collect();
            let beats = rate.map_or(DEFAULT_BEATS, |beats| beats as f32);
            Ok(midi::encode(&notes, beats))
        }
        _ => Err(EncodeError::Unknown),
    }
}

/// Why a Field was not encoded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EncodeError {
    /// The extension names no format here.
    Unknown,
    /// The Field does not fit the format; the words follow "it is".
    Unfit(&'static str),
    /// A data table was asked for without the names of its columns.
    Unnamed,
    /// The rows do not go into the table; why.
    Table(String),
}

impl std::fmt::Display for EncodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unknown => write!(f, "unknown Field file format; {KNOWN}"),
            Self::Unfit(why) => f.write_str(why),
            Self::Unnamed => f.write_str(
                "a data table's columns are named by the numbers of the element its Kernel declares, which the Field alone does not carry; write it from the scene (`--save`, an output `to`)",
            ),
            Self::Table(why) => f.write_str(why),
        }
    }
}

/// A port type with its storage encoding left out: `Grid<Float as
/// unorm8>` reads as `Grid<Float>`.
fn without_encoding(ty: &str) -> String {
    match ty.split_once(" as ") {
        Some((head, tail)) => format!("{head}{}", tail.find('>').map_or("", |at| &tail[at..])),
        None => ty.to_owned(),
    }
}

/// The narrow storage encoding named in a port type (`Grid<Vec4 as unorm8>`),
/// if any valid encoding is spelled.
fn want_encoding(ty: &str) -> Option<Encoding> {
    let name = ty
        .split_once(" as ")
        .and_then(|(_, tail)| tail.split('>').next())?;
    Encoding::parse(name.trim())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_encodes_two_and_three_channel_float_grids_and_rejects_int_grids() {
        let domain = Domain::Grid(2, 1);
        let vec2 = FieldData::from_values(
            Schema::new(vec![Scalar::Float, Scalar::Float]),
            domain,
            &[
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
            ],
        )
        .unwrap();
        let bytes = encode(&vec2, "png", None, None).unwrap();
        let decoded = png::decode(&bytes).unwrap();
        assert_eq!((decoded.width, decoded.height, decoded.channels), (2, 1, 4));
        assert_eq!(&decoded.samples[0..4], &[1.0, 0.0, 0.0, 1.0]);
        assert_eq!(&decoded.samples[4..8], &[0.0, 1.0, 0.0, 1.0]);

        let vec3 = FieldData::from_values(
            Schema::new(vec![Scalar::Float, Scalar::Float, Scalar::Float]),
            domain,
            &[
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                1.0f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
            ],
        )
        .unwrap();
        let bytes = encode(&vec3, "png", None, None).unwrap();
        let decoded = png::decode(&bytes).unwrap();
        assert_eq!(&decoded.samples[0..4], &[0.0, 0.0, 1.0, 1.0]);
        assert_eq!(&decoded.samples[4..8], &[1.0, 1.0, 0.0, 1.0]);

        let ivec2 = FieldData::from_values(
            Schema::new(vec![Scalar::Int, Scalar::Int]),
            domain,
            &[1, 2, 3, 4],
        )
        .unwrap();
        assert!(matches!(
            encode(&ivec2, "png", None, None),
            Err(EncodeError::Unfit(_))
        ));

        let (packed, detail) = decode(
            &bytes,
            Path::new("albedo.png"),
            Some("Grid<Vec4 as unorm8>"),
            usize::MAX,
        )
        .unwrap();
        assert_eq!(
            packed.schema().to_string(),
            "f:unorm8,f:unorm8,f:unorm8,f:unorm8"
        );
        assert_eq!(detail, "Grid 2 f,f,f,f");
    }
}
