//! A Field as a file: a text header naming shape, extent and layout,
//! then the elements as kept, little-endian: a word per scalar, fewer
//! bytes where the layout keeps a scalar narrow (`f:unorm8`).
//!
//! Version 1 stores raw little-endian element bytes verbatim:
//!
//! ```text
//! ENTELECHYFIELD 1
//! Grid 64 16 1 f,f,f,f
//! <width * height * depth * bytes-per-element bytes>
//! ```
//!
//! Version 2 names a lossless compression codec after the layout (`zlib`
//! or `shuffle+zlib`, the latter transposing each element's byte lanes
//! before zlib compression so exponents and repeated high bytes cluster):
//!
//! ```text
//! ENTELECHYFIELD 2
//! Rows 38253 1 1 f:f16,f:f16,f:f16 shuffle+zlib
//! <zlib stream>
//! ```

use std::fmt;

use entelechy_host::{Domain, FieldData, HostError, Schema, Shape};

/// How a Field file's element bytes are stored after its header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compression {
    /// Raw little-endian element bytes (`ENTELECHYFIELD 1`).
    None,
    /// Zlib-compressed raw element bytes (`ENTELECHYFIELD 2`, `zlib`).
    Zlib,
    /// Element-byte-transposed then zlib-compressed bytes (`ENTELECHYFIELD 2`, `shuffle+zlib`).
    ShuffleZlib,
    /// Frequency-domain 8x8 DCT + zlib texture payload (`ENTELECHYFIELD 2`, `dct+zlib`).
    DctZlib,
}

impl Compression {
    /// The codec token written at the end of an `ENTELECHYFIELD 2` header line.
    pub fn token(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Zlib => "zlib",
            Self::ShuffleZlib => "shuffle+zlib",
            Self::DctZlib => "dct+zlib",
        }
    }

    /// Parses an `ENTELECHYFIELD 2` codec token.
    fn parse(token: &str) -> Result<Self, FileError> {
        match token {
            "zlib" => Ok(Self::Zlib),
            "shuffle+zlib" => Ok(Self::ShuffleZlib),
            "dct+zlib" => Ok(Self::DctZlib),
            other => Err(FileError::Header(format!(
                "`{other}` is not a Field compression codec"
            ))),
        }
    }
}

/// Why bytes are not a Field file.
#[derive(Debug)]
pub enum FileError {
    /// The header is missing or malformed.
    Header(String),
    /// The body length differs from the header's count.
    Length {
        /// Bytes the header promises.
        expected: usize,
        /// Bytes the file holds.
        found: usize,
    },
    /// A compressed body could not be inflated.
    Inflate(String),
    /// The Host refused the Field.
    Host(HostError),
}

impl fmt::Display for FileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Header(message) => write!(f, "not a Field file: {message}"),
            Self::Length { expected, found } => {
                write!(
                    f,
                    "the header promises {expected} bytes, the file holds {found}"
                )
            }
            Self::Inflate(message) => write!(f, "compressed Field body is invalid: {message}"),
            Self::Host(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for FileError {}

const MAGIC_V1: &str = "ENTELECHYFIELD 1";
const MAGIC_V2: &str = "ENTELECHYFIELD 2";

/// Minimum raw byte length worth attempting lossless compression on.
const MIN_COMPRESS_BYTES: usize = 64;

/// Header bytes added by switching from `ENTELECHYFIELD 1` to `ENTELECHYFIELD 2`
/// with ` shuffle+zlib` (13 bytes); compressed payloads must beat this margin.
const COMPRESS_MARGIN_BYTES: usize = 16;

/// Transposes `raw` by byte lane across elements of `elem_bytes` bytes so
/// corresponding byte positions across adjacent elements sit contiguously.
pub fn shuffle_bytes(raw: &[u8], elem_bytes: usize) -> Vec<u8> {
    if elem_bytes <= 1 || raw.len() <= elem_bytes {
        return raw.to_vec();
    }
    let count = raw.len() / elem_bytes;
    let body = count * elem_bytes;
    let mut out = vec![0u8; raw.len()];
    for i in 0..count {
        let src = &raw[i * elem_bytes..(i + 1) * elem_bytes];
        for (b, &byte) in src.iter().enumerate() {
            out[b * count + i] = byte;
        }
    }
    if body < raw.len() {
        out[body..].copy_from_slice(&raw[body..]);
    }
    out
}

/// Inverse of [`shuffle_bytes`].
pub fn unshuffle_bytes(shuffled: &[u8], elem_bytes: usize) -> Vec<u8> {
    if elem_bytes <= 1 || shuffled.len() <= elem_bytes {
        return shuffled.to_vec();
    }
    let count = shuffled.len() / elem_bytes;
    let body = count * elem_bytes;
    let mut out = vec![0u8; shuffled.len()];
    for b in 0..elem_bytes {
        let plane = &shuffled[b * count..(b + 1) * count];
        for (i, &byte) in plane.iter().enumerate() {
            out[i * elem_bytes + b] = byte;
        }
    }
    if body < shuffled.len() {
        out[body..].copy_from_slice(&shuffled[body..]);
    }
    out
}

/// Attempts lossless compression of raw element bytes using `zlib` (for
/// 1-byte elements) or `shuffle+zlib` (for multi-byte elements). Returns
/// `(Compression::None, Vec::new())` when compression does not shrink the
/// payload past [`COMPRESS_MARGIN_BYTES`].
pub fn compress_payload(raw: &[u8], elem_bytes: usize) -> (Compression, Vec<u8>) {
    if raw.len() < MIN_COMPRESS_BYTES {
        return (Compression::None, Vec::new());
    }
    let (kind, compressed) = if elem_bytes <= 1 {
        (Compression::Zlib, crate::deflate::zlib(raw))
    } else {
        let shuffled = shuffle_bytes(raw, elem_bytes);
        (Compression::ShuffleZlib, crate::deflate::zlib(&shuffled))
    };
    if compressed.len().saturating_add(COMPRESS_MARGIN_BYTES) < raw.len() {
        (kind, compressed)
    } else {
        (Compression::None, Vec::new())
    }
}

/// Decodes a raw or compressed payload into `expected` element bytes.
pub fn decompress_payload(
    compression: Compression,
    payload: &[u8],
    expected: usize,
    elem_bytes: usize,
) -> Result<Vec<u8>, FileError> {
    match compression {
        Compression::None => {
            if payload.len() != expected {
                return Err(FileError::Length {
                    expected,
                    found: payload.len(),
                });
            }
            Ok(payload.to_vec())
        }
        Compression::Zlib => {
            let raw = crate::inflate::unzlib(payload, expected)
                .map_err(|e| FileError::Inflate(e.to_string()))?;
            if raw.len() != expected {
                return Err(FileError::Length {
                    expected,
                    found: raw.len(),
                });
            }
            Ok(raw)
        }
        Compression::ShuffleZlib => {
            let shuffled = crate::inflate::unzlib(payload, expected)
                .map_err(|e| FileError::Inflate(e.to_string()))?;
            if shuffled.len() != expected {
                return Err(FileError::Length {
                    expected,
                    found: shuffled.len(),
                });
            }
            Ok(unshuffle_bytes(&shuffled, elem_bytes))
        }
        Compression::DctZlib => Err(FileError::Inflate(
            "dct+zlib payloads decode through decode_body with schema and domain".into(),
        )),
    }
}

/// Extracts exact little-endian element bytes from packed word storage.
fn element_bytes_from_storage(schema: &Schema, domain: Domain, storage: &[u32]) -> Vec<u8> {
    let length = domain.count().saturating_mul(schema.element_bytes());
    let mut raw = Vec::with_capacity(length);
    raw.extend(
        storage
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .take(length),
    );
    raw
}

/// Packs raw little-endian element bytes into word storage, zero-padding the tail.
fn bytes_to_words(raw: &[u8]) -> Vec<u32> {
    let mut words = Vec::with_capacity(raw.len().div_ceil(4));
    let mut chunks = raw.chunks_exact(4);
    words.extend(
        chunks
            .by_ref()
            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])),
    );
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut word = [0u8; 4];
        word[..rem.len()].copy_from_slice(rem);
        words.push(u32::from_le_bytes(word));
    }
    words
}

/// Encodes a Field with its layout and extent, from its storage, as
/// uncompressed `ENTELECHYFIELD 1`.
pub fn encode(schema: &Schema, domain: Domain, storage: &[u32]) -> Vec<u8> {
    let mut bytes = format!(
        "{MAGIC_V1}\n{} {} {} {} {schema}\n",
        domain.shape(),
        domain.width(),
        domain.height(),
        domain.depth()
    )
    .into_bytes();
    let length = domain.count() * schema.element_bytes();
    bytes.extend(
        storage
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .take(length),
    );
    bytes
}

/// Encodes Field data as uncompressed `ENTELECHYFIELD 1`.
pub fn encode_data(data: &FieldData) -> Vec<u8> {
    encode(data.schema(), data.domain(), data.storage())
}

/// Encodes a Field using lossless `ENTELECHYFIELD 2` compression when it
/// shrinks the file, falling back to `ENTELECHYFIELD 1` for tiny or
/// incompressible Fields.
pub fn encode_compressed(schema: &Schema, domain: Domain, storage: &[u32]) -> Vec<u8> {
    let raw = element_bytes_from_storage(schema, domain, storage);
    let (compression, payload) = compress_payload(&raw, schema.element_bytes());
    match compression {
        Compression::None => {
            let mut bytes = format!(
                "{MAGIC_V1}\n{} {} {} {} {schema}\n",
                domain.shape(),
                domain.width(),
                domain.height(),
                domain.depth()
            )
            .into_bytes();
            bytes.extend_from_slice(&raw);
            bytes
        }
        kind => {
            let mut bytes = format!(
                "{MAGIC_V2}\n{} {} {} {} {schema} {}\n",
                domain.shape(),
                domain.width(),
                domain.height(),
                domain.depth(),
                kind.token()
            )
            .into_bytes();
            bytes.extend_from_slice(&payload);
            bytes
        }
    }
}

/// Encodes Field data with [`encode_compressed`].
pub fn encode_data_compressed(data: &FieldData) -> Vec<u8> {
    encode_compressed(data.schema(), data.domain(), data.storage())
}

/// Encodes interleaved `unorm8` 1-, 2-, or 4-channel texture pixels as a
/// compact frequency-domain `ENTELECHYFIELD 2` (`dct+zlib`) file.
pub fn encode_dct_unorm8(
    domain: Domain,
    ch: usize,
    pixels: &[u8],
    quality: u8,
    normal_map: bool,
    gpu_bc: bool,
) -> Result<Vec<u8>, FileError> {
    let schema = entelechy_host::BlockFormat::for_channels(ch)
        .ok_or_else(|| FileError::Header(format!("DCT requires 1, 2, or 4 channels, got {ch}")))?
        .schema();
    let payload = crate::dct::encode_unorm8(domain, ch, pixels, quality, normal_map, gpu_bc)
        .map_err(FileError::Header)?;
    let mut bytes = format!(
        "{MAGIC_V2}\n{} {} {} {} {schema} {}\n",
        domain.shape(),
        domain.width(),
        domain.height(),
        domain.depth(),
        Compression::DctZlib.token()
    )
    .into_bytes();
    bytes.extend_from_slice(&payload);
    Ok(bytes)
}

/// The words a Field file's elements take, from its first bytes: what a
/// reader checks against its room before it reads the rest.
pub fn words(start: &[u8]) -> Result<usize, FileError> {
    let (schema, domain, _, _) = header(start)?;
    Ok(domain
        .count()
        .saturating_mul(schema.element_bytes())
        .div_ceil(4))
}

/// The bytes first read for a Field file's header; a header longer than
/// these (a wide layout's) is read further ([`header_whole`]).
pub const HEADER_BYTES: usize = 256;

/// Whether `start`, a Field file's first bytes, holds its header whole.
pub fn header_whole(start: &[u8]) -> bool {
    start.iter().filter(|b| **b == b'\n').take(2).count() == 2
}

/// A Field file's layout and extent, and the byte its elements start at,
/// from its first bytes (its whole header, [`header_whole`]).
pub fn layout(start: &[u8]) -> Result<(Schema, Domain, usize), FileError> {
    let (schema, domain, _, from) = header(start)?;
    Ok((schema, domain, from))
}

/// A Field file's layout, extent, compression codec, and body start offset,
/// from its first bytes (its whole header, [`header_whole`]).
pub fn header_info(start: &[u8]) -> Result<(Schema, Domain, Compression, usize), FileError> {
    header(start)
}

/// A Field file's Field from its elements read as little-endian words
/// ([`layout`] says from where), the last padded with zeros, and how
/// many bytes they were.
pub fn from_words(
    schema: Schema,
    domain: Domain,
    words: Vec<u32>,
    bytes: usize,
) -> Result<FieldData, FileError> {
    let expected = domain
        .count()
        .checked_mul(schema.element_bytes())
        .ok_or_else(|| FileError::Header("the Field size overflows".into()))?;
    if bytes != expected {
        return Err(FileError::Length {
            expected,
            found: bytes,
        });
    }
    FieldData::from_storage(schema, domain, words).map_err(FileError::Host)
}

/// Decodes a Field body given its parsed header metadata (raw or compressed).
/// `dct+zlib` bodies decode to plain `unorm8` storage; use
/// [`decode_body_for_runtime`] when loading into a live scene to promote
/// GPU-marked textures straight into mipmapped hardware BC blocks.
pub fn decode_body(
    schema: Schema,
    domain: Domain,
    compression: Compression,
    body: &[u8],
) -> Result<FieldData, FileError> {
    decode_body_inner(schema, domain, compression, body, false)
}

/// Decodes a Field body for live runtime playback, promoting `dct+zlib`
/// textures marked with [`crate::dct::FLAG_GPU_BC`] straight into mipmapped
/// hardware block-compressed storage (`BC4`/`BC5`/`BC7`).
pub fn decode_body_for_runtime(
    schema: Schema,
    domain: Domain,
    compression: Compression,
    body: &[u8],
) -> Result<FieldData, FileError> {
    decode_body_inner(schema, domain, compression, body, true)
}

fn decode_body_inner(
    schema: Schema,
    domain: Domain,
    compression: Compression,
    body: &[u8],
    promote_bc: bool,
) -> Result<FieldData, FileError> {
    if compression == Compression::DctZlib {
        return crate::dct::decode_field(schema, domain, body, promote_bc)
            .map_err(FileError::Inflate);
    }
    let expected = domain
        .count()
        .checked_mul(schema.element_bytes())
        .ok_or_else(|| FileError::Header("the Field size overflows".into()))?;
    let storage = match compression {
        Compression::None => {
            if body.len() != expected {
                return Err(FileError::Length {
                    expected,
                    found: body.len(),
                });
            }
            bytes_to_words(body)
        }
        kind => {
            let raw = decompress_payload(kind, body, expected, schema.element_bytes())?;
            bytes_to_words(&raw)
        }
    };
    FieldData::from_storage(schema, domain, storage).map_err(FileError::Host)
}

/// Decodes a Field file (`ENTELECHYFIELD 1` or `ENTELECHYFIELD 2`).
pub fn decode(bytes: &[u8]) -> Result<FieldData, FileError> {
    let (schema, domain, compression, start) = header(bytes)?;
    decode_body(schema, domain, compression, &bytes[start..])
}

/// A Field file's layout, extent, compression, and where its body starts.
fn header(bytes: &[u8]) -> Result<(Schema, Domain, Compression, usize), FileError> {
    let header_end = |from: usize| -> Result<usize, FileError> {
        bytes[from..]
            .iter()
            .position(|b| *b == b'\n')
            .map(|p| from + p)
            .ok_or_else(|| FileError::Header("the header has no end".into()))
    };
    let first = header_end(0)?;
    let magic = &bytes[..first];
    let version = if magic == MAGIC_V1.as_bytes() {
        1u8
    } else if magic == MAGIC_V2.as_bytes() {
        2u8
    } else {
        return Err(FileError::Header(format!(
            "expected `{MAGIC_V1}` or `{MAGIC_V2}` first"
        )));
    };
    let second = header_end(first + 1)?;
    let line = String::from_utf8_lossy(&bytes[first + 1..second]);
    let mut parts = line.split_whitespace();
    let mut next = |what: &str| {
        parts
            .next()
            .ok_or_else(|| FileError::Header(format!("the header lacks {what}")))
    };
    let shape = next("a shape")?;
    let number = |text: &str| -> Result<u32, FileError> {
        text.parse::<u32>()
            .map_err(|_| FileError::Header(format!("`{text}` is not a whole number")))
    };
    let width = number(next("a width")?)?;
    let height = number(next("a height")?)?;
    let depth = number(next("a depth")?)?;
    let schema = next("a layout")?
        .parse::<Schema>()
        .map_err(FileError::Header)?;
    let compression = if version == 1 {
        Compression::None
    } else {
        Compression::parse(next("a compression codec")?)?
    };
    if let Some(extra) = parts.next() {
        return Err(FileError::Header(format!(
            "unexpected token `{extra}` in header"
        )));
    }
    let domain = if shape == Shape::Rows.to_string() {
        Domain::Rows(width)
    } else if shape == Shape::Grid.to_string() {
        Domain::Grid(width, height)
    } else if shape == Shape::Volume.to_string() {
        Domain::Volume(width, height, depth)
    } else {
        return Err(FileError::Header(format!("`{shape}` is not a shape")));
    };
    Ok((schema, domain, compression, second + 1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Scalar;

    #[test]
    fn the_words_a_field_takes_are_read_from_its_header_alone() {
        let schema = Schema::new(vec![Scalar::Float; 2])
            .with_encoding(entelechy_host::Encoding::Unorm8)
            .unwrap();
        let bytes = encode(&schema, Domain::Rows(3), &[0, 0]);
        // Six bytes of elements are two words, known from the header.
        assert_eq!(words(&bytes[..bytes.len() - 6]).unwrap(), 2);
        let big = format!("{MAGIC_V1}\nRows 1000000000 1 1 f\n");
        assert_eq!(words(big.as_bytes()).unwrap(), 1_000_000_000);
        let refused = crate::fits(big.as_bytes(), std::path::Path::new("a.field"), 1 << 20);
        assert!(refused.unwrap_err().contains("requested 1000000000 words"));
        let big_v2 = format!("{MAGIC_V2}\nRows 1000000000 1 1 f shuffle+zlib\n");
        assert_eq!(words(big_v2.as_bytes()).unwrap(), 1_000_000_000);
        let refused_v2 = crate::fits(big_v2.as_bytes(), std::path::Path::new("a.field"), 1 << 20);
        assert!(
            refused_v2
                .unwrap_err()
                .contains("requested 1000000000 words")
        );
    }

    #[test]
    fn a_field_round_trips_through_its_file() {
        let schema = Schema::new(vec![Scalar::Float, Scalar::Int]);
        let words = vec![
            1.5f32.to_bits(),
            7,
            0.0f32.to_bits(),
            u32::MAX,
            2.0f32.to_bits(),
            3,
        ];
        let bytes = encode(&schema, Domain::Volume(1, 3, 1), &words);
        assert!(bytes.starts_with(b"ENTELECHYFIELD 1\nVolume 1 3 1 f,i\n"));
        let data = decode(&bytes).unwrap();
        assert_eq!(data.domain(), Domain::Volume(1, 3, 1));
        assert_eq!(data.schema(), &schema);
        assert_eq!(data.storage(), &words[..]);
        assert!(matches!(decode(b"PNG"), Err(FileError::Header(_))));
        assert!(matches!(
            decode(&bytes[..bytes.len() - 4]),
            Err(FileError::Length {
                expected: 24,
                found: 20
            })
        ));
    }

    #[test]
    fn a_narrow_field_keeps_its_bytes_in_its_file() {
        // Three elements of two unorm8 floats: six bytes in two words.
        let schema = Schema::new(vec![Scalar::Float; 2])
            .with_encoding(entelechy_host::Encoding::Unorm8)
            .unwrap();
        let values: Vec<u32> = [0.0f32, 1.0, 0.5, 0.25, 1.0, 0.0]
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let data = FieldData::from_values(schema.clone(), Domain::Rows(3), &values).unwrap();
        assert_eq!(data.storage().len(), 2);
        let bytes = encode_data(&data);
        let header = b"ENTELECHYFIELD 1\nRows 3 1 1 f:unorm8,f:unorm8\n";
        assert!(bytes.starts_with(header));
        assert_eq!(&bytes[header.len()..], &[0, 255, 128, 64, 255, 0]);
        let back = decode(&bytes).unwrap();
        assert_eq!(back, data);
        assert_eq!(
            back.element(1).unwrap()[1],
            entelechy_host::Encoding::Unorm8.decode(Scalar::Float, 64)
        );
    }

    #[test]
    fn compressed_fields_round_trip_and_shrink_repetitive_data() {
        // Multi-byte structured rows (uses shuffle+zlib).
        let schema: Schema = "f:f16,f:f16,f:f16,i:u16".parse().unwrap();
        let mut values = Vec::new();
        for i in 0..512u32 {
            values.push((i as f32 * 0.01).to_bits());
            values.push(((i as f32 * 0.02).sin()).to_bits());
            values.push((1.0f32).to_bits());
            values.push(i % 16);
        }
        let data = FieldData::from_values(schema, Domain::Rows(512), &values).unwrap();
        let raw = encode_data(&data);
        let packed = encode_data_compressed(&data);
        assert!(
            packed.starts_with(
                b"ENTELECHYFIELD 2\nRows 512 1 1 f:f16,f:f16,f:f16,i:u16 shuffle+zlib\n"
            )
        );
        assert!(
            packed.len() * 2 < raw.len(),
            "packed {} vs raw {}",
            packed.len(),
            raw.len()
        );
        assert_eq!(decode(&packed).unwrap(), data);

        // Single-byte narrow rows (uses plain zlib).
        let byte_schema: Schema = "i:u8".parse().unwrap();
        let byte_vals: Vec<u32> = (0..1024).map(|i| (i / 64) as u32).collect();
        let byte_data =
            FieldData::from_values(byte_schema, Domain::Rows(1024), &byte_vals).unwrap();
        let byte_packed = encode_data_compressed(&byte_data);
        assert!(byte_packed.starts_with(b"ENTELECHYFIELD 2\nRows 1024 1 1 i:u8 zlib\n"));
        assert!(byte_packed.len() < 128, "byte_packed {}", byte_packed.len());
        assert_eq!(decode(&byte_packed).unwrap(), byte_data);

        // Tiny fields fall back cleanly to v1.
        let tiny = FieldData::from_values(
            Schema::new(vec![Scalar::Float]),
            Domain::Rows(2),
            &[1.0f32.to_bits(), 2.0f32.to_bits()],
        )
        .unwrap();
        let tiny_packed = encode_data_compressed(&tiny);
        assert!(tiny_packed.starts_with(b"ENTELECHYFIELD 1\n"));
        assert_eq!(decode(&tiny_packed).unwrap(), tiny);

        // Corrupted compressed payload is refused cleanly.
        let mut broken = packed.clone();
        let last = broken.len() - 1;
        broken[last] ^= 0xFF;
        assert!(matches!(decode(&broken), Err(FileError::Inflate(_))));
    }
}
