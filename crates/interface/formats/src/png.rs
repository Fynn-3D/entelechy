//! PNG as Fields: decodes to a pixel grid or a `Grid<Float>` of samples
//! (bit depths 1 to 16, every color type, palettes; interlaced files are
//! refused); encodes a pixel grid.

use std::borrow::Cow;
use std::fmt;

use entelechy_host::{Domain, Encoding, FieldData, HostError, Scalar, Schema};

use crate::deflate::zlib;
use crate::inflate::{InflateError, unzlib};

/// Why bytes are not a PNG the Host can take.
#[derive(Debug)]
pub enum PngError {
    /// The file is malformed or uses an unsupported feature.
    Format(String),
    /// The compressed data is broken.
    Inflate(InflateError),
    /// The Host refused the Field.
    Host(HostError),
}

impl fmt::Display for PngError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Format(message) => write!(f, "not a PNG the Host can read: {message}"),
            Self::Inflate(error) => write!(f, "{error}"),
            Self::Host(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for PngError {}

/// A decoded PNG: samples in `0..=1`, `channels` per pixel (1 gray,
/// 2 gray+alpha, 3 RGB, 4 RGBA).
pub struct Decoded {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Samples per pixel.
    pub channels: usize,
    /// Samples row by row.
    pub samples: Vec<f32>,
}

/// Precomputed slicing-by-4 IEEE 802.3 CRC-32 lookup tables.
const CRC32_TABLES: [[u32; 256]; 4] = {
    let mut t = [[0u32; 256]; 4];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut bit = 0;
        while bit < 8 {
            c = if c & 1 != 0 {
                (c >> 1) ^ 0xedb8_8320
            } else {
                c >> 1
            };
            bit += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut k = 1;
    while k < 4 {
        let mut i = 0;
        while i < 256 {
            let prev = t[k - 1][i];
            t[k][i] = (prev >> 8) ^ t[0][(prev & 0xff) as usize];
            i += 1;
        }
        k += 1;
    }
    t
};

/// Exact `(i as f32) / 255.0` lookup table for 8-bit samples.
const U8_TO_F32: [f32; 256] = {
    let mut table = [0.0f32; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = (i as f32) / 255.0;
        i += 1;
    }
    table
};

/// CRC-32 as PNG uses it.
pub fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    let (chunks, rem) = bytes.as_chunks::<4>();
    for chunk in chunks {
        let word = crc ^ u32::from_le_bytes(*chunk);
        crc = CRC32_TABLES[3][(word & 0xff) as usize]
            ^ CRC32_TABLES[2][((word >> 8) & 0xff) as usize]
            ^ CRC32_TABLES[1][((word >> 16) & 0xff) as usize]
            ^ CRC32_TABLES[0][(word >> 24) as usize];
    }
    for &byte in rem {
        crc = (crc >> 8) ^ CRC32_TABLES[0][((crc ^ byte as u32) & 0xff) as usize];
    }
    !crc
}

/// Decodes a PNG to samples.
pub fn decode(bytes: &[u8]) -> Result<Decoded, PngError> {
    decode_within(bytes, usize::MAX)
}

/// Validated PNG chunks and inflated scanline data, ready for streaming
/// row-by-row unfiltering and conversion.
struct InflatedPng {
    width: u32,
    height: u32,
    depth: u8,
    color: u8,
    channels: usize,
    out_channels: usize,
    stride: usize,
    bpp: usize,
    palette: Vec<[u8; 3]>,
    alpha: Vec<u8>,
    raw: Vec<u8>,
}

fn parse_and_inflate(bytes: &[u8], most_pixels: usize) -> Result<InflatedPng, PngError> {
    let format = |message: &str| PngError::Format(message.to_owned());
    if bytes.len() < 8 || &bytes[..8] != b"\x89PNG\r\n\x1a\n" {
        return Err(format("missing signature"));
    }
    let mut position = 8;
    let mut header: Option<(u32, u32, u8, u8)> = None;
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut alpha: Vec<u8> = Vec::new();
    let mut idat: Option<Cow<'_, [u8]>> = None;
    loop {
        let head = bytes
            .get(position..position + 8)
            .ok_or_else(|| format("chunk header ends early"))?;
        let length = u32::from_be_bytes([head[0], head[1], head[2], head[3]]) as usize;
        let kind = &head[4..8];
        let body = bytes
            .get(position + 8..position + 8 + length)
            .ok_or_else(|| format("chunk ends early"))?;
        let crc = bytes
            .get(position + 8 + length..position + 12 + length)
            .ok_or_else(|| format("chunk crc ends early"))?;
        if crc32(&bytes[position + 4..position + 8 + length])
            != u32::from_be_bytes([crc[0], crc[1], crc[2], crc[3]])
        {
            return Err(format("chunk crc mismatch"));
        }
        match kind {
            b"IHDR" => {
                if body.len() != 13 {
                    return Err(format("IHDR length"));
                }
                let width = u32::from_be_bytes([body[0], body[1], body[2], body[3]]);
                let height = u32::from_be_bytes([body[4], body[5], body[6], body[7]]);
                if body[12] != 0 {
                    return Err(format("interlaced; export it without interlacing"));
                }
                header = Some((width, height, body[8], body[9]));
            }
            b"PLTE" => {
                palette = body
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|c| [c[0], c[1], c[2]])
                    .collect()
            }
            b"tRNS" => alpha = body.to_vec(),
            b"IDAT" => match &mut idat {
                None => idat = Some(Cow::Borrowed(body)),
                Some(existing) => existing.to_mut().extend_from_slice(body),
            },
            b"IEND" => break,
            _ => {}
        }
        position += 12 + length;
    }
    let (width, height, depth, color) = header.ok_or_else(|| format("no IHDR"))?;
    let channels = match color {
        0 => 1,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        _ => return Err(format("color type")),
    };
    if !matches!(depth, 1 | 2 | 4 | 8 | 16) || (depth < 8 && !matches!(color, 0 | 3)) {
        return Err(format("bit depth"));
    }
    let pixels = (width as usize).saturating_mul(height as usize);
    if pixels > most_pixels {
        return Err(PngError::Format(format!(
            "{width}x{height} pixels, past the room for {most_pixels}"
        )));
    }
    let bits_per_pixel = channels * depth as usize;
    let stride = (width as usize * bits_per_pixel).div_ceil(8);
    let bpp = bits_per_pixel.div_ceil(8);
    let expected = (stride + 1) * height as usize;
    let compressed = idat.as_deref().unwrap_or(&[]);
    let raw = unzlib(compressed, expected).map_err(PngError::Inflate)?;
    if raw.len() != expected {
        return Err(format("image data length"));
    }
    let out_channels = if color == 3 {
        if alpha.is_empty() { 3 } else { 4 }
    } else {
        channels
    };
    Ok(InflatedPng {
        width,
        height,
        depth,
        color,
        channels,
        out_channels,
        stride,
        bpp,
        palette,
        alpha,
        raw,
    })
}

#[inline(always)]
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let (a, b, c) = (a as i32, b as i32, c as i32);
    let pa = (b - c).abs();
    let pb = (a - c).abs();
    let pc = (a + b - 2 * c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

/// Unfilters one scanline `line` against the previously unfiltered `prev`
/// row (all zeros for row 0) into `cur`.
fn unfilter_row(
    filter: u8,
    line: &[u8],
    prev: &[u8],
    cur: &mut [u8],
    bpp: usize,
) -> Result<(), PngError> {
    let stride = cur.len();
    match filter {
        0 => cur.copy_from_slice(line),
        1 => match bpp {
            4 => {
                let mut a = [0u8; 4];
                for (dst, src) in cur
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(line.as_chunks::<4>().0.iter())
                {
                    a[0] = src[0].wrapping_add(a[0]);
                    a[1] = src[1].wrapping_add(a[1]);
                    a[2] = src[2].wrapping_add(a[2]);
                    a[3] = src[3].wrapping_add(a[3]);
                    dst.copy_from_slice(&a);
                }
            }
            3 => {
                let mut a = [0u8; 3];
                for (dst, src) in cur
                    .as_chunks_mut::<3>()
                    .0
                    .iter_mut()
                    .zip(line.as_chunks::<3>().0.iter())
                {
                    a[0] = src[0].wrapping_add(a[0]);
                    a[1] = src[1].wrapping_add(a[1]);
                    a[2] = src[2].wrapping_add(a[2]);
                    dst.copy_from_slice(&a);
                }
            }
            1 => {
                let mut a = 0u8;
                for (dst, &src) in cur.iter_mut().zip(line) {
                    a = src.wrapping_add(a);
                    *dst = a;
                }
            }
            _ => {
                let head = bpp.min(stride);
                cur[..head].copy_from_slice(&line[..head]);
                for x in head..stride {
                    cur[x] = line[x].wrapping_add(cur[x - bpp]);
                }
            }
        },
        2 => {
            for ((dst, &src), &b) in cur.iter_mut().zip(line).zip(prev) {
                *dst = src.wrapping_add(b);
            }
        }
        3 => match bpp {
            4 => {
                let mut a = [0u8; 4];
                for ((dst, src), up) in cur
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(line.as_chunks::<4>().0.iter())
                    .zip(prev.as_chunks::<4>().0.iter())
                {
                    a[0] = src[0].wrapping_add(((a[0] as u16 + up[0] as u16) >> 1) as u8);
                    a[1] = src[1].wrapping_add(((a[1] as u16 + up[1] as u16) >> 1) as u8);
                    a[2] = src[2].wrapping_add(((a[2] as u16 + up[2] as u16) >> 1) as u8);
                    a[3] = src[3].wrapping_add(((a[3] as u16 + up[3] as u16) >> 1) as u8);
                    dst.copy_from_slice(&a);
                }
            }
            3 => {
                let mut a = [0u8; 3];
                for ((dst, src), up) in cur
                    .as_chunks_mut::<3>()
                    .0
                    .iter_mut()
                    .zip(line.as_chunks::<3>().0.iter())
                    .zip(prev.as_chunks::<3>().0.iter())
                {
                    a[0] = src[0].wrapping_add(((a[0] as u16 + up[0] as u16) >> 1) as u8);
                    a[1] = src[1].wrapping_add(((a[1] as u16 + up[1] as u16) >> 1) as u8);
                    a[2] = src[2].wrapping_add(((a[2] as u16 + up[2] as u16) >> 1) as u8);
                    dst.copy_from_slice(&a);
                }
            }
            1 => {
                let mut a = 0u8;
                for ((dst, &src), &b) in cur.iter_mut().zip(line).zip(prev) {
                    a = src.wrapping_add(((a as u16 + b as u16) >> 1) as u8);
                    *dst = a;
                }
            }
            _ => {
                let head = bpp.min(stride);
                for x in 0..head {
                    cur[x] = line[x].wrapping_add(prev[x] >> 1);
                }
                for x in head..stride {
                    cur[x] =
                        line[x].wrapping_add(((cur[x - bpp] as u16 + prev[x] as u16) >> 1) as u8);
                }
            }
        },
        4 => match bpp {
            4 => {
                let mut a = [0u8; 4];
                let mut c = [0u8; 4];
                for ((dst, src), up) in cur
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(line.as_chunks::<4>().0.iter())
                    .zip(prev.as_chunks::<4>().0.iter())
                {
                    a[0] = src[0].wrapping_add(paeth(a[0], up[0], c[0]));
                    a[1] = src[1].wrapping_add(paeth(a[1], up[1], c[1]));
                    a[2] = src[2].wrapping_add(paeth(a[2], up[2], c[2]));
                    a[3] = src[3].wrapping_add(paeth(a[3], up[3], c[3]));
                    c.copy_from_slice(up);
                    dst.copy_from_slice(&a);
                }
            }
            3 => {
                let mut a = [0u8; 3];
                let mut c = [0u8; 3];
                for ((dst, src), up) in cur
                    .as_chunks_mut::<3>()
                    .0
                    .iter_mut()
                    .zip(line.as_chunks::<3>().0.iter())
                    .zip(prev.as_chunks::<3>().0.iter())
                {
                    a[0] = src[0].wrapping_add(paeth(a[0], up[0], c[0]));
                    a[1] = src[1].wrapping_add(paeth(a[1], up[1], c[1]));
                    a[2] = src[2].wrapping_add(paeth(a[2], up[2], c[2]));
                    c.copy_from_slice(up);
                    dst.copy_from_slice(&a);
                }
            }
            1 => {
                let mut a = 0u8;
                let mut c = 0u8;
                for ((dst, &src), &b) in cur.iter_mut().zip(line).zip(prev) {
                    a = src.wrapping_add(paeth(a, b, c));
                    c = b;
                    *dst = a;
                }
            }
            _ => {
                let head = bpp.min(stride);
                for x in 0..head {
                    cur[x] = line[x].wrapping_add(prev[x]);
                }
                for x in head..stride {
                    cur[x] = line[x].wrapping_add(paeth(cur[x - bpp], prev[x], prev[x - bpp]));
                }
            }
        },
        _ => return Err(PngError::Format("filter type".to_owned())),
    }
    Ok(())
}

/// Expands one unfiltered scanline `row` into `out_channels` float samples per pixel.
fn row_to_samples(png: &InflatedPng, row: &[u8], out: &mut Vec<f32>) -> Result<(), PngError> {
    if png.depth == 8 {
        if png.color == 3 {
            let has_alpha = png.out_channels == 4;
            for &idx in &row[..png.width as usize] {
                let entry = png
                    .palette
                    .get(idx as usize)
                    .ok_or_else(|| PngError::Format("palette index".to_owned()))?;
                out.push(U8_TO_F32[entry[0] as usize]);
                out.push(U8_TO_F32[entry[1] as usize]);
                out.push(U8_TO_F32[entry[2] as usize]);
                if has_alpha {
                    let a = png.alpha.get(idx as usize).copied().unwrap_or(255);
                    out.push(U8_TO_F32[a as usize]);
                }
            }
        } else {
            out.extend(row.iter().map(|&b| U8_TO_F32[b as usize]));
        }
        return Ok(());
    }
    let max = ((1u32 << png.depth) - 1) as f32;
    let width = png.width as usize;
    let channels = png.channels;
    for x in 0..width {
        for channel in 0..channels {
            let index = x * channels + channel;
            let value: u32 = match png.depth {
                16 => u16::from_be_bytes([row[index * 2], row[index * 2 + 1]]) as u32,
                d => {
                    let bit = index * d as usize;
                    ((row[bit / 8] >> (8 - d as usize - bit % 8)) & ((1 << d) - 1)) as u32
                }
            };
            if png.color == 3 {
                let entry = png
                    .palette
                    .get(value as usize)
                    .ok_or_else(|| PngError::Format("palette index".to_owned()))?;
                out.push(U8_TO_F32[entry[0] as usize]);
                out.push(U8_TO_F32[entry[1] as usize]);
                out.push(U8_TO_F32[entry[2] as usize]);
                if png.out_channels == 4 {
                    let a = png.alpha.get(value as usize).copied().unwrap_or(255);
                    out.push(U8_TO_F32[a as usize]);
                }
            } else {
                out.push(value as f32 / max);
            }
        }
    }
    Ok(())
}

/// [`decode`], refusing a picture of more than `most` pixels before its
/// data is inflated.
pub fn decode_within(bytes: &[u8], most: usize) -> Result<Decoded, PngError> {
    let png = parse_and_inflate(bytes, most)?;
    let count = png.width as usize * png.height as usize;
    let mut samples = Vec::with_capacity(count * png.out_channels);
    let mut prev = vec![0u8; png.stride];
    let mut cur = vec![0u8; png.stride];
    let row_bytes = png.stride + 1;
    for y in 0..png.height as usize {
        let base = y * row_bytes;
        let filter = png.raw[base];
        let line = &png.raw[base + 1..base + row_bytes];
        unfilter_row(filter, line, &prev, &mut cur, png.bpp)?;
        row_to_samples(&png, &cur, &mut samples)?;
        std::mem::swap(&mut prev, &mut cur);
    }
    Ok(Decoded {
        width: png.width,
        height: png.height,
        channels: png.out_channels,
        samples,
    })
}

/// Decodes a PNG as a grid of pixels (`gray` false) or a `Grid<Float>` of
/// its luminance or gray samples (`gray` true), of at most `words` words.
pub fn decode_field(bytes: &[u8], gray: bool, words: usize) -> Result<FieldData, PngError> {
    let png = parse_and_inflate(bytes, words / if gray { 1 } else { 4 })?;
    let domain = Domain::Grid(png.width, png.height);
    let count = png.width as usize * png.height as usize;
    let mut prev = vec![0u8; png.stride];
    let mut cur = vec![0u8; png.stride];
    let row_bytes = png.stride + 1;
    let one_bits = 1.0f32.to_bits();

    if gray {
        let mut out = Vec::with_capacity(count);
        let mut scratch = Vec::new();
        for y in 0..png.height as usize {
            let base = y * row_bytes;
            unfilter_row(
                png.raw[base],
                &png.raw[base + 1..base + row_bytes],
                &prev,
                &mut cur,
                png.bpp,
            )?;
            if png.depth == 8 {
                match png.color {
                    0 => out.extend(cur.iter().map(|&g| U8_TO_F32[g as usize].to_bits())),
                    4 => out.extend(
                        cur.as_chunks::<2>()
                            .0
                            .iter()
                            .map(|p| U8_TO_F32[p[0] as usize].to_bits()),
                    ),
                    2 => out.extend(cur.as_chunks::<3>().0.iter().map(|p| {
                        (U8_TO_F32[p[0] as usize] * 0.2126
                            + U8_TO_F32[p[1] as usize] * 0.7152
                            + U8_TO_F32[p[2] as usize] * 0.0722)
                            .to_bits()
                    })),
                    6 => out.extend(cur.as_chunks::<4>().0.iter().map(|p| {
                        (U8_TO_F32[p[0] as usize] * 0.2126
                            + U8_TO_F32[p[1] as usize] * 0.7152
                            + U8_TO_F32[p[2] as usize] * 0.0722)
                            .to_bits()
                    })),
                    _ => {
                        for &idx in &cur[..png.width as usize] {
                            let entry = png
                                .palette
                                .get(idx as usize)
                                .ok_or_else(|| PngError::Format("palette index".to_owned()))?;
                            let lum = U8_TO_F32[entry[0] as usize] * 0.2126
                                + U8_TO_F32[entry[1] as usize] * 0.7152
                                + U8_TO_F32[entry[2] as usize] * 0.0722;
                            out.push(lum.to_bits());
                        }
                    }
                }
            } else {
                scratch.clear();
                row_to_samples(&png, &cur, &mut scratch)?;
                for p in scratch.chunks_exact(png.out_channels) {
                    let lum = match png.out_channels {
                        1 | 2 => p[0],
                        _ => p[0] * 0.2126 + p[1] * 0.7152 + p[2] * 0.0722,
                    };
                    out.push(lum.to_bits());
                }
            }
            std::mem::swap(&mut prev, &mut cur);
        }
        FieldData::from_storage(Schema::new(vec![Scalar::Float]), domain, out)
            .map_err(PngError::Host)
    } else {
        let mut out = Vec::with_capacity(count * 4);
        let mut scratch = Vec::new();
        for y in 0..png.height as usize {
            let base = y * row_bytes;
            unfilter_row(
                png.raw[base],
                &png.raw[base + 1..base + row_bytes],
                &prev,
                &mut cur,
                png.bpp,
            )?;
            if png.depth == 8 {
                match png.color {
                    6 => out.extend(cur.iter().map(|&b| U8_TO_F32[b as usize].to_bits())),
                    2 => {
                        for p in cur.as_chunks::<3>().0 {
                            out.extend_from_slice(&[
                                U8_TO_F32[p[0] as usize].to_bits(),
                                U8_TO_F32[p[1] as usize].to_bits(),
                                U8_TO_F32[p[2] as usize].to_bits(),
                                one_bits,
                            ]);
                        }
                    }
                    0 => {
                        for &g in &cur {
                            let v = U8_TO_F32[g as usize].to_bits();
                            out.extend_from_slice(&[v, v, v, one_bits]);
                        }
                    }
                    4 => {
                        for p in cur.as_chunks::<2>().0 {
                            let v = U8_TO_F32[p[0] as usize].to_bits();
                            let a = U8_TO_F32[p[1] as usize].to_bits();
                            out.extend_from_slice(&[v, v, v, a]);
                        }
                    }
                    _ => {
                        let has_alpha = png.out_channels == 4;
                        for &idx in &cur[..png.width as usize] {
                            let entry = png
                                .palette
                                .get(idx as usize)
                                .ok_or_else(|| PngError::Format("palette index".to_owned()))?;
                            let a = if has_alpha {
                                U8_TO_F32
                                    [png.alpha.get(idx as usize).copied().unwrap_or(255) as usize]
                                    .to_bits()
                            } else {
                                one_bits
                            };
                            out.extend_from_slice(&[
                                U8_TO_F32[entry[0] as usize].to_bits(),
                                U8_TO_F32[entry[1] as usize].to_bits(),
                                U8_TO_F32[entry[2] as usize].to_bits(),
                                a,
                            ]);
                        }
                    }
                }
            } else {
                scratch.clear();
                row_to_samples(&png, &cur, &mut scratch)?;
                for p in scratch.chunks_exact(png.out_channels) {
                    let (r, g, b, a) = match png.out_channels {
                        1 => (p[0], p[0], p[0], 1.0),
                        2 => (p[0], p[0], p[0], p[1]),
                        3 => (p[0], p[1], p[2], 1.0),
                        _ => (p[0], p[1], p[2], p[3]),
                    };
                    out.extend_from_slice(&[r.to_bits(), g.to_bits(), b.to_bits(), a.to_bits()]);
                }
            }
            std::mem::swap(&mut prev, &mut cur);
        }
        FieldData::from_storage(Schema::pixel(), domain, out).map_err(PngError::Host)
    }
}

/// Decodes a PNG directly into `unorm8` storage (`Grid<Vec4 as unorm8>` or
/// `Grid<Float as unorm8>`), avoiding intermediate `f32` allocations for
/// 8-bit images while remaining bit-identical to [`decode_field`] followed by
/// `Encoding::Unorm8` narrowing.
pub fn decode_field_unorm8(bytes: &[u8], gray: bool, words: usize) -> Result<FieldData, PngError> {
    let most_pixels = if gray { words.saturating_mul(4) } else { words };
    let png = parse_and_inflate(bytes, most_pixels)?;
    let domain = Domain::Grid(png.width, png.height);
    let count = png.width as usize * png.height as usize;
    let mut prev = vec![0u8; png.stride];
    let mut cur = vec![0u8; png.stride];
    let row_bytes = png.stride + 1;

    if gray {
        let schema = Schema::new(vec![Scalar::Float])
            .with_encoding(Encoding::Unorm8)
            .map_err(PngError::Format)?;
        let mut out = Vec::with_capacity(count.div_ceil(4));
        let mut pack_word = 0u32;
        let mut pack_shift = 0u32;
        let mut push_byte = |byte: u8| {
            pack_word |= (byte as u32) << pack_shift;
            pack_shift += 8;
            if pack_shift == 32 {
                out.push(pack_word);
                pack_word = 0;
                pack_shift = 0;
            }
        };
        let mut scratch = Vec::new();
        for y in 0..png.height as usize {
            let base = y * row_bytes;
            unfilter_row(
                png.raw[base],
                &png.raw[base + 1..base + row_bytes],
                &prev,
                &mut cur,
                png.bpp,
            )?;
            if png.depth == 8 {
                match png.color {
                    0 => {
                        for &g in &cur {
                            push_byte(g);
                        }
                    }
                    4 => {
                        for p in cur.as_chunks::<2>().0 {
                            push_byte(p[0]);
                        }
                    }
                    2 => {
                        for p in cur.as_chunks::<3>().0 {
                            let lum = U8_TO_F32[p[0] as usize] * 0.2126
                                + U8_TO_F32[p[1] as usize] * 0.7152
                                + U8_TO_F32[p[2] as usize] * 0.0722;
                            push_byte(Encoding::Unorm8.encode(lum.to_bits()) as u8);
                        }
                    }
                    6 => {
                        for p in cur.as_chunks::<4>().0 {
                            let lum = U8_TO_F32[p[0] as usize] * 0.2126
                                + U8_TO_F32[p[1] as usize] * 0.7152
                                + U8_TO_F32[p[2] as usize] * 0.0722;
                            push_byte(Encoding::Unorm8.encode(lum.to_bits()) as u8);
                        }
                    }
                    _ => {
                        for &idx in &cur[..png.width as usize] {
                            let entry = png
                                .palette
                                .get(idx as usize)
                                .ok_or_else(|| PngError::Format("palette index".to_owned()))?;
                            let lum = U8_TO_F32[entry[0] as usize] * 0.2126
                                + U8_TO_F32[entry[1] as usize] * 0.7152
                                + U8_TO_F32[entry[2] as usize] * 0.0722;
                            push_byte(Encoding::Unorm8.encode(lum.to_bits()) as u8);
                        }
                    }
                }
            } else {
                scratch.clear();
                row_to_samples(&png, &cur, &mut scratch)?;
                for p in scratch.chunks_exact(png.out_channels) {
                    let lum = match png.out_channels {
                        1 | 2 => p[0],
                        _ => p[0] * 0.2126 + p[1] * 0.7152 + p[2] * 0.0722,
                    };
                    push_byte(Encoding::Unorm8.encode(lum.to_bits()) as u8);
                }
            }
            std::mem::swap(&mut prev, &mut cur);
        }
        if pack_shift > 0 {
            out.push(pack_word);
        }
        FieldData::from_storage(schema, domain, out).map_err(PngError::Host)
    } else {
        let schema = Schema::pixel()
            .with_encoding(Encoding::Unorm8)
            .map_err(PngError::Format)?;
        let mut out = Vec::with_capacity(count);
        let mut scratch = Vec::new();
        let palette_rgba: Vec<u32> = if png.color == 3 {
            let has_alpha = png.out_channels == 4;
            png.palette
                .iter()
                .enumerate()
                .map(|(i, entry)| {
                    let a = if has_alpha {
                        png.alpha.get(i).copied().unwrap_or(255)
                    } else {
                        255
                    };
                    u32::from_le_bytes([entry[0], entry[1], entry[2], a])
                })
                .collect()
        } else {
            Vec::new()
        };
        for y in 0..png.height as usize {
            let base = y * row_bytes;
            unfilter_row(
                png.raw[base],
                &png.raw[base + 1..base + row_bytes],
                &prev,
                &mut cur,
                png.bpp,
            )?;
            if png.depth == 8 {
                match png.color {
                    6 => out.extend(
                        cur.as_chunks::<4>()
                            .0
                            .iter()
                            .map(|p| u32::from_le_bytes([p[0], p[1], p[2], p[3]])),
                    ),
                    2 => out.extend(
                        cur.as_chunks::<3>()
                            .0
                            .iter()
                            .map(|p| u32::from_le_bytes([p[0], p[1], p[2], 255])),
                    ),
                    0 => out.extend(cur.iter().map(|&g| u32::from_le_bytes([g, g, g, 255]))),
                    4 => out.extend(
                        cur.as_chunks::<2>()
                            .0
                            .iter()
                            .map(|p| u32::from_le_bytes([p[0], p[0], p[0], p[1]])),
                    ),
                    _ => {
                        for &idx in &cur[..png.width as usize] {
                            let packed = *palette_rgba
                                .get(idx as usize)
                                .ok_or_else(|| PngError::Format("palette index".to_owned()))?;
                            out.push(packed);
                        }
                    }
                }
            } else {
                scratch.clear();
                row_to_samples(&png, &cur, &mut scratch)?;
                for p in scratch.chunks_exact(png.out_channels) {
                    let (r, g, b, a) = match png.out_channels {
                        1 => (p[0], p[0], p[0], 1.0),
                        2 => (p[0], p[0], p[0], p[1]),
                        3 => (p[0], p[1], p[2], 1.0),
                        _ => (p[0], p[1], p[2], p[3]),
                    };
                    out.push(u32::from_le_bytes([
                        Encoding::Unorm8.encode(r.to_bits()) as u8,
                        Encoding::Unorm8.encode(g.to_bits()) as u8,
                        Encoding::Unorm8.encode(b.to_bits()) as u8,
                        Encoding::Unorm8.encode(a.to_bits()) as u8,
                    ]));
                }
            }
            std::mem::swap(&mut prev, &mut cur);
        }
        FieldData::from_storage(schema, domain, out).map_err(PngError::Host)
    }
}

/// Byte i of a row as PNG's filter `kind` (0 none, 1 sub, 2 up, 3
/// average, 4 Paeth) writes it, against the row above, four bytes a pixel.
fn filtered(kind: u8, row: &[u8], above: &[u8], i: usize) -> u8 {
    let (a, b, c) = if i >= 4 {
        (row[i - 4], above[i], above[i - 4])
    } else {
        (0, above[i], 0)
    };
    let predicted = match kind {
        0 => 0,
        1 => a,
        2 => b,
        3 => ((a as u16 + b as u16) / 2) as u8,
        _ => {
            let p = a as i16 + b as i16 - c as i16;
            let (pa, pb, pc) = (
                (p - a as i16).abs(),
                (p - b as i16).abs(),
                (p - c as i16).abs(),
            );
            if pa <= pb && pa <= pc {
                a
            } else if pb <= pc {
                b
            } else {
                c
            }
        }
    };
    row[i].wrapping_sub(predicted)
}

/// The colors of an image in order of first sight, and each pixel's
/// index among them; `None` past 256 colors.
fn palette(bytes: &[[u8; 4]]) -> Option<(Vec<[u8; 4]>, Vec<u8>)> {
    let mut colors: Vec<[u8; 4]> = Vec::new();
    let mut index = std::collections::HashMap::new();
    let mut last = None;
    let mut indices = Vec::with_capacity(bytes.len());
    for pixel in bytes {
        // Runs of one color are common: the last one is asked first.
        let at = match last {
            Some((color, at)) if color == *pixel => at,
            _ => {
                let at = match index.get(pixel) {
                    Some(at) => *at,
                    None => {
                        if colors.len() == 256 {
                            return None;
                        }
                        colors.push(*pixel);
                        index.insert(*pixel, (colors.len() - 1) as u8);
                        (colors.len() - 1) as u8
                    }
                };
                last = Some((*pixel, at));
                at
            }
        };
        indices.push(at);
    }
    Some((colors, indices))
}

/// Encodes RGBA pixels (`0..=1`) as a compressed PNG of 8-bit samples.
/// An image of at most 256 colors is written as their palette and an
/// index a pixel, packed into as few bits as hold the palette, rows
/// unfiltered; any other as RGBA, each row filtered as whichever of PNG's
/// filters leaves it the smallest bytes (their sum as signed values).
/// Either decodes to the same pixels.
pub fn encode(width: u32, height: u32, pixels: &[[f32; 4]]) -> Vec<u8> {
    let bytes: Vec<[u8; 4]> = pixels.iter().map(|pixel| pixel.map(crate::byte)).collect();
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut chunk = |kind: &[u8], body: &[u8]| {
        out.extend_from_slice(&(body.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend_from_slice(kind);
        out.extend_from_slice(body);
        let crc = crc32(&out[start..]);
        out.extend_from_slice(&crc.to_be_bytes());
    };
    let header = |depth: u8, color: u8| {
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[depth, color, 0, 0, 0]);
        ihdr
    };
    let width = width as usize;
    if let Some((colors, indices)) = palette(&bytes).filter(|(colors, _)| !colors.is_empty()) {
        let depth: u8 = match colors.len() {
            0..=2 => 1,
            3..=4 => 2,
            5..=16 => 4,
            _ => 8,
        };
        let per_byte = 8 / depth as usize;
        let mut raw = Vec::with_capacity((width.div_ceil(per_byte) + 1) * height as usize);
        for row in indices.chunks(width.max(1)) {
            raw.push(0);
            for group in row.chunks(per_byte) {
                let mut byte = 0u8;
                for (k, index) in group.iter().enumerate() {
                    byte |= index << (8 - depth as usize * (k + 1));
                }
                raw.push(byte);
            }
        }
        chunk(b"IHDR", &header(depth, 3));
        let rgb: Vec<u8> = colors.iter().flat_map(|c| [c[0], c[1], c[2]]).collect();
        chunk(b"PLTE", &rgb);
        // Alpha for every color, opaque or not, so the file decodes to
        // four samples a pixel as an RGBA one does.
        let alpha: Vec<u8> = colors.iter().map(|c| c[3]).collect();
        chunk(b"tRNS", &alpha);
        chunk(b"IDAT", &zlib(&raw));
    } else {
        let stride = width * 4;
        let mut raw = Vec::with_capacity((stride + 1) * height as usize);
        let mut above = vec![0u8; stride];
        for row in bytes.chunks(width.max(1)) {
            let row: Vec<u8> = row.iter().flatten().copied().collect();
            let cost = |kind: u8| -> u64 {
                (0..stride)
                    .map(|i| (filtered(kind, &row, &above, i) as i8).unsigned_abs() as u64)
                    .sum()
            };
            let kind = (0..5u8).min_by_key(|&kind| cost(kind)).unwrap_or(0);
            raw.push(kind);
            raw.extend((0..stride).map(|i| filtered(kind, &row, &above, i)));
            above = row;
        }
        chunk(b"IHDR", &header(8, 6));
        chunk(b"IDAT", &zlib(&raw));
    }
    chunk(b"IEND", &[]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(dead_code)]
    mod vectors {
        include!("../tests/vectors.rs");
    }

    /// A 1x1 gray PNG whose data inflates to `copies` times 258 zeros: one
    /// zero, then copies of the last 258 bytes, 13 bits each.
    fn bomb(copies: usize) -> Vec<u8> {
        let mut bits: Vec<bool> = Vec::new();
        let mut put = |value: u32, count: u32, reversed: bool| {
            for k in 0..count {
                let bit = if reversed { count - 1 - k } else { k };
                bits.push(value >> bit & 1 == 1);
            }
        };
        put(1, 1, false); // the last block
        put(1, 2, false); // fixed codes
        put(0x30, 8, true); // literal 0
        for _ in 0..copies {
            put(0xC5, 8, true); // length 258
            put(0, 5, true); // distance 1
        }
        put(0, 7, true); // end of block
        let mut stream = vec![0x78, 0x01];
        stream.extend(bits.chunks(8).map(|byte| {
            byte.iter()
                .enumerate()
                .fold(0u8, |acc, (k, bit)| acc | (u8::from(*bit) << k))
        }));
        stream.extend([0, 0, 0, 0]);
        let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut chunk = |kind: &[u8], body: &[u8]| {
            out.extend_from_slice(&(body.len() as u32).to_be_bytes());
            let start = out.len();
            out.extend_from_slice(kind);
            out.extend_from_slice(body);
            let crc = crc32(&out[start..]);
            out.extend_from_slice(&crc.to_be_bytes());
        };
        chunk(b"IHDR", &[0, 0, 0, 1, 0, 0, 0, 1, 8, 0, 0, 0, 0]);
        chunk(b"IDAT", &stream);
        chunk(b"IEND", &[]);
        out
    }

    #[test]
    fn data_past_the_pictures_size_stops_inflating() {
        // 100 MB of zeros behind a 1x1 picture: inflating stops past the
        // two bytes the picture holds.
        let error = decode(&bomb(400_000)).err().unwrap().to_string();
        assert!(error.contains("more than the 2 byte(s)"), "{error}");
    }

    #[test]
    fn a_picture_past_the_room_is_refused_before_it_inflates() {
        let mut big = bomb(1);
        // 65536x65536 pixels, the header's crc made again.
        big[16..24].copy_from_slice(&[0, 1, 0, 0, 0, 1, 0, 0]);
        let crc = crc32(&big[12..29]);
        big[29..33].copy_from_slice(&crc.to_be_bytes());
        let error = decode_field(&big, true, 1 << 20).unwrap_err().to_string();
        assert!(error.contains("past the room"), "{error}");
    }
    use vectors::*;

    #[test]
    fn decodes_rgb_gray_palette_and_sixteen_bit_files() {
        let rgb = decode(RGB16X16).unwrap();
        assert_eq!((rgb.width, rgb.height, rgb.channels), (16, 16, 3));
        assert_eq!(rgb.samples[(3 * 16 + 5) * 3], (5 * 16) as f32 / 255.0);
        assert_eq!(rgb.samples[(3 * 16 + 5) * 3 + 1], (3 * 16) as f32 / 255.0);
        let gray = decode(GRAY_SUB).unwrap();
        assert_eq!(gray.channels, 1);
        assert_eq!(
            gray.samples,
            [10.0 / 255.0, 15.0 / 255.0, 20.0 / 255.0, 25.0 / 255.0]
        );
        let palette = decode(PALETTE2).unwrap();
        assert_eq!((palette.channels, palette.samples.len()), (3, 12));
        assert_eq!(&palette.samples[3..6], &[0.0, 1.0, 0.0]);
        assert_eq!(&palette.samples[9..12], &[1.0, 1.0, 1.0]);
        let deep = decode(RGBA16).unwrap();
        assert_eq!(deep.channels, 4);
        assert!((deep.samples[1] - 0.5).abs() < 0.001);
        assert!(decode(b"not a png").is_err());
    }

    #[test]
    fn fields_come_out_as_asked_and_encoded_files_decode() {
        let pixels = decode_field(GRAY_SUB, false, usize::MAX).unwrap();
        assert!(pixels.schema().is_pixel());
        assert_eq!(f32::from_bits(pixels.storage()[4]), 15.0 / 255.0);
        let gray = decode_field(RGB16X16, true, usize::MAX).unwrap();
        assert_eq!(gray.schema().value_words(), 1);
        let picture = vec![[1.0, 0.5, 0.0, 1.0], [0.0, 0.0, 1.0, 0.5]];
        let decoded = decode(&encode(2, 1, &picture)).unwrap();
        assert_eq!(decoded.channels, 4);
        assert_eq!(decoded.samples[7], 128.0 / 255.0);
        assert_eq!(decoded.samples[2], 0.0);
    }

    /// The samples an RGBA file of `pixels` decodes to: each value as 8 bits.
    fn as_rgba(pixels: &[[f32; 4]]) -> Vec<f32> {
        pixels
            .iter()
            .flatten()
            .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() / 255.0)
            .collect()
    }

    #[test]
    fn few_colors_are_written_as_a_palette_and_decode_the_same() {
        let mut seed = 3u32;
        for (colors, width, translucent) in [
            (2, 13, false),
            (4, 7, true),
            (16, 33, false),
            (200, 31, true),
            (257, 40, false),
        ] {
            let palette: Vec<[f32; 4]> = (0..colors)
                .map(|k| {
                    let k = k as f32;
                    [
                        k / 300.0,
                        (k * 7.0 % 256.0) / 255.0,
                        1.0 - k / 300.0,
                        if translucent && (k as usize).is_multiple_of(3) {
                            0.5
                        } else {
                            1.0
                        },
                    ]
                })
                .collect();
            // Every color at least once, then at random.
            let pixels: Vec<[f32; 4]> = (0..width * 9)
                .map(|i| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    palette[if i < colors {
                        i
                    } else {
                        (seed >> 8) as usize % colors
                    }]
                })
                .collect();
            let file = encode(width as u32, 9, &pixels);
            let decoded = decode(&file).unwrap();
            assert_eq!(
                (decoded.width, decoded.height, decoded.channels),
                (width as u32, 9, 4)
            );
            assert_eq!(decoded.samples, as_rgba(&pixels), "{colors} colors");
            // IHDR's color type: 3 a palette, 6 RGBA past 256 colors.
            assert_eq!(
                file[25],
                if colors <= 256 { 3 } else { 6 },
                "{colors} colors"
            );
        }
    }

    #[test]
    fn crc32_table_matches_bitwise_reference() {
        let reference = |bytes: &[u8]| {
            let mut crc = 0xffff_ffffu32;
            for &byte in bytes {
                crc ^= byte as u32;
                for _ in 0..8 {
                    crc = if crc & 1 != 0 {
                        (crc >> 1) ^ 0xedb8_8320
                    } else {
                        crc >> 1
                    };
                }
            }
            !crc
        };
        let mut data = Vec::with_capacity(257);
        let mut state = 0x9e37_79b9u32;
        for _ in 0..257 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            data.push((state >> 24) as u8);
        }
        for len in 0..=64 {
            assert_eq!(crc32(&data[..len]), reference(&data[..len]), "len={len}");
        }
        assert_eq!(crc32(&data), reference(&data));
    }

    #[test]
    fn u8_to_f32_lut_and_all_unfilters_are_bit_identical() {
        for (i, &entry) in U8_TO_F32.iter().enumerate() {
            assert_eq!(entry.to_bits(), ((i as f32) / 255.0).to_bits());
        }
        let mut seed = 0x51a3_c0deu32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        for bpp in [1usize, 2, 3, 4, 6, 8] {
            let stride = bpp * 11;
            let prev: Vec<u8> = (0..stride).map(|_| next()).collect();
            let line: Vec<u8> = (0..stride).map(|_| next()).collect();
            for filter in 0..5u8 {
                let mut fast = vec![0u8; stride];
                unfilter_row(filter, &line, &prev, &mut fast, bpp).unwrap();

                let mut expected = vec![0u8; stride];
                for x in 0..stride {
                    let a = if x >= bpp { expected[x - bpp] } else { 0 };
                    let b = prev[x];
                    let c = if x >= bpp { prev[x - bpp] } else { 0 };
                    let pred = match filter {
                        0 => 0,
                        1 => a,
                        2 => b,
                        3 => ((a as u16 + b as u16) / 2) as u8,
                        _ => {
                            let p = a as i16 + b as i16 - c as i16;
                            let (pa, pb, pc) = (
                                (p - a as i16).abs(),
                                (p - b as i16).abs(),
                                (p - c as i16).abs(),
                            );
                            if pa <= pb && pa <= pc {
                                a
                            } else if pb <= pc {
                                b
                            } else {
                                c
                            }
                        }
                    };
                    expected[x] = line[x].wrapping_add(pred);
                }
                assert_eq!(fast, expected, "filter={filter} bpp={bpp}");
            }
        }
    }

    #[test]
    fn decode_field_unorm8_matches_wide_decode_and_narrow_pack() {
        // Test across all fixture PNGs plus synthetic odd-width RGBA & palette PNGs.
        let mut synthetic_pixels = Vec::new();
        for y in 0..7u32 {
            for x in 0..13u32 {
                synthetic_pixels.push([
                    ((x * 19 + y * 31) % 256) as f32 / 255.0,
                    ((x * 43 + y * 17) % 256) as f32 / 255.0,
                    ((x * 7 + y * 53) % 256) as f32 / 255.0,
                    if (x + y).is_multiple_of(3) { 0.5 } else { 1.0 },
                ]);
            }
        }
        let rgba_odd = encode(13, 7, &synthetic_pixels);
        let mut many_colors = Vec::new();
        for i in 0..300u32 {
            many_colors.push([
                (i % 256) as f32 / 255.0,
                ((i * 3) % 256) as f32 / 255.0,
                ((i * 7) % 256) as f32 / 255.0,
                ((i * 11) % 256) as f32 / 255.0,
            ]);
        }
        let rgba_truecolor = encode(15, 20, &many_colors);

        let fixtures: &[(&str, &[u8])] = &[
            ("rgb16x16", RGB16X16),
            ("gray_sub", GRAY_SUB),
            ("palette2", PALETTE2),
            ("rgba16", RGBA16),
            ("palette_odd", &rgba_odd),
            ("rgba_truecolor", &rgba_truecolor),
        ];
        for &(name, bytes) in fixtures {
            for gray in [false, true] {
                let wide = decode_field(bytes, gray, usize::MAX).unwrap();
                let narrow_schema = wide.schema().with_encoding(Encoding::Unorm8).unwrap();
                let expected =
                    FieldData::from_values(narrow_schema, wide.domain(), &wide.values()).unwrap();
                let direct = decode_field_unorm8(bytes, gray, usize::MAX).unwrap();
                assert_eq!(direct.schema(), expected.schema(), "{name} gray={gray}");
                assert_eq!(direct.domain(), expected.domain(), "{name} gray={gray}");
                assert_eq!(
                    direct.storage(),
                    expected.storage(),
                    "{name} gray={gray} storage mismatch"
                );
            }
        }
    }
}
