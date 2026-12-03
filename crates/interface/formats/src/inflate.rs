//! DEFLATE (RFC 1951) and zlib (RFC 1950) decoding through canonical
//! Huffman tables with a 9-bit prefix lookup table; `deflate` encodes.

use std::fmt;

/// Why bytes are not a zlib stream.
#[derive(Debug)]
pub enum InflateError {
    /// The stream ended early or is malformed.
    Format(String),
    /// The Adler-32 trailer does not match the output.
    Checksum,
}

impl fmt::Display for InflateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Format(message) => write!(f, "bad deflate stream: {message}"),
            Self::Checksum => f.write_str("zlib checksum mismatch"),
        }
    }
}

impl std::error::Error for InflateError {}

struct Bits<'a> {
    bytes: &'a [u8],
    position: usize,
    acc: u64,
    count: u32,
}

impl Bits<'_> {
    /// Tops the 64-bit buffer up with at least 32 bits whenever enough
    /// input bytes remain, keeping all bits at `>= self.count` zero.
    #[inline(always)]
    fn refill(&mut self) {
        if self.count <= 32 {
            if self.position + 4 <= self.bytes.len() {
                let word = u32::from_le_bytes([
                    self.bytes[self.position],
                    self.bytes[self.position + 1],
                    self.bytes[self.position + 2],
                    self.bytes[self.position + 3],
                ]);
                self.acc |= (word as u64) << self.count;
                self.position += 4;
                self.count += 32;
            } else {
                while self.count <= 56 && self.position < self.bytes.len() {
                    self.acc |= (self.bytes[self.position] as u64) << self.count;
                    self.position += 1;
                    self.count += 8;
                }
            }
        }
    }

    #[inline(always)]
    fn need(&mut self, n: u32) -> Result<(), InflateError> {
        if self.count < n {
            self.refill();
            while self.count < n {
                let byte = *self
                    .bytes
                    .get(self.position)
                    .ok_or_else(|| InflateError::Format("stream ends early".into()))?;
                self.position += 1;
                self.acc |= (byte as u64) << self.count;
                self.count += 8;
            }
        }
        Ok(())
    }

    #[inline(always)]
    fn bits(&mut self, n: u32) -> Result<u32, InflateError> {
        if n == 0 {
            return Ok(0);
        }
        self.need(n)?;
        let value = (self.acc as u32) & ((1u32 << n) - 1);
        self.acc >>= n;
        self.count -= n;
        Ok(value)
    }

    fn align(&mut self) {
        let drop = self.count & 7;
        self.acc >>= drop;
        self.count -= drop;
        // Return any whole prefetched bytes so stored blocks read from `position`.
        let whole_bytes = (self.count / 8) as usize;
        self.position -= whole_bytes;
        self.acc = 0;
        self.count = 0;
    }
}

/// Primary lookup width for short Huffman codes (covers 100% of fixed codes
/// and the vast majority of dynamic DEFLATE symbols in a 2 KiB L1 table).
const FAST_BITS: u32 = 9;
const FAST_SIZE: usize = 1 << FAST_BITS;
const FAST_MASK: usize = FAST_SIZE - 1;

/// A canonical Huffman code: a 9-bit LSB-first primary lookup table for
/// short codes, backed by exact canonical counts and symbols for long
/// codes (10..=15 bits) and truncated-stream fallback.
struct Huffman {
    fast: [u32; FAST_SIZE],
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl Huffman {
    fn new(lengths: &[u8]) -> Result<Self, InflateError> {
        let mut counts = [0u16; 16];
        for &length in lengths {
            counts[length as usize] += 1;
        }
        counts[0] = 0;
        let mut offsets = [0u16; 16];
        for length in 1..16 {
            offsets[length] = offsets[length - 1] + counts[length - 1];
        }
        let mut symbols = vec![0u16; lengths.len()];
        for (symbol, &length) in lengths.iter().enumerate() {
            if length != 0 {
                symbols[offsets[length as usize] as usize] = symbol as u16;
                offsets[length as usize] += 1;
            }
        }

        // Build the 9-bit LSB-first lookup table unless the code lengths
        // are oversubscribed (in which case `decode_slow` preserves exact
        // canonical behavior).
        let mut fast = [0u32; FAST_SIZE];
        let mut oversubscribed = false;
        let mut first_code = [0u32; 16];
        let mut code = 0u32;
        for length in 1..16 {
            code = (code + counts[length - 1] as u32) << 1;
            first_code[length] = code;
            if code + counts[length] as u32 > (1u32 << length) {
                oversubscribed = true;
            }
        }
        if !oversubscribed {
            let mut cursor = 0usize;
            for length in 1..=FAST_BITS as usize {
                let count = counts[length] as usize;
                let step = 1usize << length;
                let shift = 16 - length;
                let base = first_code[length];
                for k in 0..count {
                    let sym = symbols[cursor + k];
                    let rev = ((base + k as u32) as u16).reverse_bits() as usize >> shift;
                    let entry = ((sym as u32) << 8) | (length as u32);
                    let mut idx = rev;
                    while idx < FAST_SIZE {
                        fast[idx] = entry;
                        idx += step;
                    }
                }
                cursor += count;
            }
        }

        Ok(Self {
            fast,
            counts,
            symbols,
        })
    }

    #[inline(always)]
    fn decode(&self, bits: &mut Bits<'_>) -> Result<u16, InflateError> {
        bits.refill();
        let entry = self.fast[(bits.acc as usize) & FAST_MASK];
        if entry != 0 {
            let len = entry & 0xff;
            if bits.count >= len {
                bits.acc >>= len;
                bits.count -= len;
                return Ok((entry >> 8) as u16);
            }
        }
        self.decode_slow(bits)
    }

    #[cold]
    fn decode_slow(&self, bits: &mut Bits<'_>) -> Result<u16, InflateError> {
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: i32 = 0;
        for length in 1..16 {
            code |= bits.bits(1)? as i32;
            let count = self.counts[length] as i32;
            if code - count < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        Err(InflateError::Format("code not found".into()))
    }
}

const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

/// Decodes a raw DEFLATE stream of at most `most` bytes; a longer one is
/// an error before it is held.
pub fn inflate(bytes: &[u8], most: usize) -> Result<Vec<u8>, InflateError> {
    let mut bits = Bits {
        bytes,
        position: 0,
        acc: 0,
        count: 0,
    };
    let mut out = Vec::with_capacity(bytes.len().saturating_mul(6).min(most).min(16 << 20));
    loop {
        let last = bits.bits(1)? == 1;
        match bits.bits(2)? {
            0 => {
                bits.align();
                let header = bytes
                    .get(bits.position..bits.position + 4)
                    .ok_or_else(|| InflateError::Format("stored block header".into()))?;
                let len = u16::from_le_bytes([header[0], header[1]]) as usize;
                let nlen = u16::from_le_bytes([header[2], header[3]]);
                if len as u16 != !nlen {
                    return Err(InflateError::Format("stored block length".into()));
                }
                let start = bits.position + 4;
                let data = bytes
                    .get(start..start + len)
                    .ok_or_else(|| InflateError::Format("stored block ends early".into()))?;
                room(&out, len, most)?;
                out.extend_from_slice(data);
                bits.position = start + len;
            }
            1 => {
                let mut lengths = [0u8; 288];
                lengths[..144].fill(8);
                lengths[144..256].fill(9);
                lengths[256..280].fill(7);
                lengths[280..].fill(8);
                let literals = Huffman::new(&lengths)?;
                let distances = Huffman::new(&[5u8; 30])?;
                block(&mut bits, &mut out, &literals, &distances, most)?;
            }
            2 => {
                let hlit = bits.bits(5)? as usize + 257;
                let hdist = bits.bits(5)? as usize + 1;
                let hclen = bits.bits(4)? as usize + 4;
                const ORDER: [usize; 19] = [
                    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
                ];
                let mut code_lengths = [0u8; 19];
                for &index in ORDER.iter().take(hclen) {
                    code_lengths[index] = bits.bits(3)? as u8;
                }
                let codes = Huffman::new(&code_lengths)?;
                let mut lengths = vec![0u8; hlit + hdist];
                let mut filled = 0;
                while filled < hlit + hdist {
                    let symbol = codes.decode(&mut bits)?;
                    let (value, repeat) = match symbol {
                        0..=15 => (symbol as u8, 1),
                        16 => {
                            if filled == 0 {
                                return Err(InflateError::Format("repeat with no length".into()));
                            }
                            (lengths[filled - 1], 3 + bits.bits(2)? as usize)
                        }
                        17 => (0, 3 + bits.bits(3)? as usize),
                        _ => (0, 11 + bits.bits(7)? as usize),
                    };
                    if filled + repeat > lengths.len() {
                        return Err(InflateError::Format("too many code lengths".into()));
                    }
                    lengths[filled..filled + repeat].fill(value);
                    filled += repeat;
                }
                let literals = Huffman::new(&lengths[..hlit])?;
                let distances = Huffman::new(&lengths[hlit..])?;
                block(&mut bits, &mut out, &literals, &distances, most)?;
            }
            _ => return Err(InflateError::Format("block type 3".into())),
        }
        if last {
            return Ok(out);
        }
    }
}

fn block(
    bits: &mut Bits<'_>,
    out: &mut Vec<u8>,
    literals: &Huffman,
    distances: &Huffman,
    most: usize,
) -> Result<(), InflateError> {
    loop {
        let symbol = literals.decode(bits)? as usize;
        match symbol {
            0..=255 => {
                room(out, 1, most)?;
                out.push(symbol as u8);
            }
            256 => return Ok(()),
            257..=285 => {
                let index = symbol - 257;
                let length =
                    LENGTH_BASE[index] as usize + bits.bits(LENGTH_EXTRA[index] as u32)? as usize;
                let code = distances.decode(bits)? as usize;
                if code >= 30 {
                    return Err(InflateError::Format("distance code".into()));
                }
                let distance =
                    DIST_BASE[code] as usize + bits.bits(DIST_EXTRA[code] as u32)? as usize;
                if distance > out.len() {
                    return Err(InflateError::Format("distance before the start".into()));
                }
                room(out, length, most)?;
                let start = out.len() - distance;
                if distance == 1 {
                    let byte = out[start];
                    out.resize(out.len() + length, byte);
                } else if distance >= length {
                    out.extend_from_within(start..start + length);
                } else {
                    let mut remaining = length;
                    while remaining > 0 {
                        let step = (out.len() - start).min(remaining);
                        out.extend_from_within(start..start + step);
                        remaining -= step;
                    }
                }
            }
            _ => return Err(InflateError::Format("literal code".into())),
        }
    }
}

/// Whether `more` bytes fit after `out` within `most`.
#[inline(always)]
fn room(out: &[u8], more: usize, most: usize) -> Result<(), InflateError> {
    if out.len().saturating_add(more) > most {
        return room_exceeded(most);
    }
    Ok(())
}

#[cold]
fn room_exceeded(most: usize) -> Result<(), InflateError> {
    Err(InflateError::Format(format!(
        "the stream holds more than the {most} byte(s) it may"
    )))
}

/// Adler-32 of `bytes`.
pub fn adler32(bytes: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for chunk in bytes.chunks(5552) {
        let mut quads = chunk.chunks_exact(4);
        for q in &mut quads {
            let (x0, x1, x2, x3) = (q[0] as u32, q[1] as u32, q[2] as u32, q[3] as u32);
            b += (a << 2) + (x0 << 2) + x1 * 3 + (x2 << 1) + x3;
            a += x0 + x1 + x2 + x3;
        }
        for &byte in quads.remainder() {
            a += byte as u32;
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    (b << 16) | a
}

/// Decodes a zlib stream of at most `most` bytes and checks its trailer.
pub fn unzlib(bytes: &[u8], most: usize) -> Result<Vec<u8>, InflateError> {
    if bytes.len() < 6 {
        return Err(InflateError::Format("too short for zlib".into()));
    }
    if bytes[0] & 0x0f != 8 || !u16::from_be_bytes([bytes[0], bytes[1]]).is_multiple_of(31) {
        return Err(InflateError::Format("zlib header".into()));
    }
    if bytes[1] & 0x20 != 0 {
        return Err(InflateError::Format("preset dictionary".into()));
    }
    let out = inflate(&bytes[2..bytes.len() - 4], most)?;
    let trailer = u32::from_be_bytes([
        bytes[bytes.len() - 4],
        bytes[bytes.len() - 3],
        bytes[bytes.len() - 2],
        bytes[bytes.len() - 1],
    ]);
    if adler32(&out) != trailer {
        return Err(InflateError::Checksum);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(dead_code)]
    mod vectors {
        include!("../tests/vectors.rs");
    }
    use vectors::*;

    #[test]
    fn inflates_stored_fixed_and_dynamic_blocks() {
        assert_eq!(
            unzlib(ZLIB_STORED, usize::MAX).unwrap(),
            b"stored bytes here"
        );
        assert_eq!(
            unzlib(ZLIB_FIXED, usize::MAX).unwrap(),
            b"abcabcabcabcabcabc"
        );
        let text = unzlib(ZLIB_TEXT, usize::MAX).unwrap();
        assert_eq!(text.len(), 2016);
        assert!(text.starts_with(b"the quick brown fox"));
        assert_eq!(
            &text[text.len() - 256..],
            (0..=255).collect::<Vec<u8>>().as_slice()
        );
        let mut broken = ZLIB_TEXT.to_vec();
        let last = broken.len() - 1;
        broken[last] ^= 1;
        assert!(matches!(
            unzlib(&broken, usize::MAX),
            Err(InflateError::Checksum)
        ));
    }

    #[test]
    fn adler32_matches_byte_by_byte_across_chunk_boundaries() {
        let mut data = Vec::with_capacity(12_000);
        let mut state = 0x1234_5678u32;
        for _ in 0..12_000 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            data.push((state >> 24) as u8);
        }
        for len in [0, 1, 2, 3, 4, 5, 5551, 5552, 5553, 5555, 11_104, 12_000] {
            let slice = &data[..len];
            let (mut a, mut b) = (1u32, 0u32);
            for &byte in slice {
                a = (a + byte as u32) % 65521;
                b = (b + a) % 65521;
            }
            assert_eq!(adler32(slice), (b << 16) | a, "len={len}");
        }
    }

    #[test]
    fn inflates_stored_block_after_prefetched_huffman_block_and_overlaps() {
        // Build a two-block raw DEFLATE stream:
        // Block 1 (non-final, fixed Huffman): emits 'A','B','C', repeats dist=3 len=10,
        // repeats dist=1 len=7, then end-of-block.
        // Block 2 (final, stored): emits b"hello world!".
        // The prefetched 64-bit buffer holds bytes of Block 2 before `align()` runs.
        let mut bit_stream: Vec<bool> = Vec::new();
        let mut push_bits = |val: u32, n: u32, msb_first: bool| {
            for k in 0..n {
                let shift = if msb_first { n - 1 - k } else { k };
                bit_stream.push(((val >> shift) & 1) == 1);
            }
        };
        push_bits(0, 1, false); // BFINAL = 0
        push_bits(1, 2, false); // BTYPE = 1 (fixed)
        // Fixed literals 0..=143 are 8-bit codes 0x30 + sym.
        for &b in b"ABC" {
            push_bits(0x30 + b as u32, 8, true);
        }
        // Length 10 => symbol 264 => fixed 7-bit code (264 - 256 = 8).
        push_bits(8, 7, true);
        // Distance 3 => code 2 (5-bit fixed code 2).
        push_bits(2, 5, true);
        // Length 7 => symbol 261 => fixed 7-bit code (261 - 256 = 5).
        push_bits(5, 7, true);
        // Distance 1 => code 0 (5-bit fixed code 0).
        push_bits(0, 5, true);
        // End of block (256 => 7-bit 0).
        push_bits(0, 7, true);

        // Block 2: BFINAL = 1, BTYPE = 0 (stored), padded to next byte boundary.
        push_bits(1, 1, false);
        push_bits(0, 2, false);
        while !bit_stream.len().is_multiple_of(8) {
            bit_stream.push(false);
        }
        let mut raw: Vec<u8> = bit_stream
            .chunks(8)
            .map(|chunk| {
                chunk
                    .iter()
                    .enumerate()
                    .fold(0u8, |acc, (k, &bit)| acc | (u8::from(bit) << k))
            })
            .collect();
        let payload = b"hello world!";
        let len = payload.len() as u16;
        raw.extend_from_slice(&len.to_le_bytes());
        raw.extend_from_slice(&(!len).to_le_bytes());
        raw.extend_from_slice(payload);

        let decoded = inflate(&raw, usize::MAX).unwrap();
        let mut expected = b"ABCABCABCABCAAAAAAAA".to_vec();
        expected.extend_from_slice(payload);
        assert_eq!(decoded, expected);

        // Truncated stream near EOF must fail cleanly even when zero-padded bits
        // in the accumulator would otherwise resemble a short Huffman code.
        let truncated = &raw[..2];
        assert!(inflate(truncated, usize::MAX).is_err());
    }

    #[test]
    fn huffman_decodes_long_codes_past_fast_table_width() {
        // Construct a valid skewed canonical tree with depths 1..=15 so codes
        // past FAST_BITS (9) exercise `decode_slow` alongside fast codes.
        let mut lengths = vec![0u8; 16];
        for depth in 1..=14 {
            lengths[depth - 1] = depth as u8;
        }
        lengths[14] = 15;
        lengths[15] = 15;
        let table = Huffman::new(&lengths).unwrap();

        // Canonical codes for depths 1..=14 are 0, 10, 110, ..., 1..10;
        // depth 15 symbols are 14 ones + 0 and 15 ones.
        let mut bit_stream: Vec<bool> = Vec::new();
        for (sym, &length) in lengths.iter().enumerate() {
            let depth = length as usize;
            let code: u32 = if sym < 15 {
                ((1u32 << (depth - 1)) - 1) << 1
            } else {
                (1u32 << 15) - 1
            };
            for k in 0..depth {
                let shift = depth - 1 - k;
                bit_stream.push(((code >> shift) & 1) == 1);
            }
        }
        let bytes: Vec<u8> = bit_stream
            .chunks(8)
            .map(|chunk| {
                chunk
                    .iter()
                    .enumerate()
                    .fold(0u8, |acc, (k, &bit)| acc | (u8::from(bit) << k))
            })
            .collect();
        let mut bits = Bits {
            bytes: &bytes,
            position: 0,
            acc: 0,
            count: 0,
        };
        for sym in 0..16u16 {
            assert_eq!(table.decode(&mut bits).unwrap(), sym);
        }
    }
}
