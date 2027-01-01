//! Zero-dependency pure-Rust Keccak-f[1600] sponge implementing NIST FIPS 202
//! `SHAKE128` and `SHAKE256` for FIPS 204 (`ML-DSA-65`).

/// Number of 64-bit lanes in the Keccak-f[1600] state.
const LANES: usize = 25;

/// Round constants `RC[0..24]` for Keccak-f[1600] (FIPS 202 Algorithm 5).
const RC: [u64; 24] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808A,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808B,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008A,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000A,
    0x0000_0000_8000_808B,
    0x8000_0000_0000_008B,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800A,
    0x8000_0000_8000_000A,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];

/// Rotation offsets for Keccak rho step in lane index order `x + 5*y`.
const RHO: [u32; 25] = [
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14,
];

/// Pi permutation source indices (`new[pi] = old[i]`).
const PI: [usize; 25] = [
    0, 10, 20, 5, 15, 16, 1, 11, 21, 6, 7, 17, 2, 12, 22, 23, 8, 18, 3, 13, 14, 24, 9, 19, 4,
];

fn keccak_f1600(state: &mut [u64; LANES]) {
    for &rc in &RC {
        // Theta
        let mut c = [0u64; 5];
        for x in 0..5 {
            c[x] = state[x] ^ state[x + 5] ^ state[x + 10] ^ state[x + 15] ^ state[x + 20];
        }
        let mut d = [0u64; 5];
        for x in 0..5 {
            d[x] = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
        }
        for y in 0..5 {
            for x in 0..5 {
                state[x + 5 * y] ^= d[x];
            }
        }
        // Rho + Pi
        let mut b = [0u64; LANES];
        for i in 0..LANES {
            b[PI[i]] = state[i].rotate_left(RHO[i]);
        }
        // Chi
        for y in 0..5 {
            let row = 5 * y;
            for x in 0..5 {
                state[row + x] = b[row + x] ^ ((!b[row + (x + 1) % 5]) & b[row + (x + 2) % 5]);
            }
        }
        // Iota
        state[0] ^= rc;
    }
}

/// Streaming XOF sponge (`SHAKE128` with rate 168, `SHAKE256` with rate 136).
#[derive(Clone)]
pub struct Shake {
    state: [u64; LANES],
    rate: usize,
    pos: usize,
    squeezing: bool,
}

impl Shake {
    /// Initializes a `SHAKE128` sponge (`rate = 168` bytes).
    pub fn shake128() -> Self {
        Self {
            state: [0; LANES],
            rate: 168,
            pos: 0,
            squeezing: false,
        }
    }

    /// Initializes a `SHAKE256` sponge (`rate = 136` bytes).
    pub fn shake256() -> Self {
        Self {
            state: [0; LANES],
            rate: 136,
            pos: 0,
            squeezing: false,
        }
    }

    /// Absorbs `data` into the sponge.
    ///
    /// # Panics
    /// Panics if called after [`Self::squeeze`] or [`Self::squeeze_byte`] has begun.
    pub fn update(&mut self, mut data: &[u8]) {
        assert!(
            !self.squeezing,
            "cannot absorb into a Shake sponge after squeezing has begun"
        );
        while !data.is_empty() {
            let take = data.len().min(self.rate - self.pos);
            for &byte in &data[..take] {
                let lane = self.pos / 8;
                let shift = (self.pos % 8) * 8;
                self.state[lane] ^= u64::from(byte) << shift;
                self.pos += 1;
            }
            data = &data[take..];
            if self.pos == self.rate {
                keccak_f1600(&mut self.state);
                self.pos = 0;
            }
        }
    }

    /// Finalizes absorption with SHAKE domain separator `0x1F` and begins squeezing.
    fn finish_absorb(&mut self) {
        if self.squeezing {
            return;
        }
        let lane = self.pos / 8;
        let shift = (self.pos % 8) * 8;
        self.state[lane] ^= 0x1Fu64 << shift;
        let last = (self.rate - 1) / 8;
        let last_shift = ((self.rate - 1) % 8) * 8;
        self.state[last] ^= 0x80u64 << last_shift;
        keccak_f1600(&mut self.state);
        self.pos = 0;
        self.squeezing = true;
    }

    /// Squeezes `out.len()` bytes from the sponge.
    pub fn squeeze(&mut self, out: &mut [u8]) {
        self.finish_absorb();
        let mut written = 0;
        while written < out.len() {
            if self.pos == self.rate {
                keccak_f1600(&mut self.state);
                self.pos = 0;
            }
            let lane = self.pos / 8;
            let shift = (self.pos % 8) * 8;
            out[written] = ((self.state[lane] >> shift) & 0xFF) as u8;
            self.pos += 1;
            written += 1;
        }
    }

    /// Squeezes a single byte from the sponge.
    pub fn squeeze_byte(&mut self) -> u8 {
        let mut b = [0u8; 1];
        self.squeeze(&mut b);
        b[0]
    }
}

impl Drop for Shake {
    fn drop(&mut self) {
        super::wipe_u64(&mut self.state);
        self.pos = 0;
    }
}

/// One-shot `SHAKE256(parts...)` into `out`.
pub fn shake256_into(parts: &[&[u8]], out: &mut [u8]) {
    let mut xof = Shake::shake256();
    for p in parts {
        xof.update(p);
    }
    xof.squeeze(out);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shake_matches_nist_fips_202_empty_and_abc_vectors() {
        // Official NIST FIPS 202 SHAKE128("") first 16 bytes:
        // 7f9c2ba4e88f827d616045507605853e
        let mut x128 = Shake::shake128();
        let mut out16 = [0u8; 16];
        x128.squeeze(&mut out16);
        assert_eq!(
            out16,
            [
                0x7f, 0x9c, 0x2b, 0xa4, 0xe8, 0x8f, 0x82, 0x7d, 0x61, 0x60, 0x45, 0x50, 0x76, 0x05,
                0x85, 0x3e
            ]
        );

        // Official NIST FIPS 202 SHAKE256("") first 32 bytes:
        // 46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762f
        let mut out32 = [0u8; 32];
        shake256_into(&[], &mut out32);
        assert_eq!(
            out32,
            [
                0x46, 0xb9, 0xdd, 0x2b, 0x0b, 0xa8, 0x8d, 0x13, 0x23, 0x3b, 0x3f, 0xeb, 0x74, 0x3e,
                0xeb, 0x24, 0x3f, 0xcd, 0x52, 0xea, 0x62, 0xb8, 0x1b, 0x82, 0xb5, 0x0c, 0x27, 0x64,
                0x6e, 0xd5, 0x76, 0x2f
            ]
        );

        // Official NIST FIPS 202 SHAKE256("abc") first 32 bytes:
        // 483366601360a8771c6863080cc4114d8db44530f8f1e1ee4f94ea37e78b5739
        let mut abc = [0u8; 32];
        shake256_into(&[b"abc"], &mut abc);
        assert_eq!(
            abc,
            [
                0x48, 0x33, 0x66, 0x60, 0x13, 0x60, 0xa8, 0x77, 0x1c, 0x68, 0x63, 0x08, 0x0c, 0xc4,
                0x11, 0x4d, 0x8d, 0xb4, 0x45, 0x30, 0xf8, 0xf1, 0xe1, 0xee, 0x4f, 0x94, 0xea, 0x37,
                0xe7, 0x8b, 0x57, 0x39
            ]
        );
    }

    #[test]
    #[should_panic(expected = "cannot absorb into a Shake sponge after squeezing")]
    fn shake_panics_on_update_after_squeeze() {
        let mut xof = Shake::shake256();
        xof.update(b"abc");
        let _ = xof.squeeze_byte();
        xof.update(b"late");
    }
}
