//! Zero-dependency pure-Rust NIST FIPS 205 (`SLH-DSA`) stateless hash-based
//! post-quantum digital signatures: `SLH-DSA-SHA2-128s` and `SLH-DSA-SHA2-128f`.
//!
//! Security relies exclusively on the cryptographic strength of `SHA-256`
//! (zero lattice assumptions, zero elliptic curves, `#![forbid(unsafe_code)]`).
//! Validated bit-for-bit against official NIST FIPS 205 ACVP test vectors.

use entelechy_ir::Sha256;

/// Parameter set for NIST FIPS 205 SHA2 Category-1 (`n = 16`, `w = 16`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Params {
    /// Total hypertree height (`63` for 128s, `66` for 128f).
    pub h: usize,
    /// Number of hypertree layers (`7` for 128s, `22` for 128f).
    pub d: usize,
    /// Height of each XMSS subtree (`h / d`: `9` for 128s, `3` for 128f).
    pub hp: usize,
    /// FORS tree height (`12` for 128s, `6` for 128f).
    pub a: usize,
    /// Number of FORS trees (`14` for 128s, `33` for 128f).
    pub k: usize,
    /// Output digest byte length from `H_msg` (`30` for 128s, `34` for 128f).
    pub m: usize,
    /// Signature length in bytes (`7856` for 128s, `17088` for 128f).
    pub sig_bytes: usize,
}

/// Security parameter `n` in bytes for Category-1 SHA2 sets.
pub const N: usize = 16;
/// Deterministic seed length `3 * n` (`SK.seed || SK.prf || PK.seed`).
pub const SEED_BYTES: usize = 3 * N;
/// Public key length `2 * n` (`pk_seed || pk_root`).
pub const PK_BYTES: usize = 2 * N;
/// Secret key length `4 * n` (`sk_seed || sk_prf || pk_seed || pk_root`).
pub const SK_BYTES: usize = 4 * N;
/// WOTS+ chain length (`len1 = 32`, `len2 = 3` for `n = 16, w = 16`).
const WOTS_LEN: usize = 35;
const WOTS_LEN1: usize = 32;
const WOTS_LEN2: usize = 3;
const WOTS_W: usize = 16;

/// NIST FIPS 205 Table 2: `SLH-DSA-SHA2-128s` (compact 7,856-byte signature).
pub const SHA2_128S: Params = Params {
    h: 63,
    d: 7,
    hp: 9,
    a: 12,
    k: 14,
    m: 30,
    sig_bytes: 7856,
};

/// NIST FIPS 205 Table 2: `SLH-DSA-SHA2-128f` (fast signing, 17,088-byte signature).
pub const SHA2_128F: Params = Params {
    h: 66,
    d: 22,
    hp: 3,
    a: 6,
    k: 33,
    m: 34,
    sig_bytes: 17088,
};

// FIPS 205 Section 4.2 address type constants.
const TYPE_WOTS_HASH: u32 = 0;
const TYPE_WOTS_PK: u32 = 1;
const TYPE_TREE: u32 = 2;
const TYPE_FORS_TREE: u32 = 3;
const TYPE_FORS_ROOTS: u32 = 4;
const TYPE_WOTS_PRF: u32 = 5;
const TYPE_FORS_PRF: u32 = 6;

/// 32-byte FIPS 205 `ADRS` structure, with 22-byte compressed `ADRS^c` view
/// used by the SHA2 Category-1 instantiations (FIPS 205 Section 11.2.1).
#[derive(Clone, Copy, Default)]
struct Adrs([u8; 32]);

impl Adrs {
    fn set_layer(&mut self, layer: u32) {
        self.0[0..4].copy_from_slice(&layer.to_be_bytes());
    }

    fn set_tree(&mut self, tree: u64) {
        self.0[4..8].fill(0);
        self.0[8..16].copy_from_slice(&tree.to_be_bytes());
    }

    fn set_type_and_clear(&mut self, ty: u32) {
        self.0[16..20].copy_from_slice(&ty.to_be_bytes());
        self.0[20..32].fill(0);
    }

    fn set_keypair(&mut self, kp: u32) {
        self.0[20..24].copy_from_slice(&kp.to_be_bytes());
    }

    fn keypair(&self) -> u32 {
        u32::from_be_bytes([self.0[20], self.0[21], self.0[22], self.0[23]])
    }

    fn set_chain(&mut self, chain: u32) {
        self.0[24..28].copy_from_slice(&chain.to_be_bytes());
    }

    fn set_tree_height(&mut self, h: u32) {
        self.0[24..28].copy_from_slice(&h.to_be_bytes());
    }

    fn set_hash(&mut self, hash: u32) {
        self.0[28..32].copy_from_slice(&hash.to_be_bytes());
    }

    fn set_tree_index(&mut self, idx: u32) {
        self.0[28..32].copy_from_slice(&idx.to_be_bytes());
    }

    /// 22-byte compressed address `ADRS^c` (FIPS 205 Section 11.2):
    /// `ADRS[3] || ADRS[8..16] || ADRS[19] || ADRS[20..32]`.
    fn compressed(&self) -> [u8; 22] {
        let mut c = [0u8; 22];
        c[0] = self.0[3];
        c[1..9].copy_from_slice(&self.0[8..16]);
        c[9] = self.0[19];
        c[10..22].copy_from_slice(&self.0[20..32]);
        c
    }
}

/// Pre-padded `SHA-256(PK.seed || toByte(0, 64 - n))` midstate shared by every
/// `F`, `H`, `T_l`, and `PRF` call under one `PK.seed`.
#[derive(Clone)]
struct Sha2Ctx {
    pk_seed: [u8; N],
    padded_state: Sha256,
}

impl Sha2Ctx {
    fn new(pk_seed: [u8; N]) -> Self {
        let mut block = [0u8; 64];
        block[..N].copy_from_slice(&pk_seed);
        let mut padded_state = Sha256::new();
        padded_state.update(&block);
        Self {
            pk_seed,
            padded_state,
        }
    }

    /// `F(PK.seed, ADRS, M1) = Trunc_n(SHA-256(PK.seed || 0^48 || ADRS^c || M1))`.
    fn f(&self, adrs: &Adrs, m1: &[u8; N]) -> [u8; N] {
        let mut h = self.padded_state.clone();
        h.update(&adrs.compressed());
        h.update(m1);
        trunc_n(&h.finalize())
    }

    /// `H(PK.seed, ADRS, M2) = Trunc_n(SHA-256(PK.seed || 0^48 || ADRS^c || M2))`.
    fn h(&self, adrs: &Adrs, left: &[u8; N], right: &[u8; N]) -> [u8; N] {
        let mut h = self.padded_state.clone();
        h.update(&adrs.compressed());
        h.update(left);
        h.update(right);
        trunc_n(&h.finalize())
    }

    /// `T_l(PK.seed, ADRS, M_l) = Trunc_n(SHA-256(PK.seed || 0^48 || ADRS^c || M_l))`.
    fn t_l(&self, adrs: &Adrs, chunks: &[[u8; N]]) -> [u8; N] {
        let mut h = self.padded_state.clone();
        h.update(&adrs.compressed());
        for c in chunks {
            h.update(c);
        }
        trunc_n(&h.finalize())
    }

    /// `PRF(PK.seed, SK.seed, ADRS) = Trunc_n(SHA-256(PK.seed || 0^48 || ADRS^c || SK.seed))`.
    fn prf(&self, sk_seed: &[u8; N], adrs: &Adrs) -> [u8; N] {
        let mut h = self.padded_state.clone();
        h.update(&adrs.compressed());
        h.update(sk_seed);
        trunc_n(&h.finalize())
    }

    /// `PRF_msg(SK.prf, opt_rand, M) = Trunc_n(HMAC-SHA-256(SK.prf, opt_rand || M))`.
    fn prf_msg_parts(&self, sk_prf: &[u8; N], opt_rand: &[u8; N], msg_parts: &[&[u8]]) -> [u8; N] {
        let mut digest = hmac_sha256(sk_prf, opt_rand, msg_parts);
        let out = trunc_n(&digest);
        super::zeroize_bytes(&mut digest);
        out
    }

    /// `H_msg(R, PK.seed, PK.root, M) = MGF1-SHA-256(R || PK.seed || SHA-256(R || PK.seed || PK.root || M), m)`.
    fn h_msg_parts(
        &self,
        r: &[u8; N],
        pk_root: &[u8; N],
        msg_parts: &[&[u8]],
        m: usize,
    ) -> Vec<u8> {
        let mut inner = Sha256::new();
        inner.update(r);
        inner.update(&self.pk_seed);
        inner.update(pk_root);
        for part in msg_parts {
            inner.update(part);
        }
        let digest = inner.finalize();
        let mut seed = [0u8; 2 * N + 32];
        seed[..N].copy_from_slice(r);
        seed[N..2 * N].copy_from_slice(&self.pk_seed);
        seed[2 * N..].copy_from_slice(&digest);
        mgf1_sha256(&seed, m)
    }
}

fn trunc_n(digest: &[u8; 32]) -> [u8; N] {
    let mut out = [0u8; N];
    out.copy_from_slice(&digest[..N]);
    out
}

fn hmac_sha256(key: &[u8], prefix: &[u8], parts: &[&[u8]]) -> [u8; 32] {
    let mut k_block = [0u8; 64];
    if key.len() > 64 {
        let mut kh = super::sha256(key);
        k_block[..32].copy_from_slice(&kh);
        super::zeroize_bytes(&mut kh);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5Cu8; 64];
    for i in 0..64 {
        ipad[i] ^= k_block[i];
        opad[i] ^= k_block[i];
    }
    let mut inner = Sha256::new();
    inner.update(&ipad);
    inner.update(prefix);
    for p in parts {
        inner.update(p);
    }
    let mut inner_hash = inner.finalize();
    let mut outer = Sha256::new();
    outer.update(&opad);
    outer.update(&inner_hash);
    let out = outer.finalize();
    super::zeroize_bytes(&mut k_block);
    super::zeroize_bytes(&mut ipad);
    super::zeroize_bytes(&mut opad);
    super::zeroize_bytes(&mut inner_hash);
    out
}

fn mgf1_sha256(seed: &[u8], out_len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(out_len);
    let mut counter = 0u32;
    while out.len() < out_len {
        let mut h = Sha256::new();
        h.update(seed);
        h.update(&counter.to_be_bytes());
        let block = h.finalize();
        let need = (out_len - out.len()).min(32);
        out.extend_from_slice(&block[..need]);
        counter += 1;
    }
    out
}

/// FIPS 205 Algorithm 5: `chain(X, i, s, PK.seed, ADRS)`.
fn wots_chain(ctx: &Sha2Ctx, x: [u8; N], start: usize, steps: usize, adrs: &mut Adrs) -> [u8; N] {
    let mut tmp = x;
    for j in start..(start + steps) {
        adrs.set_hash(j as u32);
        tmp = ctx.f(adrs, &tmp);
    }
    tmp
}

/// FIPS 205 Algorithm 4 (`base_2b`) specialized to `w = 16` (`b = 4`) + checksum.
fn wots_msg_nibbles(msg: &[u8; N]) -> [usize; WOTS_LEN] {
    let mut out = [0usize; WOTS_LEN];
    let mut csum: usize = 0;
    for i in 0..N {
        let hi = usize::from(msg[i] >> 4);
        let lo = usize::from(msg[i] & 0x0F);
        out[2 * i] = hi;
        out[2 * i + 1] = lo;
        csum += (WOTS_W - 1 - hi) + (WOTS_W - 1 - lo);
    }
    // `csum << 4` into 2 bytes, then extract `len2 = 3` base-16 nibbles (FIPS 205 Alg. 7).
    let shifted = csum << 4;
    let b0 = ((shifted >> 8) & 0xFF) as u8;
    let b1 = (shifted & 0xFF) as u8;
    out[WOTS_LEN1] = usize::from(b0 >> 4);
    out[WOTS_LEN1 + 1] = usize::from(b0 & 0x0F);
    out[WOTS_LEN1 + 2] = usize::from(b1 >> 4);
    debug_assert_eq!(WOTS_LEN1 + WOTS_LEN2, WOTS_LEN);
    out
}

/// FIPS 205 Algorithm 6: `wots_pkGen`.
fn wots_pk_gen(ctx: &Sha2Ctx, sk_seed: &[u8; N], adrs: &Adrs) -> [u8; N] {
    let mut sk_adrs = *adrs;
    sk_adrs.set_type_and_clear(TYPE_WOTS_PRF);
    sk_adrs.set_keypair(adrs.keypair());

    let mut chain_adrs = *adrs;
    let mut tmp = [[0u8; N]; WOTS_LEN];
    for (i, slot) in tmp.iter_mut().enumerate() {
        sk_adrs.set_chain(i as u32);
        let mut sk = ctx.prf(sk_seed, &sk_adrs);
        chain_adrs.set_chain(i as u32);
        *slot = wots_chain(ctx, sk, 0, WOTS_W - 1, &mut chain_adrs);
        super::zeroize_bytes(&mut sk);
    }
    let mut pk_adrs = *adrs;
    pk_adrs.set_type_and_clear(TYPE_WOTS_PK);
    pk_adrs.set_keypair(adrs.keypair());
    ctx.t_l(&pk_adrs, &tmp)
}

/// FIPS 205 Algorithm 7: `wots_sign`.
fn wots_sign(ctx: &Sha2Ctx, msg: &[u8; N], sk_seed: &[u8; N], adrs: &Adrs, out: &mut Vec<u8>) {
    let msg_digits = wots_msg_nibbles(msg);
    let mut sk_adrs = *adrs;
    sk_adrs.set_type_and_clear(TYPE_WOTS_PRF);
    sk_adrs.set_keypair(adrs.keypair());

    let mut chain_adrs = *adrs;
    for (i, &steps) in msg_digits.iter().enumerate() {
        sk_adrs.set_chain(i as u32);
        let mut sk = ctx.prf(sk_seed, &sk_adrs);
        chain_adrs.set_chain(i as u32);
        let sig_i = wots_chain(ctx, sk, 0, steps, &mut chain_adrs);
        super::zeroize_bytes(&mut sk);
        out.extend_from_slice(&sig_i);
    }
}

/// FIPS 205 Algorithm 8: `wots_pkFromSig`.
fn wots_pk_from_sig(ctx: &Sha2Ctx, sig: &[u8], msg: &[u8; N], adrs: &Adrs) -> [u8; N] {
    let msg_digits = wots_msg_nibbles(msg);
    let mut chain_adrs = *adrs;
    let mut tmp = [[0u8; N]; WOTS_LEN];
    for (i, &digit) in msg_digits.iter().enumerate() {
        let mut part = [0u8; N];
        part.copy_from_slice(&sig[i * N..(i + 1) * N]);
        chain_adrs.set_chain(i as u32);
        tmp[i] = wots_chain(ctx, part, digit, WOTS_W - 1 - digit, &mut chain_adrs);
    }
    let mut pk_adrs = *adrs;
    pk_adrs.set_type_and_clear(TYPE_WOTS_PK);
    pk_adrs.set_keypair(adrs.keypair());
    ctx.t_l(&pk_adrs, &tmp)
}

/// FIPS 205 Algorithm 9: `xmss_node` (iterative bottom-up tree stack for `O(h')` RAM).
fn xmss_node(
    ctx: &Sha2Ctx,
    sk_seed: &[u8; N],
    start_idx: u32,
    target_height: usize,
    base_adrs: &Adrs,
) -> [u8; N] {
    let leaves = 1u32 << target_height;
    let mut stack: Vec<([u8; N], usize)> = Vec::with_capacity(target_height + 1);
    let mut leaf_adrs = *base_adrs;
    let mut tree_adrs = *base_adrs;
    tree_adrs.set_type_and_clear(TYPE_TREE);

    for offset in 0..leaves {
        let idx = start_idx * leaves + offset;
        leaf_adrs.set_type_and_clear(TYPE_WOTS_HASH);
        leaf_adrs.set_keypair(idx);
        let mut node = wots_pk_gen(ctx, sk_seed, &leaf_adrs);
        let mut h = 0usize;
        let mut cur_idx = idx;
        while let Some(&(_, top_h)) = stack.last()
            && top_h == h
        {
            let (left, _) = stack.pop().expect("checked non-empty");
            h += 1;
            cur_idx >>= 1;
            tree_adrs.set_tree_height(h as u32);
            tree_adrs.set_tree_index(cur_idx);
            node = ctx.h(&tree_adrs, &left, &node);
        }
        stack.push((node, h));
    }
    stack.pop().expect("tree produced root").0
}

/// Computes an XMSS subtree's root AND authentication path for leaf `leaf_idx`
/// in a single linear pass over the `2^hp` leaves (2× faster than recomputing
/// sibling subtrees!).
fn xmss_sign_and_root(
    ctx: &Sha2Ctx,
    msg: &[u8; N],
    sk_seed: &[u8; N],
    leaf_idx: u32,
    hp: usize,
    base_adrs: &Adrs,
    out: &mut Vec<u8>,
) -> [u8; N] {
    let mut sig_adrs = *base_adrs;
    sig_adrs.set_type_and_clear(TYPE_WOTS_HASH);
    sig_adrs.set_keypair(leaf_idx);
    wots_sign(ctx, msg, sk_seed, &sig_adrs, out);

    let leaves = 1u32 << hp;
    let mut auth = vec![[0u8; N]; hp];
    let mut stack: Vec<([u8; N], usize)> = Vec::with_capacity(hp + 1);
    let mut leaf_adrs = *base_adrs;
    let mut tree_adrs = *base_adrs;
    tree_adrs.set_type_and_clear(TYPE_TREE);

    for idx in 0..leaves {
        leaf_adrs.set_type_and_clear(TYPE_WOTS_HASH);
        leaf_adrs.set_keypair(idx);
        let mut node = wots_pk_gen(ctx, sk_seed, &leaf_adrs);
        let mut h = 0usize;
        let mut cur_idx = idx;
        if (leaf_idx ^ 1) == idx && hp > 0 {
            auth[0] = node;
        }
        while let Some(&(_, top_h)) = stack.last()
            && top_h == h
        {
            let (left, _) = stack.pop().expect("checked non-empty");
            h += 1;
            cur_idx >>= 1;
            tree_adrs.set_tree_height(h as u32);
            tree_adrs.set_tree_index(cur_idx);
            node = ctx.h(&tree_adrs, &left, &node);
            if h < hp && ((leaf_idx >> h) ^ 1) == cur_idx {
                auth[h] = node;
            }
        }
        stack.push((node, h));
    }
    for sibling in &auth {
        out.extend_from_slice(sibling);
    }
    stack.pop().expect("xmss root").0
}

/// FIPS 205 Algorithm 11: `xmss_pkFromSig`.
fn xmss_pk_from_sig(
    ctx: &Sha2Ctx,
    idx: u32,
    sig_xmss: &[u8],
    msg: &[u8; N],
    hp: usize,
    base_adrs: &Adrs,
) -> [u8; N] {
    let mut adrs = *base_adrs;
    adrs.set_type_and_clear(TYPE_WOTS_HASH);
    adrs.set_keypair(idx);
    let wots_bytes = WOTS_LEN * N;
    let mut node = wots_pk_from_sig(ctx, &sig_xmss[..wots_bytes], msg, &adrs);

    adrs.set_type_and_clear(TYPE_TREE);
    let mut cur_idx = idx;
    for k in 0..hp {
        let mut sibling = [0u8; N];
        let off = wots_bytes + k * N;
        sibling.copy_from_slice(&sig_xmss[off..off + N]);
        adrs.set_tree_height((k + 1) as u32);
        let is_right = (cur_idx & 1) == 1;
        cur_idx >>= 1;
        adrs.set_tree_index(cur_idx);
        node = if is_right {
            ctx.h(&adrs, &sibling, &node)
        } else {
            ctx.h(&adrs, &node, &sibling)
        };
    }
    node
}

/// FIPS 205 Algorithm 14: `fors_skGen`.
fn fors_sk_gen(ctx: &Sha2Ctx, sk_seed: &[u8; N], adrs: &Adrs, idx: u32) -> [u8; N] {
    let mut sk_adrs = *adrs;
    sk_adrs.set_type_and_clear(TYPE_FORS_PRF);
    sk_adrs.set_keypair(adrs.keypair());
    sk_adrs.set_tree_height(0);
    sk_adrs.set_tree_index(idx);
    ctx.prf(sk_seed, &sk_adrs)
}

/// Extracts `k` `a`-bit big-endian integers from `md` (FIPS 205 Algorithm 4 `base_2b`).
fn base_2b_indices(md: &[u8], a: usize, k: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(k);
    let mut total: u64 = 0;
    let mut bits: usize = 0;
    let mut byte_idx = 0usize;
    let mask = (1u64 << a) - 1;
    for _ in 0..k {
        while bits < a {
            total = (total << 8) | u64::from(md[byte_idx]);
            byte_idx += 1;
            bits += 8;
        }
        bits -= a;
        out.push(((total >> bits) & mask) as u32);
    }
    out
}

/// FIPS 205 Algorithms 16 + 17 combined in one linear pass per FORS tree:
/// appends `SIG_FORS` to `out` and returns `PK_FORS`.
fn fors_sign_and_pk(
    ctx: &Sha2Ctx,
    md: &[u8],
    sk_seed: &[u8; N],
    adrs: &Adrs,
    params: Params,
    out: &mut Vec<u8>,
) -> [u8; N] {
    let indices = base_2b_indices(md, params.a, params.k);
    let tree_leaves = 1u32 << params.a;
    let mut roots = Vec::with_capacity(params.k);
    let mut tree_adrs = *adrs;
    tree_adrs.set_type_and_clear(TYPE_FORS_TREE);
    tree_adrs.set_keypair(adrs.keypair());

    for (i, &target_offset) in indices.iter().enumerate() {
        let base_idx = (i as u32) * tree_leaves;
        let sk_val = fors_sk_gen(ctx, sk_seed, adrs, base_idx + target_offset);
        out.extend_from_slice(&sk_val);

        let mut auth = vec![[0u8; N]; params.a];
        let mut stack: Vec<([u8; N], usize)> = Vec::with_capacity(params.a + 1);
        for offset in 0..tree_leaves {
            let leaf_global = base_idx + offset;
            let mut sk = fors_sk_gen(ctx, sk_seed, adrs, leaf_global);
            tree_adrs.set_tree_height(0);
            tree_adrs.set_tree_index(leaf_global);
            let mut node = ctx.f(&tree_adrs, &sk);
            super::zeroize_bytes(&mut sk);
            let mut h = 0usize;
            let mut cur_idx = leaf_global;
            if (target_offset ^ 1) == offset && params.a > 0 {
                auth[0] = node;
            }
            while let Some(&(_, top_h)) = stack.last()
                && top_h == h
            {
                let (left, _) = stack.pop().expect("checked non-empty");
                h += 1;
                cur_idx >>= 1;
                tree_adrs.set_tree_height(h as u32);
                tree_adrs.set_tree_index(cur_idx);
                node = ctx.h(&tree_adrs, &left, &node);
                if h < params.a && (((base_idx + target_offset) >> h) ^ 1) == cur_idx {
                    auth[h] = node;
                }
            }
            stack.push((node, h));
        }
        for sibling in &auth {
            out.extend_from_slice(sibling);
        }
        roots.push(stack.pop().expect("fors root").0);
    }

    let mut pk_adrs = *adrs;
    pk_adrs.set_type_and_clear(TYPE_FORS_ROOTS);
    pk_adrs.set_keypair(adrs.keypair());
    ctx.t_l(&pk_adrs, &roots)
}

/// FIPS 205 Algorithm 17: `fors_pkFromSig`.
fn fors_pk_from_sig(
    ctx: &Sha2Ctx,
    sig_fors: &[u8],
    md: &[u8],
    adrs: &Adrs,
    params: Params,
) -> [u8; N] {
    let indices = base_2b_indices(md, params.a, params.k);
    let mut roots = Vec::with_capacity(params.k);
    let mut tree_adrs = *adrs;
    tree_adrs.set_type_and_clear(TYPE_FORS_TREE);
    tree_adrs.set_keypair(adrs.keypair());
    let stride = (params.a + 1) * N;

    for (i, &offset) in indices.iter().enumerate() {
        let slice = &sig_fors[i * stride..(i + 1) * stride];
        let mut sk = [0u8; N];
        sk.copy_from_slice(&slice[..N]);
        let mut idx = (i as u32) * (1u32 << params.a) + offset;
        tree_adrs.set_tree_height(0);
        tree_adrs.set_tree_index(idx);
        let mut node = ctx.f(&tree_adrs, &sk);
        for j in 0..params.a {
            let mut sibling = [0u8; N];
            sibling.copy_from_slice(&slice[(j + 1) * N..(j + 2) * N]);
            tree_adrs.set_tree_height((j + 1) as u32);
            let is_right = (idx & 1) == 1;
            idx >>= 1;
            tree_adrs.set_tree_index(idx);
            node = if is_right {
                ctx.h(&tree_adrs, &sibling, &node)
            } else {
                ctx.h(&tree_adrs, &node, &sibling)
            };
        }
        roots.push(node);
    }

    let mut pk_adrs = *adrs;
    pk_adrs.set_type_and_clear(TYPE_FORS_ROOTS);
    pk_adrs.set_keypair(adrs.keypair());
    ctx.t_l(&pk_adrs, &roots)
}

/// Splits `digest` (length `m`) into `(md, idx_tree, idx_leaf)` per FIPS 205 Algorithm 19/20.
fn split_digest(digest: &[u8], params: Params) -> (&[u8], u64, u32) {
    let md_len = (params.k * params.a).div_ceil(8);
    let tree_bits = params.h - params.hp;
    let tree_bytes = tree_bits.div_ceil(8);
    let leaf_bytes = params.hp.div_ceil(8);
    let md = &digest[..md_len];
    let tmp_tree = &digest[md_len..md_len + tree_bytes];
    let tmp_leaf = &digest[md_len + tree_bytes..md_len + tree_bytes + leaf_bytes];

    let mut idx_tree = 0u64;
    for &b in tmp_tree {
        idx_tree = (idx_tree << 8) | u64::from(b);
    }
    if tree_bits < 64 {
        idx_tree &= (1u64 << tree_bits) - 1;
    }

    let mut idx_leaf = 0u32;
    for &b in tmp_leaf {
        idx_leaf = (idx_leaf << 8) | u32::from(b);
    }
    idx_leaf &= (1u32 << params.hp) - 1;
    (md, idx_tree, idx_leaf)
}

/// FIPS 205 Algorithm 18: `slh_keygen_internal(SK.seed, SK.prf, PK.seed)`.
pub fn keygen_internal(
    params: Params,
    sk_seed: [u8; N],
    sk_prf: [u8; N],
    pk_seed: [u8; N],
) -> ([u8; SK_BYTES], [u8; PK_BYTES]) {
    let ctx = Sha2Ctx::new(pk_seed);
    let mut adrs = Adrs::default();
    adrs.set_layer((params.d - 1) as u32);
    let pk_root = xmss_node(&ctx, &sk_seed, 0, params.hp, &adrs);

    let mut pk = [0u8; PK_BYTES];
    pk[..N].copy_from_slice(&pk_seed);
    pk[N..].copy_from_slice(&pk_root);

    let mut sk = [0u8; SK_BYTES];
    sk[..N].copy_from_slice(&sk_seed);
    sk[N..2 * N].copy_from_slice(&sk_prf);
    sk[2 * N..3 * N].copy_from_slice(&pk_seed);
    sk[3 * N..4 * N].copy_from_slice(&pk_root);
    (sk, pk)
}

/// Validates that an `SLH-DSA` secret key and public key are cryptographically consistent.
pub fn validate_keypair(
    params: Params,
    sk: &[u8; SK_BYTES],
    pk: &[u8; PK_BYTES],
) -> Result<(), String> {
    if !super::ct_eq_bytes(&sk[2 * N..4 * N], pk) {
        return Err(
            "SLH-DSA secret key does not match public key (PK.seed / PK.root mismatch)".into(),
        );
    }
    let mut sk_seed = [0u8; N];
    let mut pk_seed = [0u8; N];
    sk_seed.copy_from_slice(&sk[..N]);
    pk_seed.copy_from_slice(&sk[2 * N..3 * N]);
    let ctx = Sha2Ctx::new(pk_seed);
    let mut adrs = Adrs::default();
    adrs.set_layer((params.d - 1) as u32);
    let expected_root = xmss_node(&ctx, &sk_seed, 0, params.hp, &adrs);
    super::zeroize_bytes(&mut sk_seed);
    if !super::ct_eq_bytes(&expected_root, &pk[N..]) {
        return Err("SLH-DSA secret key SK.seed does not derive PK.root".into());
    }
    Ok(())
}

/// FIPS 205 Algorithm 19: `slh_sign_internal(M, SK, addrnd)` (deterministic when `addrnd` is `None`).
pub fn sign_internal(
    params: Params,
    msg: &[u8],
    sk: &[u8; SK_BYTES],
    addrnd: Option<[u8; N]>,
) -> Vec<u8> {
    sign_parts(params, &[msg], sk, addrnd)
}

fn sign_parts(
    params: Params,
    msg_parts: &[&[u8]],
    sk: &[u8; SK_BYTES],
    addrnd: Option<[u8; N]>,
) -> Vec<u8> {
    let mut sk_seed = [0u8; N];
    let mut sk_prf = [0u8; N];
    let mut pk_seed = [0u8; N];
    let mut pk_root = [0u8; N];
    sk_seed.copy_from_slice(&sk[..N]);
    sk_prf.copy_from_slice(&sk[N..2 * N]);
    pk_seed.copy_from_slice(&sk[2 * N..3 * N]);
    pk_root.copy_from_slice(&sk[3 * N..4 * N]);

    let ctx = Sha2Ctx::new(pk_seed);
    let mut opt_rand = addrnd.unwrap_or(pk_seed);
    let r = ctx.prf_msg_parts(&sk_prf, &opt_rand, msg_parts);
    super::zeroize_bytes(&mut sk_prf);
    super::zeroize_bytes(&mut opt_rand);

    let mut sig = Vec::with_capacity(params.sig_bytes);
    sig.extend_from_slice(&r);

    let digest = ctx.h_msg_parts(&r, &pk_root, msg_parts, params.m);
    let (md, mut idx_tree, mut idx_leaf) = split_digest(&digest, params);

    let mut adrs = Adrs::default();
    adrs.set_tree(idx_tree);
    adrs.set_type_and_clear(TYPE_FORS_TREE);
    adrs.set_keypair(idx_leaf);
    let mut cur_root = fors_sign_and_pk(&ctx, md, &sk_seed, &adrs, params, &mut sig);

    // Hypertree sign (FIPS 205 Algorithm 12).
    let leaf_mask = (1u64 << params.hp) - 1;
    for layer in 0..params.d {
        let mut ht_adrs = Adrs::default();
        ht_adrs.set_layer(layer as u32);
        ht_adrs.set_tree(idx_tree);
        cur_root = xmss_sign_and_root(
            &ctx, &cur_root, &sk_seed, idx_leaf, params.hp, &ht_adrs, &mut sig,
        );
        idx_leaf = (idx_tree & leaf_mask) as u32;
        idx_tree >>= params.hp;
    }
    super::zeroize_bytes(&mut sk_seed);
    debug_assert_eq!(sig.len(), params.sig_bytes);
    sig
}

/// FIPS 205 Algorithm 20: `slh_verify_internal(M, SIG, PK)`.
pub fn verify_internal(params: Params, msg: &[u8], sig: &[u8], pk: &[u8; PK_BYTES]) -> bool {
    verify_parts(params, &[msg], sig, pk)
}

fn verify_parts(params: Params, msg_parts: &[&[u8]], sig: &[u8], pk: &[u8; PK_BYTES]) -> bool {
    if sig.len() != params.sig_bytes {
        return false;
    }
    let mut pk_seed = [0u8; N];
    let mut pk_root = [0u8; N];
    pk_seed.copy_from_slice(&pk[..N]);
    pk_root.copy_from_slice(&pk[N..]);

    let ctx = Sha2Ctx::new(pk_seed);
    let mut r = [0u8; N];
    r.copy_from_slice(&sig[..N]);
    let digest = ctx.h_msg_parts(&r, &pk_root, msg_parts, params.m);
    let (md, mut idx_tree, mut idx_leaf) = split_digest(&digest, params);

    let fors_bytes = params.k * (1 + params.a) * N;
    let sig_fors = &sig[N..N + fors_bytes];
    let mut adrs = Adrs::default();
    adrs.set_tree(idx_tree);
    adrs.set_type_and_clear(TYPE_FORS_TREE);
    adrs.set_keypair(idx_leaf);
    let mut cur_node = fors_pk_from_sig(&ctx, sig_fors, md, &adrs, params);

    // Hypertree verify (FIPS 205 Algorithm 13).
    let xmss_bytes = (WOTS_LEN + params.hp) * N;
    let leaf_mask = (1u64 << params.hp) - 1;
    let mut off = N + fors_bytes;
    for layer in 0..params.d {
        let mut ht_adrs = Adrs::default();
        ht_adrs.set_layer(layer as u32);
        ht_adrs.set_tree(idx_tree);
        cur_node = xmss_pk_from_sig(
            &ctx,
            idx_leaf,
            &sig[off..off + xmss_bytes],
            &cur_node,
            params.hp,
            &ht_adrs,
        );
        off += xmss_bytes;
        idx_leaf = (idx_tree & leaf_mask) as u32;
        idx_tree >>= params.hp;
    }
    super::ct_eq_bytes(&cur_node, &pk_root)
}

/// FIPS 205 Algorithm 22 (`slh_sign` pure external interface with domain context `ctx`, `len <= 255`).
pub fn sign(
    params: Params,
    msg: &[u8],
    ctx: &[u8],
    sk: &[u8; SK_BYTES],
    addrnd: Option<[u8; N]>,
) -> Result<Vec<u8>, String> {
    if ctx.len() > 255 {
        return Err("SLH-DSA context length exceeds 255 bytes".into());
    }
    let header = [0u8, ctx.len() as u8];
    Ok(sign_parts(params, &[&header, ctx, msg], sk, addrnd))
}

/// FIPS 205 Algorithm 24 (`slh_verify` pure external interface with domain context `ctx`, `len <= 255`).
pub fn verify(params: Params, msg: &[u8], sig: &[u8], ctx: &[u8], pk: &[u8; PK_BYTES]) -> bool {
    if ctx.len() > 255 {
        return false;
    }
    let header = [0u8, ctx.len() as u8];
    verify_parts(params, &[&header, ctx, msg], sig, pk)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unhex(s: &str) -> Vec<u8> {
        let bytes = s.as_bytes();
        assert_eq!(bytes.len() % 2, 0);
        (0..bytes.len())
            .step_by(2)
            .map(|i| {
                u8::from_str_radix(std::str::from_utf8(&bytes[i..i + 2]).unwrap(), 16).unwrap()
            })
            .collect()
    }

    fn hex(bytes: &[u8]) -> String {
        let mut out = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            out.push_str(&format!("{b:02x}"));
        }
        out
    }

    #[test]
    fn slh_dsa_sha2_128f_matches_official_nist_fips_205_acvp_vectors() {
        // Official NIST ACVP `SLH-DSA-keyGen-FIPS205` tcId 21 (`SLH-DSA-SHA2-128f`).
        let sk_seed: [u8; 16] = unhex("E5A7E79DC46B94BDE6CBFFC93ECAD53C")
            .try_into()
            .unwrap();
        let sk_prf: [u8; 16] = unhex("2598A43798E5E2B37CE6554EE2E0B94A")
            .try_into()
            .unwrap();
        let pk_seed: [u8; 16] = unhex("0FE9F62E3BFE273BA8E205BF8B4D8E24")
            .try_into()
            .unwrap();
        let expected_pk = "0fe9f62e3bfe273ba8e205bf8b4d8e2487bdf348ee063567c9e4f05fbd7bd7a6";
        let (sk, pk) = keygen_internal(SHA2_128F, sk_seed, sk_prf, pk_seed);
        assert_eq!(hex(&pk), expected_pk);
        assert_eq!(&sk[32..64], &pk);

        // Official NIST ACVP `SLH-DSA-sigGen-FIPS205` external deterministic vector (`SLH-DSA-SHA2-128f`).
        let sig_sk: [u8; 64] = unhex(
            "752364B11C55174659B4F7FB2DDC81DF0365D75A7CC3291A18481E1ACF6435C6CD5FE6E49FC41D8235A6AFEC23AA4EF68FF25FD2B175C845D1C119E4A114927D",
        )
        .try_into()
        .unwrap();
        let sig_pk: [u8; 32] = sig_sk[32..64].try_into().unwrap();
        let ctx_bytes = unhex(
            "C775C2F94D6EB8224BE18E524116740943105EE4ED109BD8CE24907DD4A9D1844A92BFCE30A7B0EEB0FFEC44426EB6E0F7DD99A843BDBB8744F3A1FE5D69213726D0C0F8F76CE7DCB9A2A2A897DFCC7022EDE7F5E1F7550B8AB63B17846A9053A884240FDED9CEDED37AA098C8453D7F0B2668EEBCC9BB4BDF9FD1C64BBA57593A6AEED55FD7978BDCA3BF9C4335AA5C7C86D2DCC4CBBD975984E77564AA829217E3CD73A2BA06DD022CBA7A6015CFC6153570CE4C6E3D08DE909065B599B8961E1FB212FBC091ED541E4A01D49C27EAEA9C0F1C41A1B2C9F6C93433A85AFC4D2E8E178800BA632552B16FFF3734D212C439C0B1E6E62435A8",
        );
        let msg = unhex("B2");
        let sig = sign(SHA2_128F, &msg, &ctx_bytes, &sig_sk, None).unwrap();
        assert_eq!(sig.len(), 17088);
        assert_eq!(
            hex(&super::super::sha256(&sig)),
            "1fc7c2f71d5ce21ea1aaf22d59fe793e69a54c7ca17cd31f67bed5ef4cc634d9"
        );
        assert!(verify(SHA2_128F, &msg, &sig, &ctx_bytes, &sig_pk));

        // Flipping any single bit must fail verification.
        let mut tampered = sig;
        tampered[42] ^= 0x01;
        assert!(!verify(SHA2_128F, &msg, &tampered, &ctx_bytes, &sig_pk));
    }

    #[test]
    fn slh_dsa_sha2_128s_matches_official_nist_fips_205_acvp_vectors() {
        // Official NIST ACVP `SLH-DSA-keyGen-FIPS205` tcId 1 (`SLH-DSA-SHA2-128s`).
        let sk_seed: [u8; 16] = unhex("1010A04FBDBBE331EF54E52B4E58BCB0")
            .try_into()
            .unwrap();
        let sk_prf: [u8; 16] = unhex("0A7334AC5998AF386CD155D989D6246C")
            .try_into()
            .unwrap();
        let pk_seed: [u8; 16] = unhex("50DB57E8F03F02B7C670E4611F07C8CF")
            .try_into()
            .unwrap();
        let expected_pk = "50db57e8f03f02b7c670e4611f07c8cf3c91e93cd3e8586312337465d64b2056";
        let (_, pk) = keygen_internal(SHA2_128S, sk_seed, sk_prf, pk_seed);
        assert_eq!(hex(&pk), expected_pk);

        // Official NIST ACVP `SLH-DSA-sigGen-FIPS205` external deterministic vector (`SLH-DSA-SHA2-128s`).
        let sig_sk: [u8; 64] = unhex(
            "CA58593F2303FB6EAF4784AB999F13DA13A87CAE95364FB9A5D11BCFB9967396D4E33A6B717C95B9248FBA2ECDDA072EE8640389B0C5CC723BD07642F59F6357",
        )
        .try_into()
        .unwrap();
        let sig_pk: [u8; 32] = sig_sk[32..64].try_into().unwrap();
        let ctx_bytes = unhex(
            "EBEE60C0E22046D478968A115C54AB447B1D8A9407D634DA348B1B8659272D1502AE626C7F3A609E3A0072E3DB9B8A7F38F5F053F200B14E5BDFFA42BF80D4EB7A66AC",
        );
        let msg = unhex("E7");
        let sig = sign(SHA2_128S, &msg, &ctx_bytes, &sig_sk, None).unwrap();
        assert_eq!(sig.len(), 7856);
        assert_eq!(
            hex(&super::super::sha256(&sig)),
            "174d85454652fac6a43517dbc38012de37acf14ff603291ba754d46c4a0cc83a"
        );
        assert!(verify(SHA2_128S, &msg, &sig, &ctx_bytes, &sig_pk));
    }

    #[test]
    fn slh_dsa_negative_boundary_hedged_and_keypair_validation() {
        let (sk, pk) = keygen_internal(SHA2_128F, [0x11; N], [0x22; N], [0x33; N]);
        assert!(validate_keypair(SHA2_128F, &sk, &pk).is_ok());

        // Context boundary: 255 allowed, 256 rejected.
        let ctx255 = [0xCDu8; 255];
        let ctx256 = [0xCDu8; 256];
        let msg = b"slh-boundary-test";
        let sig255 = sign(SHA2_128F, msg, &ctx255, &sk, None).expect("ctx len 255 succeeds");
        assert!(verify(SHA2_128F, msg, &sig255, &ctx255, &pk));
        assert!(sign(SHA2_128F, msg, &ctx256, &sk, None).is_err());
        assert!(!verify(SHA2_128F, msg, &sig255, &ctx256, &pk));

        // Hedged signing differs from deterministic and verifies cleanly.
        let sig_det = sign(SHA2_128F, msg, b"ctx", &sk, None).unwrap();
        let sig_hedged = sign(SHA2_128F, msg, b"ctx", &sk, Some([0x99; N])).unwrap();
        assert_ne!(sig_det, sig_hedged);
        assert!(verify(SHA2_128F, msg, &sig_hedged, b"ctx", &pk));

        // Truncated, extended, and tampered signatures rejected.
        assert!(!verify(
            SHA2_128F,
            msg,
            &sig_det[..sig_det.len() - 1],
            b"ctx",
            &pk
        ));
        let mut long_sig = sig_det.clone();
        long_sig.push(0);
        assert!(!verify(SHA2_128F, msg, &long_sig, b"ctx", &pk));
        for idx in [0usize, N, sig_det.len() - 1] {
            let mut tampered = sig_det.clone();
            tampered[idx] ^= 0x01;
            assert!(!verify(SHA2_128F, msg, &tampered, b"ctx", &pk));
        }

        // Keypair consistency checks catch PK.seed, PK.root, and SK.seed mismatches.
        let mut bad_sk_seed = sk;
        bad_sk_seed[0] ^= 1;
        assert!(validate_keypair(SHA2_128F, &bad_sk_seed, &pk).is_err());

        let mut bad_pk_seed = sk;
        bad_pk_seed[2 * N] ^= 1;
        assert!(validate_keypair(SHA2_128F, &bad_pk_seed, &pk).is_err());

        let mut bad_pk_root = sk;
        bad_pk_root[3 * N] ^= 1;
        assert!(validate_keypair(SHA2_128F, &bad_pk_root, &pk).is_err());
    }
}
