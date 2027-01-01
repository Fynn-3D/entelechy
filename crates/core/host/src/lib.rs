#![warn(missing_docs)]
//! Host Core (L1).
//!
//! The Host owns primitive resources and hands out opaque handles; it
//! holds no product logic. Every resource has one owner, an explicit
//! budget, and a handle that is invalid after release.
//!
//! The one resource is a Field: a [`Domain`] of elements laid out by a
//! [`Schema`]. A Kernel sees one 32-bit word per scalar (two for a 64-bit
//! one); memory may keep a scalar narrower ([`Encoding`]). An image is a
//! grid of four-float elements; the pixel helpers are views of it.

pub mod block;
pub mod encoding;
pub mod mip;

pub use block::{BlockFormat, BlockHint, CompressedBlocks};
pub use encoding::Encoding;
pub use mip::MipPyramid;

use std::any::Any;
use std::fmt;
use std::sync::Arc;

/// Opaque handle to a Host-owned Field, images included. Its generation
/// keeps a released slot out of reach of stale copies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Handle {
    index: u32,
    generation: u32,
}

impl fmt::Display for Handle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "field#{}.{}", self.index, self.generation)
    }
}

/// One RGBA pixel with linear float components.
pub type Pixel = [f32; 4];

/// What one word of an element is to a Kernel. `Double` and `Long` words
/// come in pairs, low first, and are kept whole; the 32-bit kinds may be
/// kept narrower ([`Encoding`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Scalar {
    /// An `f32`.
    Float,
    /// An `i32`.
    Int,
    /// A `0` or `1`.
    Bool,
    /// One word of an `f64`, low first.
    Double,
    /// One word of an `i64`, low first.
    Long,
}

impl Scalar {
    fn letter(self) -> &'static str {
        match self {
            Self::Float => "f",
            Self::Int => "i",
            Self::Bool => "b",
            Self::Double => "d",
            Self::Long => "l",
        }
    }

    /// Words a scalar of this kind takes.
    pub fn words(self) -> usize {
        match self {
            Self::Double | Self::Long => 2,
            _ => 1,
        }
    }

    fn noun(self) -> (&'static str, &'static str) {
        match self {
            Self::Float => ("float", "floats"),
            Self::Int => ("integer", "integers"),
            Self::Bool => ("boolean", "booleans"),
            Self::Double => ("double", "doubles"),
            Self::Long => ("long", "longs"),
        }
    }
}

/// The flattened element layout of a Field: scalars in declaration order,
/// each with its encoding. Names live in the declaring Kernel.
///
/// Elements are packed little-endian, scalar after scalar and element
/// after element. Every scalar sits at a multiple of its own size, so
/// none crosses a 32-bit word.
/// Shared: a copy is the same layout, at no cost.
#[derive(Clone)]
pub struct Schema(std::sync::Arc<Laid>);

impl Eq for Schema {}

/// What a [`Schema`] holds.
struct Laid {
    scalars: Vec<Scalar>,
    encodings: Vec<Encoding>,
    /// Each scalar's byte offset in the element.
    offsets: Vec<usize>,
    /// Bytes an element takes.
    bytes: usize,
    /// Fingerprint of the layout, so distinct layouts part without walking
    /// their scalars.
    hash: u64,
}

impl PartialEq for Schema {
    fn eq(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.0, &other.0)
            || (self.0.hash == other.0.hash
                && self.0.bytes == other.0.bytes
                && self.0.scalars == other.0.scalars
                && self.0.encodings == other.0.encodings)
    }
}

impl std::hash::Hash for Schema {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u64(self.0.hash);
    }
}

impl fmt::Debug for Schema {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Schema")
            .field("scalars", &self.0.scalars)
            .field("encodings", &self.0.encodings)
            .field("offsets", &self.0.offsets)
            .field("bytes", &self.0.bytes)
            .finish()
    }
}

impl Schema {
    /// Builds a schema from scalars in order, each a whole word.
    pub fn new(scalars: Vec<Scalar>) -> Self {
        let encodings = vec![Encoding::Word; scalars.len()];
        Self::encoded(scalars, encodings).expect("words always lay out")
    }

    /// Builds a schema whose scalars are kept as `encodings`. Refused when
    /// an encoding does not fit its scalar or a scalar would be misaligned.
    pub fn encoded(scalars: Vec<Scalar>, encodings: Vec<Encoding>) -> Result<Self, String> {
        if scalars.len() != encodings.len() {
            return Err(format!(
                "{} scalars and {} encodings",
                scalars.len(),
                encodings.len()
            ));
        }
        let mut offsets = Vec::with_capacity(scalars.len());
        let mut bytes = 0;
        let mut widest = 1;
        let mut k = 0;
        while k < scalars.len() {
            let scalar = scalars[k];
            if scalar.words() == 2 && scalars.get(k + 1) != Some(&scalar) {
                return Err(format!(
                    "a {} is two words, and word {k} has no partner",
                    scalar.noun().0
                ));
            }
            k += scalar.words();
        }
        for (scalar, encoding) in scalars.iter().zip(&encodings) {
            if !encoding.fits(*scalar) {
                return Err(format!(
                    "a {} cannot be kept as `{encoding}`",
                    scalar.noun().0
                ));
            }
            let size = encoding.bytes();
            if bytes % size != 0 {
                return Err(format!(
                    "a `{encoding}` scalar would sit at byte {bytes}, which is not a multiple of its size"
                ));
            }
            offsets.push(bytes);
            bytes += size;
            widest = widest.max(size);
        }
        if bytes % widest != 0 {
            return Err(format!(
                "an element of {bytes} bytes would leave the next one's scalars off their size"
            ));
        }
        let hash = {
            use std::hash::{Hash, Hasher};
            struct Fold(u64);
            impl Hasher for Fold {
                fn write(&mut self, bytes: &[u8]) {
                    for &b in bytes {
                        self.0 = (self.0.rotate_left(5) ^ u64::from(b))
                            .wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
                    }
                }
                fn finish(&self) -> u64 {
                    let h = self.0;
                    (h ^ (h >> 29)).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95) ^ (h >> 32)
                }
            }
            let mut h = Fold(0);
            bytes.hash(&mut h);
            scalars.hash(&mut h);
            encodings.hash(&mut h);
            h.finish()
        };
        Ok(Self(std::sync::Arc::new(Laid {
            scalars,
            encodings,
            offsets,
            bytes,
            hash,
        })))
    }

    /// The same scalars, every one kept as `encoding`.
    pub fn with_encoding(&self, encoding: Encoding) -> Result<Self, String> {
        Self::encoded(self.0.scalars.clone(), vec![encoding; self.0.scalars.len()])
    }

    /// The layout of a pixel: four floats.
    pub fn pixel() -> Self {
        Self::new(vec![Scalar::Float; 4])
    }

    /// The scalars in order, as a Kernel sees them.
    pub fn scalars(&self) -> &[Scalar] {
        &self.0.scalars
    }

    /// How each scalar is kept.
    pub fn encodings(&self) -> &[Encoding] {
        &self.0.encodings
    }

    /// Each scalar's byte offset within an element.
    pub fn offsets(&self) -> &[usize] {
        &self.0.offsets
    }

    /// The one encoding every scalar is kept in, when there is one.
    pub fn uniform_encoding(&self) -> Option<Encoding> {
        let first = *self.0.encodings.first()?;
        self.0
            .encodings
            .iter()
            .all(|e| *e == first)
            .then_some(first)
    }

    /// Words a Kernel sees per element: one per scalar.
    pub fn value_words(&self) -> usize {
        self.0.scalars.len()
    }

    /// Bytes an element takes in memory.
    pub fn element_bytes(&self) -> usize {
        self.0.bytes
    }

    /// Whether every scalar is kept as a whole word.
    pub fn is_wide(&self) -> bool {
        self.0.encodings.iter().all(|e| *e == Encoding::Word)
    }

    /// Words of memory `count` elements take, rounded up to a whole word.
    pub fn storage_words(&self, count: usize) -> usize {
        // Counted in 64 bits, so a 32-bit `usize` cannot overflow.
        let words = (count as u64)
            .saturating_mul(self.0.bytes as u64)
            .div_ceil(4);
        usize::try_from(words).unwrap_or(usize::MAX)
    }

    /// The Kernel's word for scalar `scalar` of element `element`, widened.
    #[inline]
    pub fn load(&self, storage: &[u32], element: usize, scalar: usize) -> u32 {
        let encoding = self.0.encodings[scalar];
        let byte = element * self.0.bytes + self.0.offsets[scalar];
        let bits = encoding::load(storage, byte, encoding.bytes());
        encoding.decode(self.0.scalars[scalar], bits)
    }

    /// Narrows `word` into scalar `scalar` of element `element`.
    #[inline]
    pub fn store(&self, storage: &mut [u32], element: usize, scalar: usize, word: u32) {
        let encoding = self.0.encodings[scalar];
        let byte = element * self.0.bytes + self.0.offsets[scalar];
        encoding::store(storage, byte, encoding.bytes(), encoding.encode(word));
    }

    /// The memory `count` elements of Kernel words take, narrowed.
    pub fn pack(&self, values: &[u32]) -> Vec<u32> {
        if self.is_wide() {
            return values.to_vec();
        }
        let per = self.value_words().max(1);
        let count = values.len() / per;
        let mut storage = vec![0; self.storage_words(count)];
        for (element, words) in values.chunks_exact(per).enumerate() {
            for (scalar, word) in words.iter().enumerate() {
                self.store(&mut storage, element, scalar, *word);
            }
        }
        storage
    }

    /// The Kernel's words of `count` elements kept in `storage`, widened.
    pub fn unpack(&self, storage: &[u32], count: usize) -> Vec<u32> {
        if self.is_wide() {
            return storage[..count * self.value_words()].to_vec();
        }
        let mut values = Vec::with_capacity(count * self.value_words());
        for element in 0..count {
            for scalar in 0..self.value_words() {
                values.push(self.load(storage, element, scalar));
            }
        }
        values
    }

    /// Whether elements are pixels: four floats, however they are kept.
    pub fn is_pixel(&self) -> bool {
        self.0.scalars.len() == 4 && self.0.scalars.iter().all(|s| *s == Scalar::Float)
    }

    /// Whether a Field of this layout over `domain` is a picture: a Grid
    /// of pixels. The one rule for what is shown, read and written as an
    /// image; a row or a volume of pixels is not one.
    pub fn is_picture(&self, domain: Domain) -> bool {
        self.is_pixel() && domain.shape() == Shape::Grid
    }

    /// The layout for a diagnostic ("four floats kept as unorm8"); `Display`
    /// writes the spelling files and the wire carry.
    pub fn describe(&self) -> String {
        let kept = match self.uniform_encoding() {
            Some(Encoding::Word) | None if self.is_wide() => String::new(),
            Some(encoding) => format!(" kept as {encoding}"),
            None => format!(" kept as {self}"),
        };
        if self.is_pixel() {
            return format!("four floats (a pixel){kept}");
        }
        if self.0.scalars.is_empty() {
            return "nothing".to_owned();
        }
        let mut runs: Vec<(Scalar, usize)> = Vec::new();
        for scalar in &self.0.scalars {
            match runs.last_mut() {
                Some((last, count)) if last == scalar => *count += 1,
                _ => runs.push((*scalar, 1)),
            }
        }
        for (scalar, count) in &mut runs {
            *count /= scalar.words();
        }
        let counted = |scalar: Scalar, count: usize| {
            let (one, many) = scalar.noun();
            let name = if count == 1 { one } else { many };
            let how_many = match count {
                1 => "one".to_owned(),
                2 => "two".to_owned(),
                3 => "three".to_owned(),
                4 => "four".to_owned(),
                other => other.to_string(),
            };
            format!("{how_many} {name}")
        };
        let parts: Vec<String> = runs
            .into_iter()
            .map(|(scalar, count)| counted(scalar, count))
            .collect();
        let listed = match parts.len() {
            1 => parts[0].clone(),
            _ => format!(
                "{} and {}",
                parts[..parts.len() - 1].join(", "),
                parts[parts.len() - 1]
            ),
        };
        format!("{listed}{kept}")
    }
}

impl std::str::FromStr for Schema {
    type Err = String;

    /// Parses the spelling `Display` writes: `f`, `i`, `b`, `d`, `l`, comma
    /// separated, each with `:encoding` when narrower than a word
    /// (`f:unorm8`). `d` and `l` are 64-bit scalars of two words.
    fn from_str(text: &str) -> Result<Self, String> {
        let mut scalars = Vec::new();
        let mut encodings = Vec::new();
        for part in text.split(',') {
            let (letter, kept) = match part.trim().split_once(':') {
                Some((letter, kept)) => (letter, Some(kept)),
                None => (part.trim(), None),
            };
            let scalar = match letter {
                "f" => Scalar::Float,
                "i" => Scalar::Int,
                "b" => Scalar::Bool,
                "d" => Scalar::Double,
                "l" => Scalar::Long,
                other => return Err(format!("`{other}` is not a scalar (f, i, b, d, or l)")),
            };
            let encoding = match kept {
                None => Encoding::Word,
                Some(name) => {
                    Encoding::parse(name).ok_or_else(|| format!("`{name}` is not an encoding"))?
                }
            };
            for _ in 0..scalar.words() {
                scalars.push(scalar);
                encodings.push(encoding);
            }
        }
        Self::encoded(scalars, encodings)
    }
}

impl fmt::Display for Schema {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut k = 0;
        while k < self.0.scalars.len() {
            let (scalar, encoding) = (self.0.scalars[k], self.0.encodings[k]);
            if k > 0 {
                f.write_str(",")?;
            }
            f.write_str(scalar.letter())?;
            if encoding != Encoding::Word {
                write!(f, ":{encoding}")?;
            }
            k += scalar.words();
        }
        Ok(())
    }
}

/// How a Field's elements are addressed: a dense lattice a Kernel maps
/// over. Irregular data is rows plus indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Shape {
    /// One dimension, addressed by an index.
    Rows,
    /// Two dimensions, addressed by a coordinate pair.
    Grid,
    /// Three dimensions, addressed by a coordinate triple.
    Volume,
}

impl Shape {
    /// Stable spelling used in `.ent` sources.
    pub fn name(self) -> &'static str {
        match self {
            Self::Rows => "Rows",
            Self::Grid => "Grid",
            Self::Volume => "Volume",
        }
    }

    /// Number of dimensions.
    pub fn dims(self) -> u8 {
        match self {
            Self::Rows => 1,
            Self::Grid => 2,
            Self::Volume => 3,
        }
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// The extent of a Field. Every side is at least one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Domain {
    /// `count` elements in a row.
    Rows(u32),
    /// `width` by `height` elements.
    Grid(u32, u32),
    /// `width` by `height` by `depth` elements.
    Volume(u32, u32, u32),
}

impl Domain {
    /// The shape.
    pub fn shape(self) -> Shape {
        match self {
            Self::Rows(_) => Shape::Rows,
            Self::Grid(..) => Shape::Grid,
            Self::Volume(..) => Shape::Volume,
        }
    }

    /// Elements along the first axis.
    pub fn width(self) -> u32 {
        match self {
            Self::Rows(n) => n,
            Self::Grid(w, _) | Self::Volume(w, _, _) => w,
        }
    }

    /// Elements along the second axis; one for rows.
    pub fn height(self) -> u32 {
        match self {
            Self::Rows(_) => 1,
            Self::Grid(_, h) | Self::Volume(_, h, _) => h,
        }
    }

    /// Elements along the third axis; one below a volume.
    pub fn depth(self) -> u32 {
        match self {
            Self::Volume(_, _, d) => d,
            _ => 1,
        }
    }

    /// Total number of elements, saturating at `usize::MAX` (past
    /// [`MAX_ELEMENTS`]).
    pub fn count(self) -> usize {
        (self.width() as usize)
            .saturating_mul(self.height() as usize)
            .saturating_mul(self.depth() as usize)
    }

    /// Whether any side is zero.
    pub fn is_empty(self) -> bool {
        self.width() == 0 || self.height() == 0 || self.depth() == 0
    }
}

impl fmt::Display for Domain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Rows(n) => write!(f, "{n}"),
            Self::Grid(w, h) => write!(f, "vec2({w}, {h})"),
            Self::Volume(w, h, d) => write!(f, "vec3({w}, {h}, {d})"),
        }
    }
}

/// The most elements one Field holds: every element's index is an `Int`,
/// as `element()` gives it, on every backend.
pub const MAX_ELEMENTS: usize = i32::MAX as usize;

/// The words of memory `schema` over `domain` takes, when the domain is
/// allowed: not empty, at most [`MAX_ELEMENTS`]. Allocates nothing.
fn words_for(schema: &Schema, domain: Domain) -> Result<usize, HostError> {
    if domain.is_empty() || schema.value_words() == 0 {
        return Err(HostError::ZeroSize);
    }
    // Counted in 64 bits, so a saturated 32-bit count is refused.
    let exact = u64::from(domain.width())
        .saturating_mul(u64::from(domain.height()))
        .saturating_mul(u64::from(domain.depth()));
    if exact > MAX_ELEMENTS as u64 {
        return Err(HostError::TooManyElements(domain));
    }
    Ok(schema.storage_words(domain.count()))
}

/// Heap-allocated block-compressed payload so uncompressed [`FieldData`] pays
/// only a single pointer of overhead.
struct CompressedPayload {
    blocks: CompressedBlocks,
    decoded: std::sync::OnceLock<Vec<u32>>,
}

/// Elements laid out by a [`Schema`] over a [`Domain`], first axis
/// fastest. Storage holds Kernel words for a wide schema, packed scalars
/// for a narrow one, or hardware-native compressed blocks ([`CompressedBlocks`])
/// decoded lazily on CPU/JIT access while uploaded directly to GPU hardware
/// compressed textures without decompression.
pub struct FieldData {
    schema: Schema,
    domain: Domain,
    storage: Vec<u32>,
    compressed: Option<Box<CompressedPayload>>,
    block_hint: Option<BlockHint>,
    mips: std::sync::OnceLock<Option<Box<mip::MipPyramid>>>,
}

impl Clone for FieldData {
    fn clone(&self) -> Self {
        Self {
            schema: self.schema.clone(),
            domain: self.domain,
            storage: self.storage.clone(),
            compressed: self.compressed.as_ref().map(|c| {
                Box::new(CompressedPayload {
                    blocks: c.blocks.clone(),
                    decoded: std::sync::OnceLock::new(),
                })
            }),
            block_hint: self.block_hint,
            mips: std::sync::OnceLock::new(),
        }
    }
}

impl fmt::Debug for FieldData {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FieldData")
            .field("schema", &self.schema)
            .field("domain", &self.domain)
            .field("storage_words", &self.storage.len())
            .field(
                "blocks",
                &self.compressed.as_ref().map(|c| c.blocks.format()),
            )
            .field("block_hint", &self.block_hint)
            .finish()
    }
}

impl PartialEq for FieldData {
    fn eq(&self, other: &Self) -> bool {
        if self.schema != other.schema || self.domain != other.domain {
            return false;
        }
        match (&self.compressed, &other.compressed) {
            (Some(a), Some(b)) => a.blocks == b.blocks,
            _ => self.storage() == other.storage(),
        }
    }
}

impl FieldData {
    /// A zeroed Field.
    pub fn new(schema: Schema, domain: Domain) -> Result<Self, HostError> {
        let storage = vec![0; words_for(&schema, domain)?];
        Ok(Self {
            schema,
            domain,
            storage,
            compressed: None,
            block_hint: None,
            mips: std::sync::OnceLock::new(),
        })
    }

    /// Wraps existing storage of [`Schema::storage_words`] length.
    pub fn from_storage(
        schema: Schema,
        domain: Domain,
        storage: Vec<u32>,
    ) -> Result<Self, HostError> {
        let expected = words_for(&schema, domain)?;
        if storage.len() != expected {
            return Err(HostError::WordCount {
                expected,
                actual: storage.len(),
            });
        }
        Ok(Self {
            schema,
            domain,
            storage,
            compressed: None,
            block_hint: None,
            mips: std::sync::OnceLock::new(),
        })
    }

    /// Wraps hardware block-compressed texture data (BC1, BC4, BC5, BC7, with
    /// 1 or more mip levels) as a typed Field whose logical schema is `unorm8`
    /// over `domain`.
    pub fn from_blocks(domain: Domain, blocks: CompressedBlocks) -> Result<Self, HostError> {
        let Some(expected) = blocks
            .format()
            .mip_chain_byte_len(domain, blocks.mip_count())
        else {
            return Err(HostError::ZeroSize);
        };
        if blocks.bytes().len() != expected {
            return Err(HostError::WordCount {
                expected: expected.div_ceil(4),
                actual: blocks.bytes().len().div_ceil(4),
            });
        }
        Ok(Self {
            schema: blocks.format().schema(),
            domain,
            storage: Vec::new(),
            compressed: Some(Box::new(CompressedPayload {
                blocks,
                decoded: std::sync::OnceLock::new(),
            })),
            block_hint: None,
            mips: std::sync::OnceLock::new(),
        })
    }

    /// A Field from the Kernel's words, one per scalar per element, narrowed
    /// as the schema says.
    pub fn from_values(schema: Schema, domain: Domain, values: &[u32]) -> Result<Self, HostError> {
        words_for(&schema, domain)?;
        let expected = domain.count() * schema.value_words();
        if values.len() != expected {
            return Err(HostError::WordCount {
                expected,
                actual: values.len(),
            });
        }
        let storage = schema.pack(values);
        Ok(Self {
            schema,
            domain,
            storage,
            compressed: None,
            block_hint: None,
            mips: std::sync::OnceLock::new(),
        })
    }

    /// A grid of pixels from an image.
    pub fn from_image(image: Image) -> Self {
        let storage = image
            .pixels
            .iter()
            .flat_map(|pixel| pixel.iter().map(|v| v.to_bits()))
            .collect();
        Self {
            schema: Schema::pixel(),
            domain: Domain::Grid(image.width, image.height),
            storage,
            compressed: None,
            block_hint: None,
            mips: std::sync::OnceLock::new(),
        }
    }

    /// Marks an uncompressed `unorm8` Grid/Volume Field for on-device hardware
    /// block-compression (`BC4`/`BC5`/`BC7` with full mipmaps) when uploaded to
    /// a BC-capable GPU backend; ignored if the schema or shape does not fit.
    pub fn with_block_hint(mut self, hint: BlockHint) -> Self {
        if self.compressed.is_none()
            && self.domain.shape() != Shape::Rows
            && self.schema == hint.format.schema()
        {
            self.block_hint = Some(hint);
        }
        self
    }

    /// On-device hardware block-compression hint, when set on an uncompressed
    /// `unorm8` Grid/Volume Field.
    pub fn block_hint(&self) -> Option<BlockHint> {
        self.block_hint
    }

    /// Lazily-built deterministic mipmap pyramid for CPU/JIT filtered sampling.
    pub fn mip_pyramid(&self) -> Option<&mip::MipPyramid> {
        self.mips
            .get_or_init(|| mip::MipPyramid::from_field(self).map(Box::new))
            .as_deref()
    }

    /// The element layout.
    pub fn schema(&self) -> &Schema {
        &self.schema
    }

    /// The extent.
    pub fn domain(&self) -> Domain {
        self.domain
    }

    /// Number of elements.
    pub fn count(&self) -> u32 {
        self.domain.count() as u32
    }

    /// Compressed block payload, when this Field holds hardware block-compressed
    /// texels instead of uncompressed storage words.
    pub fn blocks(&self) -> Option<&CompressedBlocks> {
        self.compressed.as_deref().map(|c| &c.blocks)
    }

    /// Actual Host RAM bytes occupied by this Field's authoritative payload.
    pub fn host_bytes(&self) -> u64 {
        match &self.compressed {
            Some(c) => c.blocks.bytes().len() as u64,
            None => self.storage.len() as u64 * 4,
        }
    }

    /// Host budget words charged for this Field.
    pub(crate) fn charge_words(&self) -> usize {
        match &self.compressed {
            Some(c) => c.blocks.bytes().len().div_ceil(4),
            None => self.storage.len(),
        }
    }

    /// The memory as kept, as a file or a device holds it; block-compressed
    /// Fields decode lazily on demand into packed `unorm8` words.
    pub fn storage(&self) -> &[u32] {
        match &self.compressed {
            Some(c) => c
                .decoded
                .get_or_init(|| c.blocks.decode_storage(self.domain)),
            None => &self.storage,
        }
    }

    /// Ensures mutable uncompressed word storage, decoding compressed blocks
    /// once if needed and invalidating any cached mipmap pyramid.
    fn storage_mut_uncompressed(&mut self) -> &mut Vec<u32> {
        self.mips = std::sync::OnceLock::new();
        self.block_hint = None;
        if let Some(mut c) = self.compressed.take() {
            self.storage = c
                .decoded
                .take()
                .unwrap_or_else(|| c.blocks.decode_storage(self.domain));
        }
        &mut self.storage
    }

    /// The Kernel's words, element after element, widened when narrow.
    pub fn values(&self) -> std::borrow::Cow<'_, [u32]> {
        let storage = self.storage();
        if self.schema.is_wide() {
            std::borrow::Cow::Borrowed(storage)
        } else {
            std::borrow::Cow::Owned(self.schema.unpack(storage, self.domain.count()))
        }
    }

    /// The Kernel's words of one element by linear index.
    pub fn element(&self, index: u32) -> Result<std::borrow::Cow<'_, [u32]>, HostError> {
        let count = self.domain.count();
        if index as usize >= count {
            return Err(HostError::ElementOutOfBounds {
                index,
                count: count as u32,
            });
        }
        let stride = self.schema.value_words();
        let index = index as usize;
        let storage = self.storage();
        if self.schema.is_wide() {
            return Ok(std::borrow::Cow::Borrowed(
                &storage[index * stride..(index + 1) * stride],
            ));
        }
        Ok(std::borrow::Cow::Owned(
            (0..stride)
                .map(|scalar| self.schema.load(storage, index, scalar))
                .collect(),
        ))
    }

    /// The pixels of a Field of pixels, as an image of `width` by
    /// `height * depth` rows, widened.
    pub fn to_image(&self) -> Result<Image, HostError> {
        if !self.schema.is_pixel() {
            return Err(HostError::NotPixels);
        }
        let pixels = self
            .values()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| {
                [
                    f32::from_bits(c[0]),
                    f32::from_bits(c[1]),
                    f32::from_bits(c[2]),
                    f32::from_bits(c[3]),
                ]
            })
            .collect();
        Image::from_pixels(
            self.domain.width(),
            self.domain.height() * self.domain.depth(),
            pixels,
        )
    }
}

/// A dense row-major RGBA float grid: the pixel view of a Field at
/// observation boundaries (files, windows, tests).
#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    width: u32,
    height: u32,
    pixels: Vec<Pixel>,
}

impl Image {
    /// Creates a black, fully transparent image.
    pub fn new(width: u32, height: u32) -> Result<Self, HostError> {
        if width == 0 || height == 0 {
            return Err(HostError::ZeroSize);
        }
        let count = width as usize * height as usize;
        Ok(Self {
            width,
            height,
            pixels: vec![[0.0; 4]; count],
        })
    }

    /// Wraps existing pixel data of the image's length.
    pub fn from_pixels(width: u32, height: u32, pixels: Vec<Pixel>) -> Result<Self, HostError> {
        if width == 0 || height == 0 {
            return Err(HostError::ZeroSize);
        }
        let expected = width as usize * height as usize;
        if pixels.len() != expected {
            return Err(HostError::PixelCount {
                expected,
                actual: pixels.len(),
            });
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    /// Image width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Image height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Row-major pixel data.
    pub fn pixels(&self) -> &[Pixel] {
        &self.pixels
    }
}

/// Errors reported by the Host. The Host never silently clamps, recovers,
/// or reallocates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostError {
    /// The handle does not refer to a live resource.
    InvalidHandle(Handle),
    /// Allocating the resource would exceed the Host budget.
    BudgetExceeded {
        /// Words requested by the allocation.
        requested: usize,
        /// Words still available under the budget.
        available: usize,
    },
    /// A pixel coordinate lies outside the image.
    OutOfBounds {
        /// Requested column.
        x: u32,
        /// Requested row.
        y: u32,
        /// Image width.
        width: u32,
        /// Image height.
        height: u32,
    },
    /// An element index lies outside the Field.
    ElementOutOfBounds {
        /// Requested element.
        index: u32,
        /// Elements in the Field.
        count: u32,
    },
    /// Fields must have at least one element and one word per element.
    ZeroSize,
    /// The domain holds more than [`MAX_ELEMENTS`].
    TooManyElements(Domain),
    /// Pixel data length does not match the dimensions.
    PixelCount {
        /// Pixels implied by the dimensions.
        expected: usize,
        /// Pixels supplied.
        actual: usize,
    },
    /// Word data length does not match the domain and schema.
    WordCount {
        /// Words implied by the domain and schema.
        expected: usize,
        /// Words supplied.
        actual: usize,
    },
    /// The Field's words are on a device; materialize it first.
    Resident(Handle),
    /// The Field is shared by multiple owners and cannot be mutated in place.
    Shared(Handle),
    /// The Field's elements are not pixels, so it has no image view.
    NotPixels,
}

impl fmt::Display for HostError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHandle(handle) => write!(f, "{handle} is not a live resource"),
            Self::BudgetExceeded {
                requested,
                available,
            } => write!(
                f,
                "resource budget exceeded: requested {requested} words, {available} available"
            ),
            Self::OutOfBounds {
                x,
                y,
                width,
                height,
            } => write!(f, "pixel ({x}, {y}) is outside a {width}x{height} image"),
            Self::ElementOutOfBounds { index, count } => {
                write!(f, "element {index} is outside a Field of {count}")
            }
            Self::ZeroSize => write!(f, "fields must have at least one element"),
            Self::TooManyElements(domain) => write!(
                f,
                "a Field over {domain} holds more than {MAX_ELEMENTS} elements"
            ),
            Self::PixelCount { expected, actual } => {
                write!(f, "expected {expected} pixels, received {actual}")
            }
            Self::WordCount { expected, actual } => {
                write!(f, "expected {expected} words, received {actual}")
            }
            Self::Resident(handle) => write!(
                f,
                "{handle} is resident on a device; materialize it before touching its elements"
            ),
            Self::Shared(handle) => write!(
                f,
                "{handle} is shared by multiple owners and cannot be mutated in place"
            ),
            Self::NotPixels => write!(f, "the elements are not pixels, so there is no image view"),
        }
    }
}

impl std::error::Error for HostError {}

/// Words a page of a Field's storage holds: the unit in which a Field
/// made from another says what changed ([`Host::adopt_derived`]).
pub const PAGE_WORDS: usize = 4096;

/// Pages of a Field's storage, a bit each: those a Field made from
/// another holds different words in.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Pages {
    bits: Vec<u64>,
}

impl Pages {
    /// No page.
    pub fn new() -> Self {
        Self::default()
    }

    /// The page of storage word `word` marked.
    pub fn mark(&mut self, word: usize) {
        let page = word / PAGE_WORDS;
        let at = page / 64;
        if self.bits.len() <= at {
            self.bits.resize(at + 1, 0);
        }
        self.bits[at] |= 1 << (page % 64);
    }

    /// The pages of `count` storage words from `first` marked.
    pub fn mark_words(&mut self, first: usize, count: usize) {
        if count == 0 {
            return;
        }
        let last = (first + count - 1) / PAGE_WORDS;
        for page in first / PAGE_WORDS..=last {
            self.mark(page * PAGE_WORDS);
        }
    }

    /// Whether no page is marked.
    pub fn is_empty(&self) -> bool {
        self.bits.iter().all(|word| *word == 0)
    }

    /// Every page `other` marks marked here too.
    pub fn add(&mut self, other: &Pages) {
        if self.bits.len() < other.bits.len() {
            self.bits.resize(other.bits.len(), 0);
        }
        for (mine, theirs) in self.bits.iter_mut().zip(&other.bits) {
            *mine |= theirs;
        }
    }

    /// How many pages are marked.
    pub fn count(&self) -> usize {
        self.bits
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum()
    }

    /// The marked pages, in order.
    pub fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.bits.iter().enumerate().flat_map(|(at, word)| {
            (0..64)
                .filter(move |bit| word & (1 << bit) != 0)
                .map(move |bit| at * 64 + bit)
        })
    }

    /// The storage words page `page` covers in a storage of `len` words.
    fn span(page: usize, len: usize) -> std::ops::Range<usize> {
        let first = (page * PAGE_WORDS).min(len);
        first..(first + PAGE_WORDS).min(len)
    }
}

/// What a Field is known to be made from: other Fields' words, nearest
/// first (the words it was made from, those they were made from, and so
/// on, [`ANCESTRY`] at most), each with the pages it differs from them
/// on. A record the Host keeps to copy and compare a page at a time; the
/// Field is a value as any other.
#[derive(Clone, Debug)]
struct Lineage {
    from: Vec<(Version, Pages)>,
}

/// How far back a Field's lineage goes: a frame's chain of scans, each
/// made from the last, reaches the frame before.
const ANCESTRY: usize = 32;

impl Lineage {
    /// The pages the Field differs from `words` on, where it was made
    /// from them.
    fn pages_from(&self, words: Version) -> Option<&Pages> {
        self.from
            .iter()
            .find(|(from, _)| *from == words)
            .map(|(_, pages)| pages)
    }

    /// The pages two Fields made from the same words differ on: the pages
    /// either differs from the nearest words both were made from on.
    fn shared(&self, other: &Lineage) -> Option<Pages> {
        self.from.iter().find_map(|(from, pages)| {
            let theirs = other.pages_from(*from)?;
            let mut both = pages.clone();
            both.add(theirs);
            Some(both)
        })
    }
}

/// A Field's words as they were between two writes in place: what a
/// Field made from another, or a buffer kept after a release, names as
/// what it holds. A Field written in place has a new version, so nothing
/// takes the words it held before for the words it holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Version {
    field: Handle,
    writes: u32,
}

/// What a Field was made from: other words, and the storage words, page
/// by page, it may differ from them on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MadeFrom {
    /// The words it was made from.
    pub words: Version,
    /// The storage words it may differ from them on, a page at a time.
    pub changed: Vec<std::ops::Range<usize>>,
}

impl Version {
    /// The Field whose words these are.
    pub fn field(self) -> Handle {
        self.field
    }
}

/// A released buffer kept for reuse, and the words it still holds,
/// while it holds them.
struct Spare {
    words: Vec<u32>,
    holds: Option<Version>,
    /// What the released Field was made from, so the buffer stands for
    /// those words too but on its changed pages.
    made: Option<Lineage>,
}

/// Where a Field's words are.
enum Storage {
    /// Nothing; the slot is free.
    Free,
    /// Words in Host memory.
    Data(FieldData),
    /// Words on a device, held by an object its backend understands, and
    /// in Host memory too when they were uploaded from it: a Field is a
    /// value, so the two never differ. Held behind an [`Arc`] so two
    /// sessions on the same backend device can share a resident picture
    /// zero-copy without aliasing or premature buffer recycling.
    Resident {
        schema: Schema,
        domain: Domain,
        device: Arc<dyn Any + Send + Sync>,
        kept: Option<FieldData>,
        device_bytes: Option<u64>,
    },
}

/// A device-resident Field's layout and shared handle, returned by
/// [`Host::resident_shared`] for zero-copy cross-Host adoption via
/// [`Host::adopt_resident_shared`].
pub struct SharedResident {
    /// Element layout.
    pub schema: Schema,
    /// Lattice extent.
    pub domain: Domain,
    /// Explicit compressed device byte footprint, when set.
    pub device_bytes: Option<u64>,
    /// Shared backend device object.
    pub device: Arc<dyn Any + Send + Sync>,
}

/// Where one Field's bytes are ([`Host::field_bytes`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FieldBytes {
    /// Its words in Host memory: all of them, or a resident one's kept copy.
    pub host: u64,
    /// Its words on a device.
    pub device: u64,
}

/// Where the memory the Host holds is ([`Host::census`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Census {
    /// Live Fields.
    pub fields: u64,
    /// Bytes of Fields in Host memory only.
    pub host: u64,
    /// Bytes of resident Fields on their devices.
    pub device: u64,
    /// Bytes resident Fields also keep in Host memory, the words they were
    /// uploaded from.
    pub kept: u64,
    /// Bytes of word buffers released Fields left for reuse.
    pub spare: u64,
}

impl Storage {
    fn bytes(&self) -> FieldBytes {
        match self {
            Storage::Free => FieldBytes::default(),
            Storage::Data(data) => FieldBytes {
                host: data.host_bytes(),
                device: 0,
            },
            Storage::Resident {
                schema,
                domain,
                kept,
                device_bytes,
                ..
            } => FieldBytes {
                host: kept.as_ref().map_or(0, FieldData::host_bytes),
                device: device_bytes
                    .unwrap_or_else(|| schema.storage_words(domain.count()) as u64 * 4),
            },
        }
    }
}

struct Slot {
    generation: u32,
    storage: Storage,
    /// Number of active owners retaining this live Field (`0` when free).
    refs: u32,
    /// Budget charged on adoption, returned on final release.
    charge: usize,
    /// What the Field was made from, where that is known.
    lineage: Option<Lineage>,
    /// How many times its words were written in place.
    writes: u32,
}

impl Slot {
    fn live(&self) -> bool {
        !matches!(self.storage, Storage::Free)
    }

    fn describe(&self) -> Option<(&Schema, Domain)> {
        match &self.storage {
            Storage::Free => None,
            Storage::Data(data) => Some((&data.schema, data.domain)),
            Storage::Resident { schema, domain, .. } => Some((schema, *domain)),
        }
    }
}

/// What a buffer holds when handed to a caller that writes every word,
/// so a word left unwritten shows.
const POISON: u32 = 0xDEAD_BEEF;

/// The default loop iterations of one Kernel run, all elements together.
pub const DEFAULT_WORK: u64 = 4_000_000_000;

/// The most loop iterations a Host may let one run take.
pub const MAX_WORK: u64 = 1 << 40;

/// The Host: a bounded store of primitive resources, and a bound on the
/// compute one run may spend.
pub struct Host {
    slots: Vec<Slot>,
    free: Vec<u32>,
    budget_words: usize,
    used_words: usize,
    /// Budget words set aside for another Host ([`Host::reserve`]).
    reserved_words: usize,
    /// The loop iterations one run of a Kernel may take.
    work: u64,
    /// Word buffers released Fields gave back, reused by `create`, and by
    /// [`Host::working`] where one still holds a Field's words.
    spare: Vec<Spare>,
}

impl Host {
    /// Creates a Host holding at most `budget_words` live words; a pixel is
    /// four words.
    pub fn new(budget_words: usize) -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
            spare: Vec::new(),
            budget_words,
            used_words: 0,
            reserved_words: 0,
            work: DEFAULT_WORK,
        }
    }

    /// The loop iterations one Kernel run may take, all elements together;
    /// it keeps a run from holding a device until a driver resets it.
    pub fn work(&self) -> u64 {
        self.work
    }

    /// Sets [`Host::work`], clamped to `1..=MAX_WORK`.
    pub fn set_work(&mut self, iterations: u64) {
        self.work = iterations.clamp(1, MAX_WORK);
    }

    /// Number of live resources, resident ones included.
    pub fn live(&self) -> usize {
        self.slots.iter().filter(|slot| slot.live()).count()
    }

    /// Number of live resources whose words are on a device.
    pub fn resident_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|slot| matches!(slot.storage, Storage::Resident { .. }))
            .count()
    }

    /// Words currently allocated.
    pub fn used_words(&self) -> usize {
        self.used_words
    }

    /// Where a live Field's bytes are: in Host memory, on a device, or both
    /// (a resident Field keeps the words it was uploaded from).
    pub fn field_bytes(&self, handle: Handle) -> Result<FieldBytes, HostError> {
        Ok(self.slot(handle)?.storage.bytes())
    }

    /// Every live Field's bytes, and the Host's spare buffers': where the
    /// memory the Host holds is.
    pub fn census(&self) -> Census {
        let mut census = Census::default();
        for slot in &self.slots {
            let bytes = slot.storage.bytes();
            match &slot.storage {
                Storage::Free => continue,
                Storage::Data(_) => census.host += bytes.host,
                Storage::Resident { .. } => {
                    census.device += bytes.device;
                    census.kept += bytes.host;
                }
            }
            census.fields += 1;
        }
        census.spare = self
            .spare
            .iter()
            .map(|spare| spare.words.len() as u64 * 4)
            .sum();
        census
    }

    /// Total word budget.
    pub fn budget_words(&self) -> usize {
        self.budget_words
    }

    /// Allocates a zeroed Field.
    pub fn create(&mut self, schema: Schema, domain: Domain) -> Result<Handle, HostError> {
        let data = match self.take_spare(&schema, domain)? {
            Some(mut words) => {
                words.fill(0);
                FieldData::from_storage(schema, domain, words)?
            }
            None => FieldData::new(schema, domain)?,
        };
        self.adopt(data)
    }

    /// A Field whose words are whatever its buffer holds, for a backend that
    /// writes every word before any is read, as a map over a domain does.
    pub fn create_for_fill(&mut self, schema: Schema, domain: Domain) -> Result<Handle, HostError> {
        let data = match self.take_spare(&schema, domain)? {
            Some(mut words) => {
                // Poisoned where checked, so a word left unwritten fails
                // a test.
                if cfg!(debug_assertions) {
                    words.fill(POISON);
                }
                FieldData::from_storage(schema, domain, words)?
            }
            None => FieldData::new(schema, domain)?,
        };
        self.adopt(data)
    }

    /// A buffer of exactly this Field's words, reused when one is spare.
    fn take_spare(
        &mut self,
        schema: &Schema,
        domain: Domain,
    ) -> Result<Option<Vec<u32>>, HostError> {
        let wanted = words_for(schema, domain)?;
        // Charged before anything is allocated.
        self.within_budget(wanted)?;
        // One holding no Field's words first: another may still be wanted
        // for what it holds.
        let at = self
            .spare
            .iter()
            .position(|buffer| buffer.words.len() == wanted && buffer.holds.is_none())
            .or_else(|| {
                self.spare
                    .iter()
                    .position(|buffer| buffer.words.len() == wanted)
            });
        Ok(at.map(|at| self.spare.swap_remove(at).words))
    }

    /// Takes ownership of existing data.
    pub fn adopt(&mut self, data: FieldData) -> Result<Handle, HostError> {
        let requested = data.charge_words();
        self.place(requested, Storage::Data(data))
    }

    /// Takes ownership of a Field whose words are on a device; `device` is
    /// what the owning backend needs to find them.
    pub fn adopt_resident(
        &mut self,
        schema: Schema,
        domain: Domain,
        device: Box<dyn Any + Send + Sync>,
    ) -> Result<Handle, HostError> {
        self.adopt_resident_shared(schema, domain, None, Arc::from(device))
    }

    /// Takes ownership of a device-resident Field whose actual device footprint
    /// is `device_bytes` (for hardware block-compressed textures).
    pub fn adopt_resident_bytes(
        &mut self,
        schema: Schema,
        domain: Domain,
        device_bytes: u64,
        device: Box<dyn Any + Send + Sync>,
    ) -> Result<Handle, HostError> {
        self.adopt_resident_shared(schema, domain, Some(device_bytes), Arc::from(device))
    }

    /// Adopts a shared device-resident handle originating from another Host on
    /// the same backend device with zero device copy or Host readback.
    pub fn adopt_resident_shared(
        &mut self,
        schema: Schema,
        domain: Domain,
        device_bytes: Option<u64>,
        device: Arc<dyn Any + Send + Sync>,
    ) -> Result<Handle, HostError> {
        let words = words_for(&schema, domain)?;
        let requested = match device_bytes {
            Some(bytes) => usize::try_from(bytes.div_ceil(4)).unwrap_or(usize::MAX),
            None => words,
        };
        self.place(
            requested,
            Storage::Resident {
                schema,
                domain,
                device,
                kept: None,
                device_bytes,
            },
        )
    }

    /// Allocates a black image: a grid of pixels.
    pub fn create_image(&mut self, width: u32, height: u32) -> Result<Handle, HostError> {
        self.create(Schema::pixel(), Domain::Grid(width, height))
    }

    /// Takes ownership of an image as a grid of pixels.
    pub fn adopt_image(&mut self, image: Image) -> Result<Handle, HostError> {
        self.adopt(FieldData::from_image(image))
    }

    /// Whether Fields of these schemas over these domains fit the budget now;
    /// a backend allocating elsewhere asks this first.
    pub fn can_hold(&self, fields: &[(&Schema, Domain)]) -> Result<(), HostError> {
        let mut requested = 0usize;
        for (schema, domain) in fields {
            requested = requested.saturating_add(words_for(schema, *domain)?);
        }
        self.within_budget(requested)
    }

    /// Sets aside room for Fields of these schemas over these domains held
    /// elsewhere (another Host, on another thread) and answers the words set
    /// aside. The budget counts them with this Host's Fields until
    /// [`Host::unreserve`].
    pub fn reserve(&mut self, fields: &[(&Schema, Domain)]) -> Result<usize, HostError> {
        let mut requested = 0usize;
        for (schema, domain) in fields {
            requested = requested.saturating_add(words_for(schema, *domain)?);
        }
        self.within_budget(requested)?;
        self.reserved_words += requested;
        Ok(requested)
    }

    /// Gives back words [`Host::reserve`] set aside.
    pub fn unreserve(&mut self, words: usize) {
        self.reserved_words = self.reserved_words.saturating_sub(words);
    }

    /// Whether `requested` more words fit under the budget.
    fn within_budget(&self, requested: usize) -> Result<(), HostError> {
        let available = self
            .budget_words
            .saturating_sub(self.used_words)
            .saturating_sub(self.reserved_words);
        if requested > available {
            return Err(HostError::BudgetExceeded {
                requested,
                available,
            });
        }
        Ok(())
    }

    fn place(&mut self, requested: usize, storage: Storage) -> Result<Handle, HostError> {
        self.within_budget(requested)?;
        self.used_words += requested;
        let index = match self.free.pop() {
            Some(index) => {
                let slot = &mut self.slots[index as usize];
                slot.generation = slot.generation.wrapping_add(1);
                slot.storage = storage;
                slot.refs = 1;
                slot.charge = requested;
                slot.lineage = None;
                slot.writes = 0;
                index
            }
            None => {
                self.slots.push(Slot {
                    generation: 0,
                    storage,
                    refs: 1,
                    charge: requested,
                    lineage: None,
                    writes: 0,
                });
                (self.slots.len() - 1) as u32
            }
        };
        Ok(Handle {
            index,
            generation: self.slots[index as usize].generation,
        })
    }

    /// The element layout, resident or not.
    pub fn schema(&self, handle: Handle) -> Result<&Schema, HostError> {
        Ok(self.slot(handle)?.describe().expect("live slot").0)
    }

    /// The extent, resident or not.
    pub fn domain(&self, handle: Handle) -> Result<Domain, HostError> {
        Ok(self.slot(handle)?.describe().expect("live slot").1)
    }

    /// Width and height, resident or not; a volume reports its first two.
    pub fn image_size(&self, handle: Handle) -> Result<(u32, u32), HostError> {
        let domain = self.domain(handle)?;
        Ok((domain.width(), domain.height()))
    }

    /// Borrows the data behind a handle; fails with [`HostError::Resident`]
    /// when its words are on a device only.
    pub fn data(&self, handle: Handle) -> Result<&FieldData, HostError> {
        match &self.slot(handle)?.storage {
            Storage::Data(data)
            | Storage::Resident {
                kept: Some(data), ..
            } => Ok(data),
            Storage::Resident { .. } => Err(HostError::Resident(handle)),
            Storage::Free => Err(HostError::InvalidHandle(handle)),
        }
    }

    fn data_mut(&mut self, handle: Handle) -> Result<&mut FieldData, HostError> {
        let slot = self.slot_mut(handle)?;
        if slot.refs > 1 {
            return Err(HostError::Shared(handle));
        }
        // Words written in place are no longer known to be another's, nor
        // the ones a Field made from them was made from.
        slot.lineage = None;
        slot.writes = slot.writes.wrapping_add(1);
        // Words changed in memory are no longer the device's: the device
        // copy goes.
        if let Storage::Resident { kept, .. } = &mut slot.storage
            && let Some(data) = kept.take()
        {
            slot.storage = Storage::Data(data);
        }
        match &mut slot.storage {
            Storage::Data(data) => Ok(data),
            Storage::Resident { .. } => Err(HostError::Resident(handle)),
            Storage::Free => Err(HostError::InvalidHandle(handle)),
        }
    }

    /// The Kernel's words of one element by linear index, widened.
    pub fn element(
        &self,
        handle: Handle,
        index: u32,
    ) -> Result<std::borrow::Cow<'_, [u32]>, HostError> {
        self.data(handle)?.element(index)
    }

    /// A Field's storage as kept, to write in place: a backend fills a new
    /// Field here.
    pub fn storage_mut(&mut self, handle: Handle) -> Result<&mut [u32], HostError> {
        Ok(self.data_mut(handle)?.storage_mut_uncompressed())
    }

    /// Replaces the whole storage, as kept; the length must match.
    pub fn write_storage(&mut self, handle: Handle, storage: &[u32]) -> Result<(), HostError> {
        let data = self.data_mut(handle)?;
        let dst = data.storage_mut_uncompressed();
        if storage.len() != dst.len() {
            return Err(HostError::WordCount {
                expected: dst.len(),
                actual: storage.len(),
            });
        }
        dst.copy_from_slice(storage);
        Ok(())
    }

    /// Replaces every element with the Kernel's words, one per scalar per
    /// element, narrowed as kept.
    pub fn write_values(&mut self, handle: Handle, values: &[u32]) -> Result<(), HostError> {
        let data = self.data_mut(handle)?;
        let expected = data.domain.count() * data.schema.value_words();
        if values.len() != expected {
            return Err(HostError::WordCount {
                expected,
                actual: values.len(),
            });
        }
        let schema = data.schema.clone();
        let dst = data.storage_mut_uncompressed();
        if schema.is_wide() {
            dst.copy_from_slice(values);
        } else {
            *dst = schema.pack(values);
        }
        Ok(())
    }

    /// Replaces one element with the Kernel's words, narrowed as kept.
    pub fn write_element(
        &mut self,
        handle: Handle,
        index: u32,
        words: &[u32],
    ) -> Result<(), HostError> {
        let data = self.data_mut(handle)?;
        let stride = data.schema.value_words();
        let count = data.domain.count();
        if index as usize >= count {
            return Err(HostError::ElementOutOfBounds {
                index,
                count: count as u32,
            });
        }
        if words.len() != stride {
            return Err(HostError::WordCount {
                expected: stride,
                actual: words.len(),
            });
        }
        let schema = data.schema.clone();
        let dst = data.storage_mut_uncompressed();
        for (scalar, word) in words.iter().enumerate() {
            schema.store(dst, index as usize, scalar, *word);
        }
        Ok(())
    }

    /// The device object of a resident Field; `None` in Host memory.
    pub fn resident(&self, handle: Handle) -> Result<Option<&(dyn Any + Send + Sync)>, HostError> {
        Ok(match &self.slot(handle)?.storage {
            Storage::Resident { device, .. } => Some(device.as_ref()),
            _ => None,
        })
    }

    /// Clones a shared handle to a resident Field's device object and layout
    /// so another Host on the same backend device can bind it zero-copy via
    /// [`Host::adopt_resident_shared`]. Returns `Ok(None)` when `handle` is
    /// in Host memory only.
    pub fn resident_shared(&self, handle: Handle) -> Result<Option<SharedResident>, HostError> {
        Ok(match &self.slot(handle)?.storage {
            Storage::Resident {
                schema,
                domain,
                device,
                device_bytes,
                ..
            } => Some(SharedResident {
                schema: schema.clone(),
                domain: *domain,
                device_bytes: *device_bytes,
                device: Arc::clone(device),
            }),
            _ => None,
        })
    }

    /// Whether `handle` holds hardware block-compressed texels (in Host memory
    /// or resident on a device with an explicit compressed byte footprint).
    pub fn is_block_compressed(&self, handle: Handle) -> bool {
        let Ok(slot) = self.slot(handle) else {
            return false;
        };
        match &slot.storage {
            Storage::Data(data) => data.blocks().is_some(),
            Storage::Resident {
                kept, device_bytes, ..
            } => device_bytes.is_some() || kept.as_ref().is_some_and(|d| d.blocks().is_some()),
            Storage::Free => false,
        }
    }

    /// Gives a Field's words a copy on a device, `device`, which the Host
    /// keeps beside its own. Layout, extent and identity stay.
    pub fn make_resident(
        &mut self,
        handle: Handle,
        device: Box<dyn Any + Send + Sync>,
    ) -> Result<(), HostError> {
        self.make_resident_inner(handle, None, device)
    }

    /// Like [`Host::make_resident`], recording the exact device byte footprint
    /// `device_bytes` (for hardware block-compressed textures).
    pub fn make_resident_bytes(
        &mut self,
        handle: Handle,
        device_bytes: u64,
        device: Box<dyn Any + Send + Sync>,
    ) -> Result<(), HostError> {
        self.make_resident_inner(handle, Some(device_bytes), device)
    }

    fn make_resident_inner(
        &mut self,
        handle: Handle,
        device_bytes: Option<u64>,
        device: Box<dyn Any + Send + Sync>,
    ) -> Result<(), HostError> {
        let slot = self.slot_mut(handle)?;
        let (schema, domain) = slot.describe().expect("live slot");
        let schema = schema.clone();
        let kept = match std::mem::replace(&mut slot.storage, Storage::Free) {
            Storage::Data(data) => Some(data),
            Storage::Resident { kept, .. } => kept,
            Storage::Free => None,
        };
        slot.storage = Storage::Resident {
            schema,
            domain,
            device: Arc::from(device),
            kept,
            device_bytes,
        };
        Ok(())
    }

    /// Brings a resident Field's downloaded words into Host memory beside
    /// the device's, which stay: the two are one value, and what the device
    /// holds can still be drawn from it. A Field in memory stays as it is.
    pub fn materialize(&mut self, handle: Handle, words: Vec<u32>) -> Result<(), HostError> {
        let slot = self.slot_mut(handle)?;
        let (schema, domain) = match &slot.storage {
            Storage::Resident { kept: Some(_), .. } | Storage::Data(_) => return Ok(()),
            Storage::Resident { schema, domain, .. } => (schema.clone(), *domain),
            Storage::Free => return Err(HostError::InvalidHandle(handle)),
        };
        let data = FieldData::from_storage(schema, domain, words)?;
        if let Storage::Resident { kept, .. } = &mut slot.storage {
            *kept = Some(data);
        }
        Ok(())
    }

    /// Lets go of the Host copy a resident Field keeps of its words; the
    /// device's stay, and [`Host::materialize`] brings them back when
    /// something on the processor reads them. Answers the bytes let go.
    pub fn let_go_of_copy(&mut self, handle: Handle) -> Result<u64, HostError> {
        let slot = self.slot_mut(handle)?;
        Ok(match &mut slot.storage {
            Storage::Resident { kept, .. } => kept.take().map_or(0, |data| data.host_bytes()),
            _ => 0,
        })
    }

    /// Retains another reference to a live Field without copying its words or
    /// charging additional budget. Each retain must be paired with a release;
    /// storage and device residency stay live until the final owner releases.
    pub fn retain(&mut self, handle: Handle) -> Result<(), HostError> {
        let slot = self.slot_mut(handle)?;
        slot.refs = slot.refs.checked_add(1).ok_or(HostError::Shared(handle))?;
        Ok(())
    }

    /// Number of active owners retaining `handle`.
    pub fn refcount(&self, handle: Handle) -> Result<u32, HostError> {
        Ok(self.slot(handle)?.refs)
    }

    /// Whether `handle` has exactly one owner and is safe to mutate or move in
    /// place without affecting another owner (within this Host or shared across
    /// Hosts on the same device).
    pub fn is_unique(&self, handle: Handle) -> Result<bool, HostError> {
        let slot = self.slot(handle)?;
        if slot.refs != 1 {
            return Ok(false);
        }
        if let Storage::Resident { device, .. } = &slot.storage
            && Arc::strong_count(device) > 1
        {
            return Ok(false);
        }
        Ok(true)
    }

    /// Releases one reference to a Field, resident or not. Returns `Ok(true)`
    /// when the final reference dropped and the slot's storage and device
    /// residency were freed, or `Ok(false)` when other owners still retain it.
    pub fn release_and_check(&mut self, handle: Handle) -> Result<bool, HostError> {
        let slot = self.slot_mut(handle)?;
        if slot.refs > 1 {
            slot.refs -= 1;
            return Ok(false);
        }
        slot.refs = 0;
        let storage = std::mem::replace(&mut slot.storage, Storage::Free);
        let charge = std::mem::take(&mut slot.charge);
        let version = Version {
            field: handle,
            writes: slot.writes,
        };
        let made = slot.lineage.take();
        self.used_words -= charge;
        self.free.push(handle.index);
        // The words go to the spare pile for the next Field of that size,
        // still holding the released Field's words, and what they were
        // made from.
        if let Storage::Data(data)
        | Storage::Resident {
            kept: Some(data), ..
        } = storage
            && !data.storage.is_empty()
        {
            self.keep_spare(data.storage, Some(version), made);
        }
        Ok(true)
    }

    /// Releases one reference to a Field, resident or not. Once the last
    /// reference is released, the handle is invalid afterwards.
    pub fn release(&mut self, handle: Handle) -> Result<(), HostError> {
        self.release_and_check(handle).map(|_| ())
    }

    /// Keeps a released buffer for reuse, with the Field whose words it
    /// holds and what that was made from. The pile holds a few hundred
    /// buffers, enough for the scans of a frame to find their memories'
    /// the next, and at most a quarter of the budget (capped in 32-bit
    /// WebAssembly, whose linear memory never shrinks); the oldest beyond go.
    fn keep_spare(&mut self, words: Vec<u32>, holds: Option<Version>, made: Option<Lineage>) {
        const KEPT: usize = 256;
        #[cfg(target_arch = "wasm32")]
        let room = (self.budget_words / 4).min(4 << 20);
        #[cfg(not(target_arch = "wasm32"))]
        let room = self.budget_words / 4;
        if words.is_empty() || words.len() > room {
            return;
        }
        self.spare.push(Spare { words, holds, made });
        let mut held: usize = self.spare.iter().map(|buffer| buffer.words.len()).sum();
        while self.spare.len() > KEPT || held > room {
            let oldest = self.spare.remove(0);
            held -= oldest.words.len();
        }
    }

    /// A copy of a Field's words to write in place, as a scan's memory
    /// is, made from a released buffer where one holds words it differs
    /// from on known pages alone, those pages copied in: the buffer of the
    /// words the Field was made from, of a Field made from the Field, or of
    /// one made from the same words; else a buffer of the Field's words
    /// copied whole.
    pub fn working(&mut self, handle: Handle) -> Result<Vec<u32>, HostError> {
        let lineage = self.slot(handle)?.lineage.clone();
        let version = self.version(handle)?;
        let len = self.data(handle)?.storage().len();
        // Of the released buffers that hold words this Field differs from
        // on known pages, the one it differs from on fewest: one holding
        // words the Field was made from, one made from this Field, one
        // made from words this Field was made from too.
        let found = self
            .spare
            .iter()
            .enumerate()
            .filter(|(_, buffer)| buffer.words.len() == len)
            .filter_map(|(at, buffer)| {
                let made = buffer.made.as_ref();
                let pages = match (&lineage, buffer.holds) {
                    (Some(lineage), Some(holds)) if lineage.pages_from(holds).is_some() => {
                        lineage.pages_from(holds).cloned()
                    }
                    _ => made
                        .and_then(|made| made.pages_from(version).cloned())
                        .or_else(|| lineage.as_ref()?.shared(made?)),
                }?;
                Some((at, pages))
            })
            .min_by_key(|(_, pages)| pages.count());
        if let Some((at, pages)) = found {
            let mut words = self.spare.swap_remove(at).words;
            let storage = self.data(handle)?.storage();
            for page in pages.iter() {
                let span = Pages::span(page, len);
                words[span.clone()].copy_from_slice(&storage[span]);
            }
            return Ok(words);
        }
        let reuse = self
            .spare
            .iter()
            .position(|buffer| buffer.words.len() == len && buffer.holds.is_none())
            .map(|at| self.spare.swap_remove(at).words);
        let storage = self.data(handle)?.storage();
        Ok(match reuse {
            Some(mut words) => {
                words.copy_from_slice(storage);
                words
            }
            None => storage.to_vec(),
        })
    }

    /// Takes ownership of `data`, made from Field `base`'s words but on the
    /// pages `changed`: kept as known, so its words are copied and
    /// compared a page at a time. Where `base` is gone or of another size
    /// it is adopted as any Field.
    pub fn adopt_derived(
        &mut self,
        data: FieldData,
        base: Handle,
        changed: Pages,
    ) -> Result<Handle, HostError> {
        let known = self
            .data(base)
            .is_ok_and(|base| base.schema == data.schema && base.domain == data.domain);
        let words = self.version(base);
        let inherited = self.slot(base).ok().and_then(|slot| slot.lineage.clone());
        let handle = self.adopt(data)?;
        if known && let Ok(words) = words {
            // What the base was made from, it differs from on the base's
            // pages and its own.
            let mut from = vec![(words, changed.clone())];
            for (earlier, mut pages) in inherited.map(|lineage| lineage.from).unwrap_or_default() {
                if from.len() == ANCESTRY {
                    break;
                }
                pages.add(&changed);
                from.push((earlier, pages));
            }
            self.slot_mut(handle)?.lineage = Some(Lineage { from });
        }
        Ok(handle)
    }

    /// A live Field's words as they are now.
    pub fn version(&self, handle: Handle) -> Result<Version, HostError> {
        Ok(Version {
            field: handle,
            writes: self.slot(handle)?.writes,
        })
    }

    /// Whether `version` is still what its Field holds.
    pub fn holds(&self, version: Version) -> bool {
        self.slot(version.field)
            .is_ok_and(|slot| slot.writes == version.writes)
    }

    /// The words a Field was made from, nearest first, each with the
    /// storage words, page by page, it may differ from them on; none where
    /// that is not known.
    pub fn made_from(&self, handle: Handle) -> Result<Vec<MadeFrom>, HostError> {
        let slot = self.slot(handle)?;
        let Some(lineage) = &slot.lineage else {
            return Ok(Vec::new());
        };
        let len = slot
            .describe()
            .map_or(0, |(schema, domain)| schema.storage_words(domain.count()));
        Ok(lineage
            .from
            .iter()
            .map(|(words, pages)| MadeFrom {
                words: *words,
                changed: pages.iter().map(|page| Pages::span(page, len)).collect(),
            })
            .collect())
    }

    /// Whether two Fields in Host memory hold the same words: a Field made
    /// from the other is compared on its changed pages alone, two made from
    /// the same words on the pages either changed. `None` where either is
    /// on a device only.
    pub fn same(&self, a: Handle, b: Handle) -> Option<bool> {
        if a == b {
            return self.data(a).ok().map(|_| true);
        }
        let (first, second) = (self.data(a).ok()?, self.data(b).ok()?);
        if first.schema != second.schema || first.domain != second.domain {
            return Some(false);
        }
        if first.compressed.is_some() || second.compressed.is_some() {
            return Some(first == second);
        }
        let first_s = first.storage();
        let second_s = second.storage();
        let len = first_s.len();
        let on = |page: usize| {
            let span = Pages::span(page, len);
            first_s[span.clone()] == second_s[span]
        };
        let lineage = |field: Handle| self.slot(field).ok()?.lineage.as_ref();
        let (of_a, of_b) = (lineage(a), lineage(b));
        for (made, from) in [(of_b, a), (of_a, b)] {
            if let Some(pages) = made.and_then(|made| made.pages_from(self.version(from).ok()?)) {
                return Some(pages.iter().all(on));
            }
        }
        if let Some(pages) = of_a.and_then(|of_a| of_a.shared(of_b?)) {
            return Some(pages.iter().all(on));
        }
        Some(first == second)
    }

    /// A copy of a Field of pixels as an image. Fails with
    /// [`HostError::Resident`] on a device, [`HostError::NotPixels`] for
    /// other layouts.
    pub fn image(&self, handle: Handle) -> Result<Image, HostError> {
        self.data(handle)?.to_image()
    }

    /// The element a pixel is, in a Field of pixels.
    fn pixel_index(data: &FieldData, x: u32, y: u32) -> Result<usize, HostError> {
        if !data.schema.is_pixel() {
            return Err(HostError::NotPixels);
        }
        let width = data.domain.width();
        let height = data.domain.height() * data.domain.depth();
        if x >= width || y >= height {
            return Err(HostError::OutOfBounds {
                x,
                y,
                width,
                height,
            });
        }
        Ok(y as usize * width as usize + x as usize)
    }

    /// Reads one pixel, widened.
    pub fn read_pixel(&self, handle: Handle, x: u32, y: u32) -> Result<Pixel, HostError> {
        let data = self.data(handle)?;
        let index = Self::pixel_index(data, x, y)?;
        let storage = data.storage();
        let channel = |k: usize| f32::from_bits(data.schema.load(storage, index, k));
        Ok([channel(0), channel(1), channel(2), channel(3)])
    }

    /// Writes one pixel, narrowed as kept.
    pub fn write_pixel(
        &mut self,
        handle: Handle,
        x: u32,
        y: u32,
        pixel: Pixel,
    ) -> Result<(), HostError> {
        let data = self.data_mut(handle)?;
        let index = Self::pixel_index(data, x, y)?;
        let schema = data.schema.clone();
        let dst = data.storage_mut_uncompressed();
        for (k, v) in pixel.iter().enumerate() {
            schema.store(dst, index, k, v.to_bits());
        }
        Ok(())
    }

    fn slot(&self, handle: Handle) -> Result<&Slot, HostError> {
        self.slots
            .get(handle.index as usize)
            .filter(|slot| slot.generation == handle.generation && slot.live())
            .ok_or(HostError::InvalidHandle(handle))
    }

    fn slot_mut(&mut self, handle: Handle) -> Result<&mut Slot, HostError> {
        self.slots
            .get_mut(handle.index as usize)
            .filter(|slot| slot.generation == handle.generation && slot.live())
            .ok_or(HostError::InvalidHandle(handle))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture is a Grid of pixels; a row or a volume of them is not,
    /// nor a Grid of anything else.
    #[test]
    fn a_picture_is_a_grid_of_pixels() {
        let pixel = Schema::pixel();
        assert!(pixel.is_picture(Domain::Grid(4, 4)));
        assert!(!pixel.is_picture(Domain::Rows(16)));
        assert!(!pixel.is_picture(Domain::Volume(4, 4, 4)));
        assert!(!Schema::new(vec![Scalar::Float]).is_picture(Domain::Grid(4, 4)));
    }

    /// Released words are reused, and the pile is bounded to a quarter of
    /// the budget.
    #[test]
    fn released_words_come_back_and_the_pile_is_bounded() {
        let mut host = Host::new(4096);
        let schema = Schema::new(vec![Scalar::Int]);
        let first = host.create(schema.clone(), Domain::Rows(256)).unwrap();
        host.write_storage(first, &[7; 256]).unwrap();
        host.release(first).unwrap();
        // A plain `create` is zeroed however the words come to it.
        let again = host.create(schema.clone(), Domain::Rows(256)).unwrap();
        assert!(host.data(again).unwrap().storage().iter().all(|w| *w == 0));
        host.release(again).unwrap();

        // The pile holds at most a quarter of the budget.
        for _ in 0..32 {
            let big = host.create(schema.clone(), Domain::Rows(400)).unwrap();
            host.release(big).unwrap();
        }
        let held: usize = host.spare.iter().map(|buffer| buffer.words.len()).sum();
        assert!(held <= 4096 / 4, "the pile holds {held} words");
        assert_eq!(host.live(), 0);

        // A buffer larger than the pile allows is freed.
        let huge = host.create(schema, Domain::Rows(2048)).unwrap();
        host.release(huge).unwrap();
        assert!(
            host.spare
                .iter()
                .all(|buffer| buffer.words.len() <= 4096 / 4)
        );
    }

    fn rows(host: &mut Host, words: Vec<u32>) -> Handle {
        let count = words.len() as u32;
        host.adopt(
            FieldData::from_storage(Schema::new(vec![Scalar::Int]), Domain::Rows(count), words)
                .unwrap(),
        )
        .unwrap()
    }

    /// A Field made from another on a few pages: compared on them alone,
    /// its working copy made from the released base's buffer with those
    /// pages copied in; written in place, it is a Field as any other.
    #[test]
    fn a_field_made_from_another_is_copied_and_compared_a_page_at_a_time() {
        let len = PAGE_WORDS * 4 + 17;
        let mut host = Host::new(len * 16);
        let schema = Schema::new(vec![Scalar::Int]);
        let base = rows(&mut host, (0..len as u32).collect());

        // A word changed on the third page: told so, the two differ.
        let mut words = host.working(base).unwrap();
        words[PAGE_WORDS * 2 + 5] = 99;
        let mut changed = Pages::new();
        changed.mark(PAGE_WORDS * 2 + 5);
        let made = host
            .adopt_derived(
                FieldData::from_storage(schema.clone(), Domain::Rows(len as u32), words).unwrap(),
                base,
                changed,
            )
            .unwrap();
        assert_eq!(host.same(base, made), Some(false));
        assert_eq!(host.same(made, base), Some(false));

        // Made again with nothing changed: the same, and the same as a copy
        // known to nothing.
        let unchanged = host.working(made).unwrap();
        let again = host
            .adopt_derived(
                FieldData::from_storage(
                    schema.clone(),
                    Domain::Rows(len as u32),
                    unchanged.clone(),
                )
                .unwrap(),
                made,
                Pages::new(),
            )
            .unwrap();
        assert_eq!(host.same(made, again), Some(true));
        let plain = rows(&mut host, unchanged);
        assert_eq!(host.same(again, plain), Some(true));

        // The base released, its buffer still holds its words: the working
        // copy of what was made from it is that buffer with the page copied.
        let expected = host.data(made).unwrap().storage().to_vec();
        host.release(base).unwrap();
        let spare_before = host.spare.len();
        let working = host.working(made).unwrap();
        assert_eq!(working, expected);
        assert_eq!(
            host.spare.len(),
            spare_before - 1,
            "the base's buffer was taken"
        );

        // Written in place, what it was made from is no longer known: the
        // two are compared word for word, and differ.
        host.write_storage(again, &vec![1; len]).unwrap();
        assert_eq!(host.same(made, again), Some(false));
        let ones = rows(&mut host, vec![1; len]);
        assert_eq!(host.same(again, ones), Some(true));
    }

    /// Two Fields made from the same words are compared on the pages
    /// either changed; a base written in place after a Field was made from
    /// it is not what that Field was made from, in memory or released.
    #[test]
    fn a_base_written_in_place_is_no_longer_what_was_made_from_it() {
        let len = PAGE_WORDS * 3;
        let mut host = Host::new(len * 32);
        let schema = Schema::new(vec![Scalar::Int]);
        let base = rows(&mut host, vec![0; len]);
        let made = |host: &mut Host, at: usize| {
            let mut words = host.working(base).unwrap();
            words[at] = 5;
            let mut changed = Pages::new();
            changed.mark(at);
            let field = FieldData::from_storage(schema.clone(), Domain::Rows(len as u32), words);
            host.adopt_derived(field.unwrap(), base, changed).unwrap()
        };
        // Siblings: one changed the first page, one the third.
        let first = made(&mut host, 1);
        let third = made(&mut host, PAGE_WORDS * 2);
        assert_eq!(host.same(first, third), Some(false));
        let again = made(&mut host, 1);
        assert_eq!(host.same(first, again), Some(true));

        // The base written in place on a page neither changed: they differ
        // from it there, and it is compared whole.
        let words = host.working(base).unwrap();
        let field = FieldData::from_storage(schema.clone(), Domain::Rows(len as u32), words);
        let unchanged = host
            .adopt_derived(field.unwrap(), base, Pages::new())
            .unwrap();
        assert_eq!(host.same(base, unchanged), Some(true));
        let version = host.version(base).unwrap();
        host.write_element(base, PAGE_WORDS as u32 + 3, &[7])
            .unwrap();
        assert!(!host.holds(version));
        assert_eq!(host.same(base, unchanged), Some(false));
        assert_eq!(host.same(unchanged, base), Some(false));

        // Released, its buffer holds the written words: what was made from
        // it before is copied whole, not from that buffer.
        host.release(base).unwrap();
        let working = host.working(first).unwrap();
        assert_eq!(working, host.data(first).unwrap().storage());
    }

    /// A scan's memory bound to the same empty Field run after run: the
    /// buffer the last run's memory left is that Field's words but on
    /// the pages it changed, so the next working copy is made from it with
    /// those pages alone copied back; and a Field made from words two
    /// Fields were made from is made from the other's buffer, on the
    /// pages either changed.
    #[test]
    fn a_working_copy_is_made_from_what_was_made_from_the_same_words() {
        let len = PAGE_WORDS * 4;
        let mut host = Host::new(len * 64);
        let schema = Schema::new(vec![Scalar::Int]);
        let empty = rows(&mut host, vec![0; len]);
        let run = |host: &mut Host, from: Handle, at: usize| {
            let mut words = host.working(from).unwrap();
            assert_eq!(
                &words,
                host.data(from).unwrap().storage(),
                "the working copy is the Field"
            );
            words[at] = 9;
            let mut changed = Pages::new();
            changed.mark(at);
            let field = FieldData::from_storage(schema.clone(), Domain::Rows(len as u32), words);
            host.adopt_derived(field.unwrap(), from, changed).unwrap()
        };
        // Run after run from the same Field, the last memory released.
        let first = run(&mut host, empty, 5);
        host.release(first).unwrap();
        let held = host.spare.len();
        let second = run(&mut host, empty, PAGE_WORDS * 3);
        assert_eq!(
            host.spare.len(),
            held - 1,
            "the released memory's buffer was taken"
        );
        host.release(second).unwrap();

        // Siblings: one made from the empty Field, released; another made
        // from it is worked from that one's buffer.
        let one = run(&mut host, empty, PAGE_WORDS);
        let other = run(&mut host, empty, PAGE_WORDS * 2);
        host.release(one).unwrap();
        let held = host.spare.len();
        let words = host.working(other).unwrap();
        assert_eq!(&words, host.data(other).unwrap().storage());
        assert_eq!(host.spare.len(), held - 1);

        // Written in place after, the empty Field is not what the buffers
        // stand for: its working copy has the written word.
        host.write_element(empty, 7, &[3]).unwrap();
        let words = host.working(empty).unwrap();
        assert_eq!(words[7], 3);
        assert_eq!(&words, host.data(empty).unwrap().storage());
    }

    /// A Field made from one made from another is known to differ from
    /// either on the pages changed since: a chain of scans finds the
    /// buffer of the chain's start, and compares with it, page by page.
    #[test]
    fn a_field_is_known_by_what_it_was_made_from_generations_back() {
        let len = PAGE_WORDS * 6;
        let mut host = Host::new(len * 64);
        let schema = Schema::new(vec![Scalar::Int]);
        let start = rows(&mut host, vec![1; len]);
        let step = |host: &mut Host, from: Handle, at: usize| {
            let mut words = host.working(from).unwrap();
            words[at] = 2;
            let mut changed = Pages::new();
            changed.mark(at);
            let field = FieldData::from_storage(schema.clone(), Domain::Rows(len as u32), words);
            host.adopt_derived(field.unwrap(), from, changed).unwrap()
        };
        let second = step(&mut host, start, 3);
        let third = step(&mut host, second, PAGE_WORDS * 4);
        assert_eq!(host.made_from(third).unwrap().len(), 2);
        assert_eq!(
            host.made_from(third).unwrap()[1].changed.len(),
            2,
            "two pages since the start"
        );
        // Compared with the start on the two pages alone, and differing.
        assert_eq!(host.same(start, third), Some(false));
        // The start released: the third's working copy is its buffer with
        // the two pages copied in.
        host.release(start).unwrap();
        let held = host.spare.len();
        let words = host.working(third).unwrap();
        assert_eq!(&words, host.data(third).unwrap().storage());
        assert_eq!(host.spare.len(), held - 1);
    }

    /// A released Field's buffer is known by its handle, generation and
    /// all: a Field made in its slot after is another, and its buffer does
    /// not stand for the first's words.
    #[test]
    fn a_spare_buffer_holds_the_words_of_the_field_it_came_from_alone() {
        let mut host = Host::new(PAGE_WORDS * 64);
        let schema = Schema::new(vec![Scalar::Int]);
        let base = rows(&mut host, vec![3; PAGE_WORDS]);
        let made = host
            .adopt_derived(
                FieldData::from_storage(
                    schema,
                    Domain::Rows(PAGE_WORDS as u32),
                    vec![3; PAGE_WORDS],
                )
                .unwrap(),
                base,
                Pages::new(),
            )
            .unwrap();
        host.release(base).unwrap();
        let other = rows(&mut host, vec![8; PAGE_WORDS]);
        assert_eq!(other.index, base.index, "the slot is taken again");
        host.release(other).unwrap();
        let working = host.working(made).unwrap();
        assert!(working.iter().all(|w| *w == 3));
        assert!(
            host.spare.iter().any(
                |buffer| buffer.holds.is_some_and(|holds| holds.field == other)
                    && buffer.words.iter().all(|w| *w == 8)
            ),
            "the other's buffer was left"
        );
    }

    #[test]
    fn handles_become_invalid_after_release() {
        let mut host = Host::new(64);
        let image = host.create_image(2, 2).unwrap();
        host.write_pixel(image, 1, 1, [1.0, 0.5, 0.25, 1.0])
            .unwrap();
        assert_eq!(host.read_pixel(image, 1, 1).unwrap(), [1.0, 0.5, 0.25, 1.0]);
        host.release(image).unwrap();
        assert_eq!(
            host.read_pixel(image, 0, 0),
            Err(HostError::InvalidHandle(image))
        );
        assert_eq!(host.release(image), Err(HostError::InvalidHandle(image)));
        // A reused slot receives a new generation, so the old handle stays dead.
        let reused = host.create_image(1, 1).unwrap();
        assert_ne!(reused, image);
        assert!(host.read_pixel(image, 0, 0).is_err());
        assert_eq!(host.live(), 1);
    }

    #[test]
    fn budget_is_enforced_in_words_and_returned() {
        let mut host = Host::new(32);
        let first = host.create_image(2, 2).unwrap();
        assert_eq!(
            host.create_image(3, 3),
            Err(HostError::BudgetExceeded {
                requested: 36,
                available: 16
            })
        );
        host.release(first).unwrap();
        assert_eq!(host.used_words(), 0);
        assert!(host.create_image(2, 4).is_ok());
    }

    /// Reserved room counts against the budget until given back; a reserve
    /// past it is refused whole.
    #[test]
    fn reserved_room_counts_against_the_budget_until_given_back() {
        let mut host = Host::new(32);
        let first = host.create_image(2, 2).unwrap();
        let pixel = Schema::pixel();
        assert_eq!(
            host.reserve(&[(&pixel, Domain::Grid(3, 1)), (&pixel, Domain::Grid(3, 1))]),
            Err(HostError::BudgetExceeded {
                requested: 24,
                available: 16
            })
        );
        let reserved = host.reserve(&[(&pixel, Domain::Grid(3, 1))]).unwrap();
        assert_eq!(reserved, 12);
        assert!(host.create_image(1, 2).is_err(), "4 words are left");
        assert!(host.create_image(1, 1).is_ok());
        host.unreserve(reserved);
        assert!(host.create_image(1, 2).is_ok());
        host.release(first).unwrap();
    }

    #[test]
    fn resident_fields_keep_identity_extent_and_budget_and_hide_words_made_on_a_device() {
        let mut host = Host::new(32);
        let image = host.create_image(2, 2).unwrap();
        host.write_pixel(image, 0, 0, [1.0; 4]).unwrap();
        // Uploaded, a Field keeps its words in memory beside the device's.
        host.make_resident(image, Box::new(42u32)).unwrap();
        assert_eq!(host.domain(image).unwrap(), Domain::Grid(2, 2));
        assert_eq!(host.resident_count(), 1);
        assert_eq!(host.used_words(), 16);
        assert_eq!(host.read_pixel(image, 0, 0).unwrap(), [1.0; 4]);
        let device = host.resident(image).unwrap().unwrap();
        assert_eq!(device.downcast_ref::<u32>(), Some(&42));
        // What memory holds needs nothing from the device.
        host.materialize(image, vec![0.5f32.to_bits(); 16]).unwrap();
        assert_eq!(host.read_pixel(image, 1, 1).unwrap(), [0.0; 4]);
        // Words written in memory are no longer the device's.
        host.write_pixel(image, 1, 1, [0.25; 4]).unwrap();
        assert!(host.resident(image).unwrap().is_none());
        // A Field made on a device has no words in memory until brought back.
        let resident = host
            .adopt_resident(Schema::pixel(), Domain::Grid(2, 2), Box::new(7u8))
            .unwrap();
        assert_eq!(
            host.read_pixel(resident, 0, 0),
            Err(HostError::Resident(resident))
        );
        assert_eq!(
            host.image(resident).unwrap_err(),
            HostError::Resident(resident)
        );
        host.materialize(resident, vec![0.5f32.to_bits(); 16])
            .unwrap();
        assert_eq!(host.read_pixel(resident, 1, 1).unwrap(), [0.5; 4]);
        // Brought back, it is still on the device too.
        assert_eq!(
            host.resident(resident)
                .unwrap()
                .unwrap()
                .downcast_ref::<u8>(),
            Some(&7)
        );
        assert_eq!(host.live(), 2);
        host.release(resident).unwrap();
        host.release(image).unwrap();
        assert_eq!(host.used_words(), 0);
    }

    #[test]
    fn every_shape_shares_the_store_and_images_are_a_view() {
        let mut host = Host::new(64);
        let schema = Schema::new(vec![Scalar::Float, Scalar::Int, Scalar::Bool]);
        let rows = host.create(schema.clone(), Domain::Rows(4)).unwrap();
        assert_eq!(host.domain(rows).unwrap(), Domain::Rows(4));
        assert_eq!(host.used_words(), 12);
        assert_eq!(host.image(rows).unwrap_err(), HostError::NotPixels);
        assert_eq!(host.schema(rows).unwrap(), &schema);
        let words: Vec<u32> = (0..12).collect();
        host.write_storage(rows, &words).unwrap();
        assert_eq!(&*host.element(rows, 2).unwrap(), &[6, 7, 8]);
        host.write_element(rows, 3, &[1, 2, 3]).unwrap();
        assert_eq!(&*host.element(rows, 3).unwrap(), &[1, 2, 3]);
        assert_eq!(
            host.element(rows, 4).unwrap_err(),
            HostError::ElementOutOfBounds { index: 4, count: 4 }
        );
        let kept = host.data(rows).unwrap().storage().to_vec();
        host.make_resident(rows, Box::new(1u8)).unwrap();
        assert_eq!(host.schema(rows).unwrap(), &schema);
        assert_eq!(host.data(rows).unwrap().storage(), &kept[..]);

        let volume = host
            .create(Schema::new(vec![Scalar::Float]), Domain::Volume(2, 2, 3))
            .unwrap();
        assert_eq!(host.domain(volume).unwrap().count(), 12);
        assert_eq!(host.image_size(volume).unwrap(), (2, 2));

        // A grid of four floats is an image, whichever way it was made.
        let grid = host.create(Schema::pixel(), Domain::Grid(2, 1)).unwrap();
        host.write_pixel(grid, 1, 0, [0.25, 0.5, 0.75, 1.0])
            .unwrap();
        let image = host.image(grid).unwrap();
        assert_eq!(image.pixels()[1], [0.25, 0.5, 0.75, 1.0]);
        assert_eq!(host.element(grid, 1).unwrap()[0], 0.25f32.to_bits());
        host.release(rows).unwrap();
        host.release(volume).unwrap();
        host.release(grid).unwrap();
        assert_eq!(host.used_words(), 0);
    }

    #[test]
    fn bounds_and_sizes_are_checked() {
        let mut host = Host::new(32);
        assert_eq!(host.create_image(0, 4), Err(HostError::ZeroSize));
        let image = host.create_image(2, 2).unwrap();
        assert_eq!(
            host.read_pixel(image, 2, 0),
            Err(HostError::OutOfBounds {
                x: 2,
                y: 0,
                width: 2,
                height: 2
            })
        );
        assert_eq!(
            Image::from_pixels(2, 2, vec![[0.0; 4]; 3]).unwrap_err(),
            HostError::PixelCount {
                expected: 4,
                actual: 3
            }
        );
        assert_eq!(
            host.write_storage(image, &[0; 3]).unwrap_err(),
            HostError::WordCount {
                expected: 16,
                actual: 3
            }
        );
    }

    /// A domain is refused for its cost before allocation: past the budget,
    /// past `Int` indices, past `usize` overflow.
    #[test]
    fn a_domain_is_refused_before_it_is_allocated() {
        let mut host = Host::new(1 << 20);
        let int = Schema::new(vec![Scalar::Int]);
        // Two billion words: refused, not tried.
        assert_eq!(
            host.create(int.clone(), Domain::Rows(i32::MAX as u32)),
            Err(HostError::BudgetExceeded {
                requested: i32::MAX as usize,
                available: 1 << 20
            })
        );
        for huge in [
            Domain::Rows(1 << 31),
            Domain::Grid(u32::MAX, u32::MAX),
            Domain::Volume(1 << 22, 1 << 21, 1 << 21),
            Domain::Volume(u32::MAX, u32::MAX, u32::MAX),
        ] {
            assert_eq!(
                host.create(int.clone(), huge),
                Err(HostError::TooManyElements(huge))
            );
            assert_eq!(
                host.create_for_fill(int.clone(), huge),
                Err(HostError::TooManyElements(huge))
            );
            assert_eq!(
                host.can_hold(&[(&int, huge)]),
                Err(HostError::TooManyElements(huge))
            );
            assert!(FieldData::from_values(int.clone(), huge, &[]).is_err());
        }
        // Several are charged as one.
        let half = Domain::Rows(1 << 19);
        assert!(host.can_hold(&[(&int, half)]).is_ok());
        assert!(
            host.can_hold(&[(&int, half), (&int, half), (&int, half)])
                .is_err()
        );
        assert_eq!(host.used_words(), 0);
    }

    #[test]
    fn a_narrow_field_is_charged_and_kept_as_its_bytes_and_read_as_values() {
        // A 3 by 2 picture of bytes takes six words; of floats,
        // twenty-four.
        let mut host = Host::new(64);
        let bytes = Schema::pixel().with_encoding(Encoding::Unorm8).unwrap();
        assert!(bytes.is_pixel() && !bytes.is_wide());
        assert_eq!(bytes.element_bytes(), 4);
        assert_eq!(bytes.to_string(), "f:unorm8,f:unorm8,f:unorm8,f:unorm8");
        assert_eq!(bytes.describe(), "four floats (a pixel) kept as unorm8");
        assert_eq!(bytes.to_string().parse::<Schema>().unwrap(), bytes);
        let picture = host.create(bytes, Domain::Grid(3, 2)).unwrap();
        assert_eq!(host.used_words(), 6);
        host.write_pixel(picture, 2, 1, [1.0, 0.5, -3.0, 0.25])
            .unwrap();
        let pixel = host.read_pixel(picture, 2, 1).unwrap();
        assert_eq!(pixel[0], 1.0);
        assert_eq!(pixel[2], 0.0, "clamped");
        assert_eq!(pixel[1], 128.0 * encoding::UNORM8);
        assert_eq!(host.data(picture).unwrap().storage()[5], 0x40_00_80_FF);
        let image = host.image(picture).unwrap();
        assert_eq!(image.pixels()[5], pixel);

        // Five byte rows fill two words; the last three bytes stay zero.
        let row = Schema::new(vec![Scalar::Int])
            .with_encoding(Encoding::I8)
            .unwrap();
        let values: Vec<u32> = [1i32, -1, 300, 127, -128]
            .iter()
            .map(|v| *v as u32)
            .collect();
        let data = FieldData::from_values(row, Domain::Rows(5), &values).unwrap();
        assert_eq!(data.storage(), &[0x7F_2C_FF_01, 0x80]);
        let back: Vec<i32> = data.values().iter().map(|w| *w as i32).collect();
        assert_eq!(back, [1, -1, 44, 127, -128]);

        // What cannot be kept is refused where the schema is made.
        assert!(
            Schema::new(vec![Scalar::Int])
                .with_encoding(Encoding::F16)
                .is_err()
        );
        assert!(
            Schema::encoded(
                vec![Scalar::Float, Scalar::Float],
                vec![Encoding::Unorm8, Encoding::F16]
            )
            .is_err(),
            "a half at byte one"
        );
    }

    #[test]
    fn a_64_bit_scalar_is_two_words_written_as_one_letter() {
        let schema: Schema = "d,l,f".parse().unwrap();
        assert_eq!(
            schema.scalars(),
            &[
                Scalar::Double,
                Scalar::Double,
                Scalar::Long,
                Scalar::Long,
                Scalar::Float
            ]
        );
        assert_eq!(schema.value_words(), 5);
        assert_eq!(schema.element_bytes(), 20);
        assert_eq!(schema.to_string(), "d,l,f");
        assert_eq!(schema.describe(), "one double, one long and one float");
        // A lone word of a pair is refused; a 64-bit scalar is kept whole.
        assert!(Schema::encoded(vec![Scalar::Double], vec![Encoding::Word]).is_err());
        assert!(
            Schema::encoded(vec![Scalar::Double, Scalar::Long], vec![Encoding::Word; 2]).is_err()
        );
        assert!("d:f16".parse::<Schema>().is_err());
        assert!("l:u8".parse::<Schema>().is_err());
    }

    #[test]
    fn is_block_compressed_distinguishes_compressed_host_and_resident_fields() {
        let mut host = Host::new(4096);
        let plain = host.create(Schema::pixel(), Domain::Grid(4, 4)).unwrap();
        assert!(!host.is_block_compressed(plain));

        let resident_plain = host
            .adopt_resident(Schema::pixel(), Domain::Grid(4, 4), Box::new(()))
            .unwrap();
        assert!(!host.is_block_compressed(resident_plain));

        let blocks =
            CompressedBlocks::new(BlockFormat::Bc7RgbaUnorm, Domain::Grid(4, 4), vec![0u8; 16])
                .unwrap();
        let host_bc = host
            .adopt(FieldData::from_blocks(Domain::Grid(4, 4), blocks).unwrap())
            .unwrap();
        assert!(host.is_block_compressed(host_bc));

        let resident_bc = host
            .adopt_resident_bytes(Schema::pixel(), Domain::Grid(4, 4), 16, Box::new(()))
            .unwrap();
        assert!(host.is_block_compressed(resident_bc));
    }

    #[test]
    fn retain_and_release_share_storage_and_guard_in_place_mutation() {
        let mut host = Host::new(4096);
        let handle = host
            .create(Schema::new(vec![Scalar::Float]), Domain::Rows(8))
            .unwrap();
        let initial_words = host.used_words();
        assert_eq!(host.refcount(handle), Ok(1));
        assert_eq!(host.is_unique(handle), Ok(true));

        let payload: Vec<u32> = (0..8).map(|i| (i as f32).to_bits()).collect();
        host.write_values(handle, &payload).unwrap();

        // Retaining adds zero words to the budget and blocks in-place mutation.
        host.retain(handle).unwrap();
        host.retain(handle).unwrap();
        assert_eq!(host.refcount(handle), Ok(3));
        assert_eq!(host.is_unique(handle), Ok(false));
        assert_eq!(host.used_words(), initial_words);
        assert_eq!(host.live(), 1);
        assert_eq!(
            host.storage_mut(handle).unwrap_err(),
            HostError::Shared(handle)
        );
        assert_eq!(
            host.write_values(handle, &payload).unwrap_err(),
            HostError::Shared(handle)
        );
        assert_eq!(
            host.write_storage(handle, &payload).unwrap_err(),
            HostError::Shared(handle)
        );
        assert_eq!(
            host.write_element(handle, 0, &[1.0f32.to_bits()])
                .unwrap_err(),
            HostError::Shared(handle)
        );

        // Residency transitions preserve the immutable logical value while shared.
        host.make_resident(handle, Box::new(42u32)).unwrap();
        assert_eq!(host.resident_count(), 1);
        assert_eq!(host.let_go_of_copy(handle).unwrap(), 32);
        host.materialize(handle, payload.clone()).unwrap();
        assert_eq!(host.data(handle).unwrap().storage(), payload.as_slice());

        // Non-final releases decrement refcount without freeing storage or device residency.
        assert_eq!(host.release_and_check(handle), Ok(false));
        assert_eq!(host.refcount(handle), Ok(2));
        assert_eq!(host.used_words(), initial_words);
        assert_eq!(host.live(), 1);

        assert_eq!(host.release_and_check(handle), Ok(false));
        assert_eq!(host.refcount(handle), Ok(1));
        assert_eq!(host.is_unique(handle), Ok(true));

        // Final release frees storage, drops device residency, and returns the budget.
        assert_eq!(host.release_and_check(handle), Ok(true));
        assert_eq!(host.used_words(), 0);
        assert_eq!(host.live(), 0);
        assert_eq!(host.resident_count(), 0);
        assert_eq!(host.refcount(handle), Err(HostError::InvalidHandle(handle)));
        assert_eq!(host.retain(handle), Err(HostError::InvalidHandle(handle)));
    }

    #[test]
    fn resident_shared_hands_off_device_object_zero_copy_across_hosts() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct FakeDevice {
            tag: u32,
            drops: Arc<AtomicUsize>,
        }
        impl Drop for FakeDevice {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::SeqCst);
            }
        }

        let drops = Arc::new(AtomicUsize::new(0));
        let mut host_a = Host::new(4096);
        let mut host_b = Host::new(4096);

        let handle_a = host_a
            .adopt_resident(
                Schema::pixel(),
                Domain::Grid(2, 2),
                Box::new(FakeDevice {
                    tag: 77,
                    drops: Arc::clone(&drops),
                }),
            )
            .unwrap();
        assert_eq!(host_a.is_unique(handle_a), Ok(true));
        assert_eq!(
            host_a
                .resident(handle_a)
                .unwrap()
                .unwrap()
                .downcast_ref::<FakeDevice>()
                .map(|d| d.tag),
            Some(77)
        );

        let shared = host_a.resident_shared(handle_a).unwrap().expect("resident");
        let handle_b = host_b
            .adopt_resident_shared(
                shared.schema,
                shared.domain,
                shared.device_bytes,
                shared.device,
            )
            .unwrap();

        // While shared across two Hosts, neither considers it unique for in-place mutation.
        assert_eq!(host_a.is_unique(handle_a), Ok(false));
        assert_eq!(host_b.is_unique(handle_b), Ok(false));
        assert_eq!(
            host_b
                .resident(handle_b)
                .unwrap()
                .unwrap()
                .downcast_ref::<FakeDevice>()
                .map(|d| d.tag),
            Some(77)
        );

        // Releasing Host A keeps the device object alive and restores uniqueness in Host B.
        host_a.release(handle_a).unwrap();
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        assert_eq!(host_b.is_unique(handle_b), Ok(true));

        // Final release drops the device object exactly once.
        host_b.release(handle_b).unwrap();
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }
}
