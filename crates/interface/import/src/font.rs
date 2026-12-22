//! A TrueType or OpenType font as Fields a scene's Kernels lay out and
//! draw: each glyph's outline flattened to line segments in ems, y up,
//! filled by the nonzero rule. `ttf-parser` reads
//! the font (quadratic and cubic outlines, the character map). What is
//! left out is named in the notes.
//!
//! Three files are written:
//!
//! - `<stem>.glyphs.field`: a row a glyph in order of code, the layout
//!   [`glyph_schema`] gives; the first, of code -1, is the font's glyph for
//!   a character it lacks;
//! - `<stem>.segments.field`: `Rows<Vec4>`, a segment `a.x, a.y, b.x, b.y`;
//! - `<stem>.metrics.field`: `Rows<Metrics>`, one row, [`metrics_schema`].

use std::path::{Path, PathBuf};

use entelechy_host::{Domain, FieldData, Schema};

pub use entelechy_formats::font::{
    CompactFont, CompactGlyph, Outline, Verb, glyph_schema, metrics_schema, segment_schema,
};

/// What a font import produced.
#[derive(Debug)]
pub struct Imported {
    /// The files written.
    pub files: Vec<PathBuf>,
    /// Characters imported, the missing glyph not counted.
    pub glyphs: usize,
    /// Segments over all glyphs.
    pub segments: usize,
    /// Characters asked for that the font lacks.
    pub missing: Vec<char>,
    /// What was left out, in words.
    pub notes: Vec<String>,
}

/// The three Fields of a font.
#[derive(Debug)]
pub struct Fields {
    /// A row a glyph, in order of code.
    pub glyphs: FieldData,
    /// `Rows<Vec4>`, the segments.
    pub segments: FieldData,
    /// `Rows<Metrics>`, the font's measures.
    pub metrics: FieldData,
}

/// Reads the font at `path` and writes the Fields of `chars`, or of every
/// character it maps when none are given, into `out_dir`.
pub fn import(path: &Path, out_dir: &Path, chars: Option<&str>) -> Result<Imported, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("font")
        .to_owned();
    let (fields, imported) = read(&bytes, chars)?;
    std::fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    let mut files = Vec::new();
    for (name, data) in [
        ("glyphs", &fields.glyphs),
        ("segments", &fields.segments),
        ("metrics", &fields.metrics),
    ] {
        let file = out_dir.join(format!("{stem}.{name}.field"));
        std::fs::write(&file, entelechy_formats::file::encode_data_compressed(data))
            .map_err(|e| format!("{}: {e}", file.display()))?;
        files.push(file);
    }
    Ok(Imported { files, ..imported })
}

/// Reads a font into unflattened [`CompactFont`] contours for `chars` (every
/// mapped character when `None`). When `allow_empty` is false, a non-empty
/// character filter that maps nothing in the font is refused.
pub fn read_compact(
    bytes: &[u8],
    chars: Option<&str>,
    allow_empty: bool,
) -> Result<(CompactFont, Imported), String> {
    let face = ttf_parser::Face::parse(bytes, 0)
        .map_err(|e| format!("not a TrueType or OpenType font this reads: {e}"))?;
    let units = face.units_per_em();
    if units == 0 {
        return Err("font has zero units per em".into());
    }
    let mut codes: Vec<char> = match chars {
        Some(text) => text.chars().collect(),
        None => {
            let mut all = Vec::new();
            if let Some(table) = face.tables().cmap {
                for sub in table.subtables {
                    if sub.is_unicode() {
                        sub.codepoints(|c| all.extend(char::from_u32(c)));
                    }
                }
            }
            all
        }
    };
    codes.sort_unstable();
    codes.dedup();
    let mut missing = Vec::new();
    let mut entries: Vec<(i32, ttf_parser::GlyphId)> = vec![(-1, ttf_parser::GlyphId(0))];
    for c in codes {
        match face.glyph_index(c) {
            Some(id) => entries.push((c as i32, id)),
            None if c.is_control() => {}
            None => missing.push(c),
        }
    }
    if entries.len() == 1 && !allow_empty {
        return Err("the font maps none of the characters asked for".into());
    }
    let mut seen_shapes: std::collections::HashMap<u16, u32> = std::collections::HashMap::new();
    let mut shapes: Vec<Vec<Verb>> = Vec::new();
    let mut glyphs: Vec<CompactGlyph> = Vec::with_capacity(entries.len());
    for &(code, id) in &entries {
        let advance = i32::from(face.glyph_hor_advance(id).unwrap_or(0));
        let shape = if let Some(&existing) = seen_shapes.get(&id.0) {
            existing
        } else {
            let idx = shapes.len() as u32;
            let mut recorder = Recorder::default();
            face.outline_glyph(id, &mut recorder);
            shapes.push(recorder.0);
            seen_shapes.insert(id.0, idx);
            idx
        };
        glyphs.push(CompactGlyph {
            code,
            advance,
            shape,
        });
    }
    let em = 1.0 / f32::from(units);
    let metrics = [
        i32::from(units) as u32,
        (f32::from(face.ascender()) * em).to_bits(),
        (f32::from(face.descender()) * em).to_bits(),
        (f32::from(face.line_gap()) * em).to_bits(),
    ];
    let mut notes = vec![
        "kerning, ligatures and shaping are left out; each character is its own glyph at its own advance"
            .to_owned(),
    ];
    if face.is_variable() {
        notes.push("a variable font is read at its default instance".into());
    }
    let imported = Imported {
        files: Vec::new(),
        glyphs: entries.len() - 1,
        segments: 0,
        missing,
        notes,
    };
    Ok((
        CompactFont {
            units,
            metrics,
            glyphs,
            shapes,
        },
        imported,
    ))
}

/// Reads a font into the Fields of `chars` (every mapped character when
/// `None`) and what was left out.
pub fn read(bytes: &[u8], chars: Option<&str>) -> Result<(Fields, Imported), String> {
    let (compact, mut imported) = read_compact(bytes, chars, false)?;
    let (glyphs, segments, metrics) = compact.to_fields()?;
    let any_segments = glyphs
        .storage()
        .as_chunks::<8>()
        .0
        .iter()
        .any(|row| row[3] > 0);
    imported.segments = if any_segments {
        segments.domain().count()
    } else {
        0
    };
    Ok((
        Fields {
            glyphs,
            segments,
            metrics,
        },
        imported,
    ))
}

/// The Fields of the characters `codes` asks for, a glyph row each in the
/// order asked (row `k` codes[k]'s), for a scene's `font` node: a code
/// the font lacks, or none (zero or below), is the missing glyph's row
/// with its code -1 and no outline; no codes, one such row.
pub fn glyphs_of(bytes: &[u8], codes: &[i32]) -> Result<Fields, String> {
    let face = ttf_parser::Face::parse(bytes, 0)
        .map_err(|e| format!("not a TrueType or OpenType font this reads: {e}"))?;
    let mut drawer = Drawer::new(&face);
    let missing_advance =
        i32::from(face.glyph_hor_advance(ttf_parser::GlyphId(0)).unwrap_or(0)) as u32;
    let mut glyphs: Vec<u32> = Vec::new();
    for &code in codes {
        let id = u32::try_from(code)
            .ok()
            .filter(|&c| c > 0)
            .and_then(char::from_u32)
            .and_then(|c| face.glyph_index(c));
        match id {
            Some(id) => glyphs.extend(drawer.row(code, id)),
            None => glyphs.extend([-1i32 as u32, missing_advance, 0, 0, 0, 0, 0, 0]),
        }
    }
    let rows = codes.len().max(1);
    if codes.is_empty() {
        glyphs.extend([-1i32 as u32, missing_advance, 0, 0, 0, 0, 0, 0]);
    }
    drawer.fields(glyphs, rows)
}

/// A font node's Fields before its font is read, or when it cannot be:
/// one row of the missing glyph's (code -1, no outline), one segment of
/// zeros, and zero measures.
pub fn placeholder() -> Fields {
    let field = |schema: Schema, words: Vec<u32>| {
        FieldData::from_storage(schema, Domain::Rows(1), words)
            .expect("one row of the schema's words")
    };
    Fields {
        glyphs: field(glyph_schema(), vec![-1i32 as u32, 0, 0, 0, 0, 0, 0, 0]),
        segments: field(segment_schema(), vec![0; 4]),
        metrics: field(metrics_schema(), vec![0; 4]),
    }
}

/// A glyph's outline flattened to line segments and rasterized to an
/// anti-aliased alpha bitmap (`0..=255` coverage) for native Player HUD/UI text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UiGlyph {
    /// Bitmap width in physical pixels.
    pub width: u32,
    /// Bitmap height in physical pixels.
    pub height: u32,
    /// Vertical offset (pixels) relative to the 5x7 ASCII glyph cell top.
    pub y_offset: i32,
    /// Row-major `0..=255` alpha coverage bytes (`width * height`).
    pub alpha: Vec<u8>,
}

/// Rasterizes a single glyph from raw TrueType/OpenType/TTC font `bytes` into
/// a `(box_w x box_h)` anti-aliased alpha bitmap using 4x vertical analytical
/// scanline coverage. Returns `None` if the font cannot be parsed, lacks `ch`,
/// or the glyph has no outline (such as whitespace).
pub fn rasterize_glyph_from_bytes(
    bytes: &[u8],
    ch: char,
    box_w: u32,
    box_h: u32,
    y_offset: i32,
) -> Option<UiGlyph> {
    if box_w == 0 || box_h == 0 {
        return None;
    }
    let face = ttf_parser::Face::parse(bytes, 0).ok()?;
    let units = face.units_per_em();
    if units == 0 {
        return None;
    }
    let gid = face.glyph_index(ch)?;
    let em = 1.0 / f32::from(units);
    let mut flat = FlatBuilder(Outline::new(em));
    face.outline_glyph(gid, &mut flat)?;
    let segs = flat.0.finish();
    if segs.is_empty() {
        return None;
    }

    let (mut lo_x, mut hi_x) = (f32::INFINITY, f32::NEG_INFINITY);
    for s in &segs {
        lo_x = lo_x.min(s[0]).min(s[2]);
        hi_x = hi_x.max(s[0]).max(s[2]);
    }
    if !lo_x.is_finite() || !hi_x.is_finite() {
        return None;
    }

    let asc = (f32::from(face.ascender()) * em).clamp(0.65, 1.2);
    let desc = (f32::from(face.descender()) * em).clamp(-0.45, -0.05);
    let total_h = (asc - desc).max(0.8);
    let adv_em = (f32::from(face.glyph_hor_advance(gid).unwrap_or(units)) * em).max(0.45);
    let span_x = (hi_x - lo_x).max(0.0);
    let fit_w = adv_em.max(span_x);
    let px_scale = (box_h as f32 / total_h).min(box_w as f32 / fit_w);
    let ox = if span_x >= adv_em * 0.52 {
        (box_w as f32 - span_x * px_scale) * 0.5 - lo_x * px_scale
    } else {
        (box_w as f32 - adv_em * px_scale) * 0.5
    };
    let oy = (box_h as f32 - total_h * px_scale) * 0.5;

    let mut px_segs: Vec<[f32; 4]> = Vec::with_capacity(segs.len());
    for s in &segs {
        let x0 = ox + s[0] * px_scale;
        let y0 = oy + (asc - s[1]) * px_scale;
        let x1 = ox + s[2] * px_scale;
        let y1 = oy + (asc - s[3]) * px_scale;
        if (y1 - y0).abs() > 1e-6 {
            px_segs.push([x0, y0, x1, y1]);
        }
    }
    if px_segs.is_empty() {
        return None;
    }

    let w = box_w as usize;
    let h = box_h as usize;
    let mut alpha = vec![0u8; w * h];
    let mut row_cov = vec![0.0f32; w];
    let mut crossings: Vec<(f32, i32)> = Vec::with_capacity(32);
    let gamma = if box_h <= 14 { 0.72 } else { 0.85 };

    for py in 0..h {
        row_cov.fill(0.0);
        for sub in 0..4 {
            let sy = py as f32 + (sub as f32 + 0.5) * 0.25;
            crossings.clear();
            for s in &px_segs {
                let (x0, y0, x1, y1) = (s[0], s[1], s[2], s[3]);
                let dir = if y0 <= sy && y1 > sy {
                    1
                } else if y1 <= sy && y0 > sy {
                    -1
                } else {
                    continue;
                };
                let t = (sy - y0) / (y1 - y0);
                crossings.push((x0 + t * (x1 - x0), dir));
            }
            if crossings.len() < 2 {
                continue;
            }
            crossings.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let mut winding = 0i32;
            let mut span_start = 0.0f32;
            for &(xc, dir) in &crossings {
                let was_inside = winding != 0;
                winding += dir;
                let now_inside = winding != 0;
                if !was_inside && now_inside {
                    span_start = xc;
                } else if was_inside && !now_inside {
                    let xa = span_start.max(0.0);
                    let xb = xc.min(box_w as f32);
                    if xb > xa {
                        let px0 = (xa.floor() as usize).min(w - 1);
                        let px1 = ((xb - 1e-5).floor().max(0.0) as usize).min(w - 1);
                        for (px, slot) in row_cov.iter_mut().enumerate().take(px1 + 1).skip(px0) {
                            let c0 = xa.max(px as f32);
                            let c1 = xb.min((px + 1) as f32);
                            if c1 > c0 {
                                *slot += (c1 - c0) * 0.25;
                            }
                        }
                    }
                }
            }
        }
        let base = py * w;
        for px in 0..w {
            let cov = row_cov[px].clamp(0.0, 1.0);
            if cov > 0.0 {
                alpha[base + px] = (cov.powf(gamma) * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    Some(UiGlyph {
        width: box_w,
        height: box_h,
        y_offset,
        alpha,
    })
}

fn load_system_ui_font() -> Option<Vec<u8>> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(explicit) = std::env::var("ENTELECHY_UI_FONT") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            candidates.push(PathBuf::from(trimmed));
        }
    }
    #[cfg(target_os = "windows")]
    {
        let windir = std::env::var("WINDIR").unwrap_or_else(|_| "C:\\Windows".to_owned());
        let fonts = PathBuf::from(windir).join("Fonts");
        for name in [
            "msyh.ttc",
            "msyhl.ttc",
            "simhei.ttf",
            "simsun.ttc",
            "meiryo.ttc",
            "malgun.ttf",
            "seguisym.ttf",
        ] {
            candidates.push(fonts.join(name));
        }
    }
    #[cfg(target_os = "macos")]
    {
        for path in [
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/STHeiti Medium.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        ] {
            candidates.push(PathBuf::from(path));
        }
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        for path in [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansSC-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ] {
            candidates.push(PathBuf::from(path));
        }
    }

    for path in candidates {
        if let Ok(bytes) = std::fs::read(&path)
            && ttf_parser::Face::parse(&bytes, 0).is_ok()
        {
            return Some(bytes);
        }
    }
    None
}

/// Lazily loads a platform CJK/Unicode TrueType font and returns a cached
/// anti-aliased [`UiGlyph`] for `ch` sized for `cols` HUD cells (`1` or `2`)
/// at integer UI `scale`. Returns `None` when no system font is available or
/// `ch` has no outline.
pub fn rasterize_ui_glyph(ch: char, cols: usize, scale: u32) -> Option<UiGlyph> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    type GlyphCache = HashMap<(char, u8, u32), Option<UiGlyph>>;

    static FONT_BYTES: OnceLock<Option<Vec<u8>>> = OnceLock::new();
    static CACHE: OnceLock<Mutex<GlyphCache>> = OnceLock::new();

    let s = scale.clamp(1, 8);
    let col_key = if cols >= 2 { 2u8 } else { 1u8 };
    let key = (ch, col_key, s);
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some(hit) = guard.get(&key)
    {
        return hit.clone();
    }

    let bytes = FONT_BYTES.get_or_init(load_system_ui_font).as_deref()?;
    let (box_w, box_h, y_offset) = if col_key >= 2 {
        (11 * s, 10 * s, -(s as i32))
    } else {
        (6 * s, 9 * s, -(s as i32))
    };
    let glyph = rasterize_glyph_from_bytes(bytes, ch, box_w, box_h, y_offset);
    if let Ok(mut guard) = cache.lock() {
        if guard.len() >= 4096 {
            guard.clear();
        }
        guard.insert(key, glyph.clone());
    }
    glyph
}

/// Draws a face's glyphs into one run of segments, a glyph drawn once
/// however many characters or rows share it.
struct Drawer<'a> {
    face: &'a ttf_parser::Face<'a>,
    em: f32,
    /// Each glyph drawn: where its segments begin, how many, its box.
    drawn: std::collections::HashMap<u16, [u32; 6]>,
    segments: Vec<u32>,
    first: usize,
}

impl<'a> Drawer<'a> {
    fn new(face: &'a ttf_parser::Face<'a>) -> Self {
        Self {
            face,
            em: 1.0 / f32::from(face.units_per_em()),
            drawn: std::collections::HashMap::new(),
            segments: Vec::new(),
            first: 0,
        }
    }

    /// Glyph `id`'s row for `code`, in [`glyph_schema`]'s layout, its
    /// outline drawn if no row before drew it.
    fn row(&mut self, code: i32, id: ttf_parser::GlyphId) -> [u32; 8] {
        let advance = i32::from(self.face.glyph_hor_advance(id).unwrap_or(0));
        if let Some(&[at, count, lo_x, lo_y, hi_x, hi_y]) = self.drawn.get(&id.0) {
            return [
                code as u32,
                advance as u32,
                at,
                count,
                lo_x,
                lo_y,
                hi_x,
                hi_y,
            ];
        }
        let mut flat = FlatBuilder(Outline::new(self.em));
        self.face.outline_glyph(id, &mut flat);
        let segs = flat.0.finish();
        let (mut lo, mut hi) = ([0.0f32; 2], [0.0f32; 2]);
        if let Some(s) = segs.first() {
            lo = [s[0], s[1]];
            hi = lo;
        }
        for s in &segs {
            for (x, y) in [(s[0], s[1]), (s[2], s[3])] {
                lo = [lo[0].min(x), lo[1].min(y)];
                hi = [hi[0].max(x), hi[1].max(y)];
            }
            self.segments.extend(s.iter().map(|v| v.to_bits()));
        }
        let count = segs.len();
        let [lo_x, lo_y, hi_x, hi_y] = [lo[0], lo[1], hi[0], hi[1]].map(f32::to_bits);
        let row = [self.first as u32, count as u32, lo_x, lo_y, hi_x, hi_y];
        self.drawn.insert(id.0, row);
        self.first += count;
        [
            code as u32,
            advance as u32,
            row[0],
            row[1],
            row[2],
            row[3],
            row[4],
            row[5],
        ]
    }

    /// The three Fields: `rows` glyph rows of `glyphs`, the segments drawn
    /// (one of zeros when none), the face's measures.
    fn fields(self, glyphs: Vec<u32>, rows: usize) -> Result<Fields, String> {
        let face = self.face;
        let units = face.units_per_em();
        let em = self.em;
        let mut segments = self.segments;
        if segments.is_empty() {
            segments = vec![0; 4];
        }
        let metrics = [
            i32::from(units) as u32,
            (f32::from(face.ascender()) * em).to_bits(),
            (f32::from(face.descender()) * em).to_bits(),
            (f32::from(face.line_gap()) * em).to_bits(),
        ];
        let field = |schema: Schema, rows: usize, words: Vec<u32>| {
            FieldData::from_storage(schema, Domain::Rows(rows as u32), words)
                .map_err(|e| e.to_string())
        };
        Ok(Fields {
            glyphs: field(glyph_schema(), rows, glyphs)?,
            segments: field(segment_schema(), self.first.max(1), segments)?,
            metrics: field(metrics_schema(), 1, metrics.to_vec())?,
        })
    }
}

#[derive(Default)]
struct Recorder(Vec<Verb>);

impl ttf_parser::OutlineBuilder for Recorder {
    fn move_to(&mut self, x: f32, y: f32) {
        self.0.push(Verb::MoveTo(x, y));
    }

    fn line_to(&mut self, x: f32, y: f32) {
        self.0.push(Verb::LineTo(x, y));
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        self.0.push(Verb::QuadTo(x1, y1, x, y));
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        self.0.push(Verb::CurveTo(x1, y1, x2, y2, x, y));
    }

    fn close(&mut self) {
        self.0.push(Verb::Close);
    }
}

struct FlatBuilder(Outline);

impl ttf_parser::OutlineBuilder for FlatBuilder {
    fn move_to(&mut self, x: f32, y: f32) {
        self.0.move_to(x, y);
    }

    fn line_to(&mut self, x: f32, y: f32) {
        self.0.line_to(x, y);
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        self.0.quad_to(x1, y1, x, y);
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        self.0.curve_to(x1, y1, x2, y2, x, y);
    }

    fn close(&mut self) {
        self.0.close();
    }
}

/// A small TrueType font built from the format's tables, so tests read a
/// font without carrying one: 1000 units an em, a box for a missing
/// character, a space, `I`, `l`, and an `o` of two loops of quadratic
/// curves that dips just below the baseline.
pub mod sample {
    /// A point of a TrueType outline: x, y, and whether it is on the curve.
    type Point = (i16, i16, bool);

    /// A simple glyph from its contours, coordinates as deltas of `i16`.
    fn glyph(contours: &[&[Point]]) -> Vec<u8> {
        let points: Vec<Point> = contours.iter().flat_map(|c| c.iter().copied()).collect();
        if points.is_empty() {
            return Vec::new();
        }
        let mut out = (contours.len() as i16).to_be_bytes().to_vec();
        let lo = |f: fn(&Point) -> i16| points.iter().map(f).min().unwrap();
        let hi = |f: fn(&Point) -> i16| points.iter().map(f).max().unwrap();
        for bound in [lo(|p| p.0), lo(|p| p.1), hi(|p| p.0), hi(|p| p.1)] {
            out.extend(bound.to_be_bytes());
        }
        let mut end = 0u16;
        for contour in contours {
            end += contour.len() as u16;
            out.extend((end - 1).to_be_bytes());
        }
        out.extend(0u16.to_be_bytes()); // no instructions
        out.extend(points.iter().map(|p| u8::from(p.2)));
        for axis in [|p: &Point| p.0, |p: &Point| p.1] {
            let mut last = 0i16;
            for p in &points {
                out.extend((axis(p) - last).to_be_bytes());
                last = axis(p);
            }
        }
        out
    }

    /// The font.
    pub fn latin() -> Vec<u8> {
        let bar = |x0: i16, x1: i16, top: i16| {
            glyph(&[&[
                (x0, 0, true),
                (x0, top, true),
                (x1, top, true),
                (x1, 0, true),
            ]])
        };
        // A loop about (300, 260): on the curve at its extremes, the
        // corners of its box between.
        let ring = |r: i16| -> Vec<Point> {
            let (x, y) = (300, 260);
            vec![
                (x + r, y, true),
                (x + r, y + r, false),
                (x, y + r, true),
                (x - r, y + r, false),
                (x - r, y, true),
                (x - r, y - r, false),
                (x, y - r, true),
                (x + r, y - r, false),
            ]
        };
        let mut inner = ring(170);
        inner.reverse();
        // (advance, outline), in glyph order.
        let glyphs = [
            (500u16, bar(100, 400, 700)),
            (260, Vec::new()),
            (300, bar(100, 200, 714)),
            (290, bar(100, 190, 760)),
            (600, glyph(&[&ring(270), &inner])),
        ];
        let cmap_groups: [(u32, u32); 4] = [
            (' ' as u32, 1),
            ('I' as u32, 2),
            ('l' as u32, 3),
            ('o' as u32, 4),
        ];

        let be16 = |v: u16| v.to_be_bytes();
        let mut glyf = Vec::new();
        let mut loca = Vec::new();
        let mut hmtx = Vec::new();
        for (advance, outline) in &glyphs {
            loca.extend((glyf.len() as u32).to_be_bytes());
            glyf.extend(outline);
            while !glyf.len().is_multiple_of(4) {
                glyf.push(0);
            }
            hmtx.extend(be16(*advance));
            hmtx.extend(0i16.to_be_bytes());
        }
        loca.extend((glyf.len() as u32).to_be_bytes());
        let count = glyphs.len() as u16;

        let mut head = Vec::new();
        head.extend(0x0001_0000u32.to_be_bytes()); // version 1.0
        head.extend(0x0001_0000u32.to_be_bytes()); // revision
        head.extend(0u32.to_be_bytes()); // checksum adjustment
        head.extend(0x5F0F_3CF5u32.to_be_bytes()); // magic
        head.extend(be16(0)); // flags
        head.extend(be16(1000)); // units an em
        head.extend([0; 16]); // created, modified
        for bound in [0i16, -10, 570, 760] {
            head.extend(bound.to_be_bytes());
        }
        head.extend(be16(0)); // style
        head.extend(be16(8)); // smallest readable size
        head.extend(2i16.to_be_bytes()); // direction
        head.extend(1i16.to_be_bytes()); // long offsets in `loca`
        head.extend(0i16.to_be_bytes()); // glyph data format

        let mut hhea = Vec::new();
        hhea.extend(0x0001_0000u32.to_be_bytes());
        for v in [800i16, -200, 90] {
            hhea.extend(v.to_be_bytes()); // ascent, descent, gap
        }
        hhea.extend(be16(600)); // widest advance
        hhea.extend([0; 22]); // bearings, extent, caret, reserved, format
        hhea.extend(be16(count)); // advances in `hmtx`

        let mut maxp = 0x0000_5000u32.to_be_bytes().to_vec();
        maxp.extend(be16(count));

        // One subtable, Windows full Unicode, format 12: ranges of codes.
        let mut cmap = Vec::new();
        cmap.extend(be16(0));
        cmap.extend(be16(1));
        cmap.extend(be16(3));
        cmap.extend(be16(10));
        cmap.extend(12u32.to_be_bytes());
        cmap.extend(be16(12));
        cmap.extend(be16(0));
        cmap.extend((16 + 12 * cmap_groups.len() as u32).to_be_bytes());
        cmap.extend(0u32.to_be_bytes()); // language
        cmap.extend((cmap_groups.len() as u32).to_be_bytes());
        for (code, id) in cmap_groups {
            for v in [code, code, id] {
                cmap.extend(v.to_be_bytes());
            }
        }

        // The table directory, sorted by tag, then the tables.
        let tables: [(&[u8; 4], Vec<u8>); 7] = [
            (b"cmap", cmap),
            (b"glyf", glyf),
            (b"head", head),
            (b"hhea", hhea),
            (b"hmtx", hmtx),
            (b"loca", loca),
            (b"maxp", maxp),
        ];
        let mut font = 0x0001_0000u32.to_be_bytes().to_vec();
        for v in [7u16, 64, 2, 48] {
            font.extend(be16(v)); // tables, search range, selector, shift
        }
        let mut offset = 12 + 16 * tables.len();
        for (tag, table) in &tables {
            font.extend(*tag);
            font.extend(0u32.to_be_bytes()); // checksum
            font.extend((offset as u32).to_be_bytes());
            font.extend((table.len() as u32).to_be_bytes());
            offset += table.len().div_ceil(4) * 4;
        }
        for (_, table) in &tables {
            font.extend(table);
            while !font.len().is_multiple_of(4) {
                font.push(0);
            }
        }
        font
    }
}

#[cfg(test)]
mod tests {
    use super::sample::latin;
    use super::*;

    fn words(data: &FieldData) -> Vec<u32> {
        data.storage().to_vec()
    }

    #[test]
    fn the_glyphs_asked_for_are_in_order_of_code_after_the_missing_one() {
        let (fields, imported) = read(&latin(), Some("oIl o")).unwrap();
        assert_eq!(imported.glyphs, 4);
        let glyphs = words(&fields.glyphs);
        let codes: Vec<i32> = glyphs.chunks(8).map(|g| g[0] as i32).collect();
        assert_eq!(
            codes,
            vec![-1, ' ' as i32, 'I' as i32, 'l' as i32, 'o' as i32]
        );
        // A space has an advance and no outline.
        let space = &glyphs[8..16];
        assert!(space[1] as i32 > 0);
        assert_eq!(space[3], 0);
    }

    #[test]
    fn an_outline_is_closed_and_within_its_box() {
        let (fields, _) = read(&latin(), Some("o")).unwrap();
        let glyphs = words(&fields.glyphs);
        let o = &glyphs[8..16];
        let (first, count) = (o[2] as usize, o[3] as usize);
        let lo = [f32::from_bits(o[4]), f32::from_bits(o[5])];
        let hi = [f32::from_bits(o[6]), f32::from_bits(o[7])];
        let segments: Vec<f32> = words(&fields.segments)
            .into_iter()
            .map(f32::from_bits)
            .collect();
        let mine = &segments[first * 4..(first + count) * 4];
        // An `o` is two closed loops: every end is some segment's start.
        for s in mine.chunks(4) {
            assert!(mine.chunks(4).any(|t| t[0] == s[2] && t[1] == s[3]));
            for v in [s[0], s[2]] {
                assert!(v >= lo[0] && v <= hi[0]);
            }
        }
        // It sits on the baseline and rises about half an em.
        assert!(lo[1] < 0.0 && lo[1] > -0.03);
        assert!(hi[1] > 0.5 && hi[1] < 0.6);
    }

    #[test]
    fn a_character_the_font_lacks_is_named() {
        let (_, imported) = read(&latin(), Some("o中")).unwrap();
        assert_eq!(imported.missing, vec!['中']);
        assert_eq!(imported.glyphs, 1);
    }

    #[test]
    fn what_is_not_a_font_is_refused() {
        assert!(read(b"not a font", None).is_err());
    }

    #[test]
    fn a_font_node_has_a_row_for_each_code_asked_in_order() {
        let fields = glyphs_of(&latin(), &['o' as i32, 0x4E2D, 'I' as i32, 'o' as i32]).unwrap();
        let glyphs = words(&fields.glyphs);
        let codes: Vec<i32> = glyphs.chunks(8).map(|g| g[0] as i32).collect();
        assert_eq!(codes, vec!['o' as i32, -1, 'I' as i32, 'o' as i32]);
        // The second `o` shares the first's segments; the missing row has none.
        assert_eq!(glyphs[2..4], glyphs[26..28]);
        assert_eq!(glyphs[11], 0);
        let empty = glyphs_of(&latin(), &[]).unwrap();
        assert_eq!(words(&empty.glyphs)[0] as i32, -1);
        assert_eq!(empty.glyphs.storage().len(), 8);
    }

    #[test]
    fn ui_glyph_rasterizer_produces_nonempty_antialiased_coverage() {
        let g = rasterize_glyph_from_bytes(&latin(), 'o', 12, 18, -2)
            .expect("bundled latin font rasterizes 'o'");
        assert_eq!(g.width, 12);
        assert_eq!(g.height, 18);
        assert_eq!(g.alpha.len(), 12 * 18);
        let lit = g.alpha.iter().filter(|&&a| a > 32).count();
        assert!(lit > 20, "expected crisp filled ring pixels, got {lit}");
        // Interior hole of 'o' should stay mostly empty at center pixel.
        let center = g.alpha[(g.height as usize / 2) * g.width as usize + (g.width as usize / 2)];
        assert!(center < 128, "expected hole in 'o', center alpha={center}");
    }
}
