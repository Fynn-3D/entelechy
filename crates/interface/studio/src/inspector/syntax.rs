//! Zero-allocation per-token syntax highlighter and display-column cursor
//! geometry for Entelechy `.ent`, `.esn`, and `.replay` documents.
//!
//! Shared identically by the live [`super::code_editor::CodeEditor`] and the
//! read-only X-Ray viewer ([`super::code_view`]) across all 4 Studio skins
//! (`soul`, `dark`, `anime`, `blender`).

use entelechy_stage::hud;

use crate::theme::ThemePalette;

/// Token classification for lightweight `.ent` / `.esn` / `.replay` highlighting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TokenKind {
    Plain,
    Keyword,
    Clause,
    TypeOrBuiltin,
    Number,
    StringLit,
    Attribute,
    Comment,
    Operator,
    Punct,
}

impl TokenKind {
    #[inline]
    pub(super) const fn color(self, pal: &ThemePalette) -> u32 {
        match self {
            Self::Plain => pal.ivory,
            Self::Keyword => pal.accent,
            Self::Clause => pal.secondary,
            Self::TypeOrBuiltin => pal.node_normal,
            Self::Number | Self::Attribute => pal.node_output,
            Self::StringLit => pal.ok,
            Self::Comment => pal.muted,
            Self::Operator => pal.accent,
            Self::Punct => pal.text,
        }
    }
}

/// Display-column width of one Unicode scalar matching `entelechy_stage::hud`.
#[inline]
pub(super) fn char_display_cols(ch: char) -> usize {
    if ch == '\t' {
        return 4;
    }
    if ch.is_ascii() {
        return 1;
    }
    let mut buf = [0u8; 4];
    hud::str_display_cols(ch.encode_utf8(&mut buf)).max(1)
}

/// Display-column width of the first `char_col` scalars in `line`.
pub(super) fn prefix_display_cols(line: &str, char_col: usize) -> usize {
    let mut cols = 0usize;
    for (i, ch) in line.chars().enumerate() {
        if i >= char_col {
            break;
        }
        cols += char_display_cols(ch);
    }
    cols
}

/// Converts a display-column coordinate (from pixel hit-testing) to the nearest
/// 0-based character index in `line` (wide-CJK & tab accurate).
pub(super) fn display_col_to_char_col(line: &str, target_cols: usize) -> usize {
    let mut acc = 0usize;
    for (i, ch) in line.chars().enumerate() {
        let w = char_display_cols(ch);
        if target_cols < acc + w.div_ceil(2) {
            return i;
        }
        acc += w;
    }
    line.chars().count()
}

/// Returns `true` when `ch` belongs to an identifier / word token.
#[inline]
pub(super) fn is_word_char(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

fn classify_ident(word: &str) -> TokenKind {
    match word {
        "kernel" | "node" | "fn" | "struct" | "enum" | "type" | "let" | "mut" | "const" | "if"
        | "else" | "for" | "while" | "loop" | "break" | "continue" | "return" | "match" | "in"
        | "use" | "scene" | "package" | "as" | "true" | "false" | "graph" => TokenKind::Keyword,
        "requires" | "input" | "param" | "output" | "domain" | "budget" | "compute" | "scan"
        | "scatter" | "prefix" | "group" | "merge" | "grad" | "stop_grad" | "expect" | "frame"
        | "window" | "time" | "dt" | "keys" | "pointer" | "click" | "drag" | "wheel"
        | "clipboard" | "audio" | "with" | "at" | "hold" | "press" | "release" => TokenKind::Clause,
        "Float" | "Double" | "Int" | "UInt" | "Bool" | "Image" | "Field" | "Grid" | "Rows"
        | "Volume" | "Vec2" | "Vec3" | "Vec4" | "DVec2" | "DVec3" | "DVec4" | "Mat2" | "Mat3"
        | "Mat4" | "DMat2" | "DMat3" | "DMat4" | "vec2" | "vec3" | "vec4" | "dvec2" | "dvec3"
        | "dvec4" | "mat2" | "mat3" | "mat4" | "dmat2" | "dmat3" | "dmat4" | "f32" | "f64"
        | "i32" | "u32" | "bool" | "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "atan2"
        | "abs" | "sign" | "min" | "max" | "clamp" | "mix" | "lerp" | "smoothstep" | "step"
        | "dot" | "cross" | "length" | "distance" | "normalize" | "reflect" | "refract"
        | "sqrt" | "pow" | "exp" | "log" | "floor" | "ceil" | "round" | "fract" | "mod"
        | "sample" | "read" | "write" | "coord" | "size" | "idx" | "count" => {
            TokenKind::TypeOrBuiltin
        }
        _ => TokenKind::Plain,
    }
}

/// Scans one source line into non-overlapping `(slice, TokenKind)` spans
/// without heap allocation, invoking `f` for each span in order.
pub(super) fn tokenize_line<'a>(line: &'a str, mut f: impl FnMut(&'a str, TokenKind)) {
    let bytes = line.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    // Leading `#` comments (capsule manifest / `.replay` notes).
    let trimmed_start = line.len() - line.trim_start().len();
    if trimmed_start < len && bytes[trimmed_start] == b'#' {
        if trimmed_start > 0 {
            f(&line[..trimmed_start], TokenKind::Plain);
        }
        f(&line[trimmed_start..], TokenKind::Comment);
        return;
    }

    while i < len {
        let b = bytes[i];
        // Whitespace span.
        if b == b' ' || b == b'\t' {
            let start = i;
            while i < len && (bytes[i] == b' ' || bytes[i] == b'\t') {
                i += 1;
            }
            f(&line[start..i], TokenKind::Plain);
            continue;
        }
        // `//` line comment.
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            f(&line[i..], TokenKind::Comment);
            return;
        }
        // Inline `/* ... */` block comment.
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            let start = i;
            i += 2;
            while i + 1 < len && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(len);
            f(&line[start..i], TokenKind::Comment);
            continue;
        }
        // String literal `"..."`.
        if b == b'"' {
            let start = i;
            i += 1;
            while i < len {
                if bytes[i] == b'\\' && i + 1 < len {
                    i += 2;
                    continue;
                }
                if bytes[i] == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            f(&line[start..i], TokenKind::StringLit);
            continue;
        }
        // `@attribute` annotation (`@range`, `@ui`, `@color`, ...).
        if b == b'@' {
            let start = i;
            i += 1;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            f(&line[start..i], TokenKind::Attribute);
            continue;
        }
        // Numeric literal (`123`, `0.5`, `1e-3`, `0xff`, `42u`).
        if b.is_ascii_digit() || (b == b'.' && i + 1 < len && bytes[i + 1].is_ascii_digit()) {
            let start = i;
            if b == b'0' && i + 1 < len && matches!(bytes[i + 1], b'x' | b'X' | b'b' | b'B') {
                i += 2;
                while i < len && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
                    i += 1;
                }
            } else {
                while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                    i += 1;
                }
                if i < len && bytes[i] == b'.' && !(i + 1 < len && bytes[i + 1] == b'.') {
                    i += 1;
                    while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                        i += 1;
                    }
                }
                if i < len && matches!(bytes[i], b'e' | b'E') {
                    let exp_start = i;
                    i += 1;
                    if i < len && matches!(bytes[i], b'+' | b'-') {
                        i += 1;
                    }
                    let digits_start = i;
                    while i < len && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    if i == digits_start {
                        i = exp_start;
                    }
                }
                if i < len && matches!(bytes[i], b'u' | b'i' | b'f') {
                    i += 1;
                }
            }
            f(&line[start..i], TokenKind::Number);
            continue;
        }
        // Identifier or keyword (ASCII fast path; UTF-8 non-ASCII passes through as Plain).
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &line[start..i];
            f(word, classify_ident(word));
            continue;
        }
        // Multi-char Entelechy / math operators.
        if i + 1 < len {
            let pair = &bytes[i..i + 2];
            if matches!(
                pair,
                b"<-" | b"<~" | b"->" | b".." | b"==" | b"!=" | b"<=" | b">=" | b"&&" | b"||"
            ) {
                let end = if pair == b".." && i + 2 < len && bytes[i + 2] == b'=' {
                    i + 3
                } else {
                    i + 2
                };
                f(&line[i..end], TokenKind::Operator);
                i = end;
                continue;
            }
        }
        // Single ASCII punctuation / operator.
        if b.is_ascii() {
            let kind = if matches!(
                b,
                b'=' | b'+'
                    | b'-'
                    | b'*'
                    | b'/'
                    | b'%'
                    | b'<'
                    | b'>'
                    | b'!'
                    | b'?'
                    | b'&'
                    | b'|'
                    | b'^'
            ) {
                TokenKind::Operator
            } else {
                TokenKind::Punct
            };
            f(&line[i..i + 1], kind);
            i += 1;
            continue;
        }
        // Non-ASCII UTF-8 scalar(s) (e.g. CJK identifiers/text).
        let start = i;
        let ch = line[i..].chars().next().unwrap_or(' ');
        i += ch.len_utf8();
        f(&line[start..i], TokenKind::Plain);
    }
}

/// Draws a single clipped span slice inside `[scroll_x_cols, scroll_x_cols + visible_cols)`
/// without `...` ellipsis artifacts, advancing `cur_col` accurately for tabs and wide CJK glyphs.
#[allow(clippy::too_many_arguments)]
fn draw_clipped_span(
    panel: &mut hud::Panel,
    span: &str,
    x: u32,
    y: u32,
    s: u32,
    char_w: u32,
    scroll_x_cols: usize,
    visible_cols: usize,
    cur_col: &mut usize,
    color: u32,
) {
    let view_end = scroll_x_cols.saturating_add(visible_cols);
    let mut seg_start_byte: Option<usize> = None;
    let mut seg_start_col = 0usize;
    let mut seg_cols = 0usize;

    for (bidx, ch) in span.char_indices() {
        let w = char_display_cols(ch);
        let c0 = *cur_col;
        let c1 = c0 + w;
        *cur_col = c1;

        if ch == '\t' {
            // Flush any pending non-tab run and skip tab whitespace.
            if let Some(sb) = seg_start_byte.take()
                && seg_cols > 0
            {
                let rx = x + (seg_start_col - scroll_x_cols) as u32 * char_w;
                hud::draw_text_argb(panel, &span[sb..bidx], rx, y, s, seg_cols, color);
            }
            seg_cols = 0;
            continue;
        }

        if c0 >= scroll_x_cols && c1 <= view_end {
            if seg_start_byte.is_none() {
                seg_start_byte = Some(bidx);
                seg_start_col = c0;
                seg_cols = w;
            } else {
                seg_cols += w;
            }
        } else if let Some(sb) = seg_start_byte.take() {
            if seg_cols > 0 {
                let rx = x + (seg_start_col - scroll_x_cols) as u32 * char_w;
                hud::draw_text_argb(panel, &span[sb..bidx], rx, y, s, seg_cols, color);
            }
            seg_cols = 0;
        }
    }
    if let Some(sb) = seg_start_byte
        && seg_cols > 0
    {
        let rx = x + (seg_start_col - scroll_x_cols) as u32 * char_w;
        hud::draw_text_argb(panel, &span[sb..], rx, y, s, seg_cols, color);
    }
}

/// Renders one source line with per-token Entelechy syntax highlighting,
/// clipped cleanly to `[scroll_x_cols, scroll_x_cols + visible_cols)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn draw_highlighted_line(
    panel: &mut hud::Panel,
    line: &str,
    x: u32,
    y: u32,
    s: u32,
    scroll_x_cols: usize,
    visible_cols: usize,
    pal: &ThemePalette,
    is_code: bool,
    force_color: Option<u32>,
) {
    if line.is_empty() || visible_cols == 0 {
        return;
    }
    let (cell_w, _) = hud::glyph_cell();
    let char_w = cell_w * s;
    let mut cur_col = 0usize;
    let view_end = scroll_x_cols.saturating_add(visible_cols);

    if !is_code || force_color.is_some() {
        let col = force_color.unwrap_or(pal.text);
        draw_clipped_span(
            panel,
            line,
            x,
            y,
            s,
            char_w,
            scroll_x_cols,
            visible_cols,
            &mut cur_col,
            col,
        );
        return;
    }

    tokenize_line(line, |tok, kind| {
        if cur_col >= view_end {
            return;
        }
        draw_clipped_span(
            panel,
            tok,
            x,
            y,
            s,
            char_w,
            scroll_x_cols,
            visible_cols,
            &mut cur_col,
            kind.color(pal),
        );
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenizes_entelechy_kernel_and_scene_lines_accurately() {
        let mut kinds = Vec::new();
        tokenize_line(
            "param gain: Float = 1.25; @range(0.0, 2.0) // boost",
            |s, k| {
                if !s.trim().is_empty() {
                    kinds.push((s, k));
                }
            },
        );
        assert_eq!(kinds[0], ("param", TokenKind::Clause));
        assert_eq!(kinds[1], ("gain", TokenKind::Plain));
        assert_eq!(kinds[3], ("Float", TokenKind::TypeOrBuiltin));
        assert_eq!(kinds[5], ("1.25", TokenKind::Number));
        assert_eq!(kinds[7], ("@range", TokenKind::Attribute));
        assert_eq!(kinds.last(), Some(&("// boost", TokenKind::Comment)));
    }

    #[test]
    fn tokenizes_strings_operators_and_cjk_display_columns() {
        let mut toks = Vec::new();
        tokenize_line("output img <- paint.out; // 颜色 \"ok\"", |s, k| {
            if !s.trim().is_empty() {
                toks.push((s, k));
            }
        });
        assert!(toks.contains(&("output", TokenKind::Clause)));
        assert!(toks.contains(&("<-", TokenKind::Operator)));
        assert!(toks.contains(&("// 颜色 \"ok\"", TokenKind::Comment)));

        let line = "a中b";
        assert_eq!(prefix_display_cols(line, 0), 0);
        assert_eq!(prefix_display_cols(line, 1), 1);
        assert_eq!(prefix_display_cols(line, 2), 3);
        assert_eq!(prefix_display_cols(line, 3), 4);
        assert_eq!(display_col_to_char_col(line, 0), 0);
        assert_eq!(display_col_to_char_col(line, 1), 1);
        assert_eq!(display_col_to_char_col(line, 3), 2);
    }
}
