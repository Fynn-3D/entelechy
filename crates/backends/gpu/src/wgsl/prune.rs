//! A shader without the functions its entry point never reaches.
//!
//! Every shader carries the prelude's helpers, used or not; a device's
//! compiler reads, checks and keeps all of them, and a device keeps its
//! reading for as long as the pipeline lives. What the entry point does
//! not reach, directly or through what it calls, goes before the source
//! is given to the device.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// Fast non-cryptographic FNV-1a hasher for WGSL function-name lookup.
#[derive(Default)]
struct FnvHasher(u64);

impl Hasher for FnvHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = if self.0 == 0 {
            0xcbf2_9ce4_8422_2325
        } else {
            self.0
        };
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        self.0 = h;
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

type FastMap<'a> = HashMap<&'a str, usize, BuildHasherDefault<FnvHasher>>;

/// A top-level byte span of a WGSL source: either a function (together with
/// its immediately preceding comments and attributes) or a contiguous run of
/// non-function lines.
struct Item<'a> {
    start: usize,
    end: usize,
    function: Option<&'a str>,
    entry: bool,
}

/// `source` with only the functions its entry points reach. Every item
/// that is not a function (bindings, structs, aliases) stays, and so
/// does every comment line not right above a function that goes.
pub fn pruned(source: &str) -> String {
    if source.is_empty() {
        return String::new();
    }
    let items = items(source);
    let mut defined: FastMap<'_> =
        HashMap::with_capacity_and_hasher(items.len(), BuildHasherDefault::default());
    let mut first_ascii = 0u128;
    let mut len_mask = 0u64;
    let mut has_long = false;
    let mut has_non_ascii_fn = false;

    for (at, item) in items.iter().enumerate() {
        if let Some(name) = item.function {
            defined.insert(name, at);
            if let Some(&first) = name.as_bytes().first() {
                if first < 128 {
                    first_ascii |= 1u128 << first;
                } else {
                    has_non_ascii_fn = true;
                }
            }
            if name.len() < 64 {
                len_mask |= 1u64 << name.len();
            } else {
                has_long = true;
            }
        }
    }

    let mut reached = vec![false; items.len()];
    let mut waiting: Vec<usize> = Vec::with_capacity(items.len());
    for (at, item) in items.iter().enumerate() {
        if item.function.is_none() || item.entry {
            reached[at] = true;
            waiting.push(at);
        }
    }

    let bytes = source.as_bytes();
    while let Some(at) = waiting.pop() {
        let item = &items[at];
        scan_callees(
            &source[item.start..item.end],
            &bytes[item.start..item.end],
            &defined,
            first_ascii,
            len_mask,
            has_long,
            has_non_ascii_fn,
            &mut reached,
            &mut waiting,
        );
    }

    let mut total_bytes = 0usize;
    for (at, item) in items.iter().enumerate() {
        if reached[at] {
            total_bytes += item.end - item.start;
        }
    }
    let has_cr = bytes.contains(&b'\r');
    let mut out = String::with_capacity(total_bytes + 1);
    if !has_cr {
        let mut run_start: Option<usize> = None;
        let mut run_end = 0usize;
        for (at, item) in items.iter().enumerate() {
            if reached[at] {
                match run_start {
                    Some(_) if run_end == item.start => run_end = item.end,
                    Some(start) => {
                        out.push_str(&source[start..run_end]);
                        run_start = Some(item.start);
                        run_end = item.end;
                    }
                    None => {
                        run_start = Some(item.start);
                        run_end = item.end;
                    }
                }
            }
        }
        if let Some(start) = run_start {
            out.push_str(&source[start..run_end]);
            if !out.ends_with('\n') {
                out.push('\n');
            }
        }
    } else {
        for (at, item) in items.iter().enumerate() {
            if reached[at] {
                for line in source[item.start..item.end].lines() {
                    out.push_str(line);
                    out.push('\n');
                }
            }
        }
    }
    out
}

/// Scans `chunk` for identifier tokens outside `//` line comments and marks any
/// referenced function in `defined` as reached.
#[allow(clippy::too_many_arguments)]
fn scan_callees(
    chunk: &str,
    bytes: &[u8],
    defined: &FastMap<'_>,
    first_ascii: u128,
    len_mask: u64,
    has_long: bool,
    has_non_ascii_fn: bool,
    reached: &mut [bool],
    waiting: &mut Vec<usize>,
) {
    let len = bytes.len();
    let mut i = 0usize;
    while i < len {
        let b = bytes[i];
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word_len = i - start;
            let len_ok = if word_len < 64 {
                (len_mask & (1u64 << word_len)) != 0
            } else {
                has_long
            };
            if (first_ascii & (1u128 << b)) != 0 && len_ok {
                let word = &chunk[start..i];
                if let Some(&callee) = defined.get(word)
                    && !reached[callee]
                {
                    reached[callee] = true;
                    waiting.push(callee);
                }
            }
            continue;
        }
        if b >= 0x80 && has_non_ascii_fn {
            let rest = &chunk[i..];
            let mut chars = rest.char_indices();
            if let Some((_, first)) = chars.next() {
                if first.is_alphabetic() {
                    let mut end = first.len_utf8();
                    for (off, ch) in chars {
                        if ch.is_alphanumeric() || ch == '_' {
                            end = off + ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    let word = &rest[..end];
                    if let Some(&callee) = defined.get(word)
                        && !reached[callee]
                    {
                        reached[callee] = true;
                        waiting.push(callee);
                    }
                    i += end;
                    continue;
                }
                i += first.len_utf8();
                continue;
            }
        }
        i += 1;
    }
}

/// The source's top-level items, in order: each function with the comment and
/// attribute lines right above it, and merged runs of every other line.
fn items(source: &str) -> Vec<Item<'_>> {
    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut items: Vec<Item<'_>> = Vec::with_capacity((len / 96).max(8));
    let mut lead_start: Option<usize> = None;
    let mut lead_entry = false;
    let mut pos = 0usize;

    let push_non_fn = |items: &mut Vec<Item<'_>>, start: usize, end: usize| {
        if let Some(last) = items.last_mut()
            && last.function.is_none()
            && last.end == start
        {
            last.end = end;
        } else {
            items.push(Item {
                start,
                end,
                function: None,
                entry: false,
            });
        }
    };

    while pos < len {
        let line_start = pos;
        let line_end_excl = match bytes[pos..].iter().position(|&b| b == b'\n') {
            Some(rel) => pos + rel,
            None => len,
        };
        let next_pos = if line_end_excl < len {
            line_end_excl + 1
        } else {
            len
        };
        let content_end = if line_end_excl > line_start && bytes[line_end_excl - 1] == b'\r' {
            line_end_excl - 1
        } else {
            line_end_excl
        };
        let line_bytes = &bytes[line_start..content_end];

        let at_top = !line_bytes.first().is_some_and(|b| b.is_ascii_whitespace());
        if at_top
            && (line_bytes.starts_with(b"//") || line_bytes.starts_with(b"@"))
            && !line_bytes.starts_with(b"@group")
        {
            if lead_start.is_none() {
                lead_start = Some(line_start);
            }
            if line_bytes.starts_with(b"@") {
                lead_entry = true;
            }
            pos = next_pos;
            continue;
        }
        if at_top && line_bytes.starts_with(b"fn ") {
            let name_rest = &source[line_start + 3..content_end];
            let name_len = name_rest
                .bytes()
                .position(|b| !(b.is_ascii_alphanumeric() || b == b'_'))
                .unwrap_or(name_rest.len());
            let name = &name_rest[..name_len];
            let item_start = lead_start.take().unwrap_or(line_start);
            let entry = std::mem::take(&mut lead_entry);

            let (mut depth, mut opened) = scan_line_braces(line_bytes);
            pos = next_pos;
            while !(opened && depth <= 0) && pos < len {
                let sub_start = pos;
                let sub_end_excl = match bytes[pos..].iter().position(|&b| b == b'\n') {
                    Some(rel) => pos + rel,
                    None => len,
                };
                pos = if sub_end_excl < len {
                    sub_end_excl + 1
                } else {
                    len
                };
                let sub_content_end =
                    if sub_end_excl > sub_start && bytes[sub_end_excl - 1] == b'\r' {
                        sub_end_excl - 1
                    } else {
                        sub_end_excl
                    };
                let (d, o) = scan_line_braces(&bytes[sub_start..sub_content_end]);
                depth += d;
                opened |= o;
            }
            items.push(Item {
                start: item_start,
                end: pos,
                function: Some(name),
                entry,
            });
            continue;
        }
        let span_start = lead_start.take().unwrap_or(line_start);
        lead_entry = false;
        push_non_fn(&mut items, span_start, next_pos);
        pos = next_pos;
    }
    if let Some(start) = lead_start {
        push_non_fn(&mut items, start, len);
    }
    items
}

/// Counts net `{` minus `}` and whether any `{` appeared before a `//` comment.
#[inline]
fn scan_line_braces(line: &[u8]) -> (i64, bool) {
    let mut depth = 0i64;
    let mut opened = false;
    let mut i = 0;
    let len = line.len();
    while i < len {
        match line[i] {
            b'/' if i + 1 < len && line[i + 1] == b'/' => break,
            b'{' => {
                depth += 1;
                opened = true;
            }
            b'}' => depth -= 1,
            _ => {}
        }
        i += 1;
    }
    (depth, opened)
}

#[cfg(test)]
mod tests {
    use super::pruned;

    const SOURCE: &str = "@group(0) @binding(0) var<uniform> ctx: array<vec4<f32>, 4>;
struct Pair { a: f32, b: f32 }
// Used through `twice`.
fn half(x: f32) -> f32 {
    return x * 0.5;
}
fn twice(x: f32) -> f32 { return half(x) * 4.0; }
// Never called.
fn unused(x: f32) -> f32 {
    if (x > 0.0) { return x; }
    return twice(x); // calls back, but nothing reaches it
}
fn fail(code: u32) {}
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = Pair(twice(ctx[0].x), 1.0);
}
";

    #[test]
    fn what_the_entry_point_reaches_stays_and_the_rest_goes() {
        let out = pruned(SOURCE);
        assert!(
            out.contains("fn half(") && out.contains("fn twice("),
            "{out}"
        );
        assert!(out.contains("// Used through `twice`."), "{out}");
        assert!(
            !out.contains("fn unused(") && !out.contains("// Never called."),
            "{out}"
        );
        assert!(
            !out.contains("fn fail("),
            "a one-line function nothing calls goes: {out}"
        );
        assert!(
            out.contains("@compute @workgroup_size(8, 8, 1)\nfn main("),
            "{out}"
        );
        assert!(
            out.contains("struct Pair") && out.contains("@group(0) @binding(0)"),
            "{out}"
        );
        assert!(
            out.trim_end().ends_with('}'),
            "the entry point is whole: {out}"
        );
    }

    #[test]
    fn a_source_whose_functions_are_all_reached_is_unchanged() {
        let source = "fn a() -> f32 { return 1.0; }\n@compute @workgroup_size(1)\nfn main() {\n    let x = a();\n}\n";
        assert_eq!(pruned(source), source);
    }

    #[test]
    fn pruned_handles_empty_crlf_missing_newline_and_comments_identically() {
        assert_eq!(pruned(""), "");
        let no_nl = "fn dead() -> f32 { return 0.0; }\nfn live() -> f32 { return 1.0; }\n@compute @workgroup_size(1)\nfn main() { let _ = live(); }";
        assert_eq!(
            pruned(no_nl),
            "fn live() -> f32 { return 1.0; }\n@compute @workgroup_size(1)\nfn main() { let _ = live(); }\n"
        );
        let crlf = SOURCE.replace('\n', "\r\n");
        assert_eq!(pruned(&crlf), pruned(SOURCE));
        // Comment mentioning a dropped function must not keep it alive.
        let commented = "fn ghost() -> f32 { return 1.0; }\n@compute @workgroup_size(1)\nfn main() {\n    // ghost() is commented out\n}\n";
        assert!(!pruned(commented).contains("fn ghost"));
    }
}
