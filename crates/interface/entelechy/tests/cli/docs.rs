//! Automated documentation guards:
//! - Architectural bibles (`ARCHITECTURE-PLAN.md`, `CORE-ARCHITECTURE.md`) stay verbatim.
//! - Relative Markdown links and `#anchor` heading references resolve across the repository.
//! - `<!-- rendered: mcp -->` in `docs/USAGE.md` matches the converged MCP tool surface
//!   (`ENTELECHY_BLESS=1` refreshes it), and every `<!-- rendered: ... -->` marker has a known owner.
//! - `entelechy <command> [--flag ...]` shell examples in `README.md` and `docs/USAGE.md`
//!   match `entelechy::commands` via `Command::check`.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn read_lf(path: &Path) -> String {
    std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .replace("\r\n", "\n")
}

#[test]
fn architecture_bibles_are_unchanged() {
    const BIBLES: [(&str, &str); 2] = [
        (
            "ARCHITECTURE-PLAN.md",
            "ebf3bf7ce0705341576e2b109e582f7167b4d2833550742183f5fba3992197e3",
        ),
        (
            "CORE-ARCHITECTURE.md",
            "37eb22c020b421d8f63f5559d8b01082bb1ab51fd0e72f549712704331a1a7af",
        ),
    ];
    let root = repo_root();
    for (file, expected) in BIBLES {
        let content = read_lf(&root.join(file));
        let digest =
            entelechy_session::pq::encode_hex(&entelechy_session::pq::sha256(content.as_bytes()));
        assert_eq!(
            digest, expected,
            "`{file}` is an architectural bible and must remain verbatim unless the owner explicitly authorizes editing it (see AGENTS.md)"
        );
    }
}

fn collect_markdown_files(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(entries) = std::fs::read_dir(root) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() && p.extension().is_some_and(|e| e == "md") {
                out.push(p);
            }
        }
    }
    for sub in ["docs", "examples", "packages", "bridges"] {
        collect_markdown_recursive(&root.join(sub), &mut out);
    }
    out.sort();
    out
}

fn collect_markdown_recursive(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if !matches!(name, "target" | ".git" | "node_modules") {
                collect_markdown_recursive(&p, out);
            }
        } else if p.extension().is_some_and(|e| e == "md") {
            out.push(p);
        }
    }
}

/// Strips fenced code blocks and inline backtick spans while keeping line structure.
fn strip_code_regions(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_fence: Option<char> = None;
    for line in text.lines() {
        let trimmed = line.trim_start();
        if let Some(ch) = in_fence {
            if (ch == '`' && trimmed.starts_with("```"))
                || (ch == '~' && trimmed.starts_with("~~~"))
            {
                in_fence = None;
            }
            out.push('\n');
            continue;
        }
        if trimmed.starts_with("```") {
            in_fence = Some('`');
            out.push('\n');
            continue;
        }
        if trimmed.starts_with("~~~") {
            in_fence = Some('~');
            out.push('\n');
            continue;
        }
        // Strip inline `code` spans on this line.
        let bytes = line.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'`' {
                let start = i;
                while i < bytes.len() && bytes[i] == b'`' {
                    i += 1;
                }
                let ticks = i - start;
                let mut found_end = None;
                let mut j = i;
                while j < bytes.len() {
                    if bytes[j] == b'`' {
                        let c_start = j;
                        while j < bytes.len() && bytes[j] == b'`' {
                            j += 1;
                        }
                        if j - c_start == ticks {
                            found_end = Some(j);
                            break;
                        }
                    } else {
                        j += 1;
                    }
                }
                if let Some(end) = found_end {
                    i = end;
                } else {
                    out.push_str(&line[start..i]);
                }
            } else {
                let ch = line[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
            }
        }
        out.push('\n');
    }
    out
}

/// Extracts `(line_no, raw_target)` for `[label](target)` and `![alt](target)` links.
fn extract_links(text: &str) -> Vec<(usize, String)> {
    let clean = strip_code_regions(text);
    let mut links = Vec::new();
    for (idx, line) in clean.lines().enumerate() {
        let bytes = line.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b']' && i + 1 < bytes.len() && bytes[i + 1] == b'(' {
                // Parse target until matching `)`, allowing balanced `(...)`.
                let start = i + 2;
                let mut j = start;
                let mut depth = 1usize;
                while j < bytes.len() && depth > 0 {
                    match bytes[j] {
                        b'(' => depth += 1,
                        b')' => depth -= 1,
                        _ => {}
                    }
                    if depth > 0 {
                        j += 1;
                    }
                }
                if depth == 0 {
                    let raw = line[start..j].trim();
                    let target = raw
                        .split_whitespace()
                        .next()
                        .unwrap_or("")
                        .trim_matches(|c| c == '<' || c == '>');
                    if !target.is_empty() {
                        links.push((idx + 1, target.to_owned()));
                    }
                    i = j + 1;
                    continue;
                }
            }
            i += 1;
        }
    }
    links
}

fn strip_markdown_link_targets(heading: &str) -> String {
    let mut out = String::with_capacity(heading.len());
    let mut rest = heading;
    while let Some(open) = rest.find('[') {
        out.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        if let Some(close) = after.find("](") {
            let label = &after[..close];
            let tail = &after[close + 2..];
            if let Some(end) = tail.find(')') {
                out.push_str(label);
                rest = &tail[end + 1..];
                continue;
            }
        }
        out.push('[');
        rest = after;
    }
    out.push_str(rest);
    out
}

fn github_heading_slugs(path: &Path) -> HashSet<String> {
    let text = read_lf(path);
    let mut slugs = HashSet::new();
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut in_fence: Option<char> = None;
    for line in text.lines() {
        let trimmed = line.trim_start();
        if let Some(ch) = in_fence {
            if (ch == '`' && trimmed.starts_with("```"))
                || (ch == '~' && trimmed.starts_with("~~~"))
            {
                in_fence = None;
            }
            continue;
        }
        if trimmed.starts_with("```") {
            in_fence = Some('`');
            continue;
        }
        if trimmed.starts_with("~~~") {
            in_fence = Some('~');
            continue;
        }
        let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
        if (1..=6).contains(&hashes) && trimmed.as_bytes().get(hashes) == Some(&b' ') {
            let heading = trimmed[hashes + 1..].trim().trim_end_matches('#').trim();
            let plain = strip_markdown_link_targets(heading)
                .to_lowercase()
                .replace('`', "");
            let mut slug = String::with_capacity(plain.len());
            for ch in plain.chars() {
                if ch.is_alphanumeric() || ch == '-' || ch == '_' {
                    slug.push(ch);
                } else if ch == ' ' {
                    slug.push('-');
                }
            }
            let n = counts.entry(slug.clone()).or_insert(0);
            if *n == 0 {
                slugs.insert(slug);
            } else {
                slugs.insert(format!("{slug}-{n}"));
            }
            *n += 1;
        }
    }
    slugs
}

#[test]
fn every_relative_markdown_link_and_heading_anchor_resolves() {
    let root = repo_root();
    let files = collect_markdown_files(&root);
    assert!(
        files.len() >= 10,
        "expected repository markdown files, found {}",
        files.len()
    );
    let mut slug_cache: BTreeMap<PathBuf, HashSet<String>> = BTreeMap::new();
    let mut broken = Vec::new();
    for file in &files {
        let rel = file.strip_prefix(&root).unwrap_or(file);
        let dir = file.parent().unwrap_or(&root);
        let text = read_lf(file);
        for (line_no, target) in extract_links(&text) {
            if target.starts_with("http://")
                || target.starts_with("https://")
                || target.starts_with("mailto:")
                || target.starts_with("data:")
            {
                continue;
            }
            let (path_part, anchor) = match target.split_once('#') {
                Some((p, a)) => (p, Some(a)),
                None => (target.as_str(), None),
            };
            let resolved = if path_part.is_empty() {
                file.clone()
            } else {
                dir.join(path_part)
            };
            if !resolved.exists() {
                broken.push(format!(
                    "{}:{line_no} -> `{target}` (missing path)",
                    rel.display()
                ));
                continue;
            }
            if let Some(anchor) = anchor
                && !anchor.is_empty()
                && resolved.extension().is_some_and(|e| e == "md")
            {
                let canon = std::fs::canonicalize(&resolved).unwrap_or(resolved);
                let slugs = slug_cache
                    .entry(canon.clone())
                    .or_insert_with(|| github_heading_slugs(&canon));
                if !slugs.contains(anchor) {
                    broken.push(format!(
                        "{}:{line_no} -> `{target}` (missing heading anchor `#{anchor}`)",
                        rel.display()
                    ));
                }
            }
        }
    }
    assert!(
        broken.is_empty(),
        "broken Markdown links/anchors found:\n{}",
        broken.join("\n")
    );
}

#[test]
fn mcp_tools_region_matches_converged_surface_and_rendered_markers_are_known() {
    let root = repo_root();
    let mut files = vec![root.join("README.md")];
    for entry in std::fs::read_dir(root.join("docs")).unwrap().flatten() {
        let p = entry.path();
        if p.extension().is_some_and(|e| e == "md") {
            files.push(p);
        }
    }
    files.sort();

    let bless = std::env::var_os("ENTELECHY_BLESS").is_some();
    let mcp_table = entelechy::mcp::tools_table();
    let mut saw_mcp = false;
    let mut problems = Vec::new();

    for path in files {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let text = read_lf(&path);
        let mut out = String::new();
        let mut rest = text.as_str();
        while let Some(at) = rest.find("<!-- rendered: ") {
            let open_end = at + rest[at..].find("-->").expect("rendered marker closes") + 3;
            let what = rest[at + 15..open_end - 3].trim().to_owned();
            let body_start = open_end + 1;
            let close = body_start
                + rest[body_start..]
                    .find("<!-- end -->")
                    .unwrap_or_else(|| panic!("{name}: `{what}` has no `<!-- end -->`"));
            out.push_str(&rest[..body_start]);
            match what.as_str() {
                "mcp" => {
                    saw_mcp = true;
                    if rest[body_start..close] != mcp_table {
                        problems.push(format!("{name}: `mcp` is not its rendering"));
                    }
                    out.push_str(&mcp_table);
                }
                "wire" | "reference" => {
                    out.push_str(&rest[body_start..close]);
                }
                other => {
                    problems.push(format!("{name}: unknown rendered marker `{other}`"));
                    out.push_str(&rest[body_start..close]);
                }
            }
            rest = &rest[close..];
        }
        out.push_str(rest);
        if bless && out != text {
            std::fs::write(&path, out).unwrap();
        }
    }

    assert!(
        saw_mcp,
        "expected a `<!-- rendered: mcp -->` region in docs/USAGE.md"
    );
    if !bless {
        assert!(
            problems.is_empty(),
            "{}\nwrite the region again with ENTELECHY_BLESS=1 cargo test -p entelechy --test cli docs::",
            problems.join("\n")
        );
    }
}

/// Splits a shell command line into tokens, respecting single/double quotes
/// and stopping at an unquoted `#` comment.
fn split_shell_words(line: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            } else if q == '"' && ch == '\\' {
                if let Some(next) = chars.next() {
                    cur.push(next);
                }
            } else {
                cur.push(ch);
            }
            continue;
        }
        match ch {
            '\'' | '"' => quote = Some(ch),
            '#' if cur.is_empty() => break,
            c if c.is_whitespace() => {
                if !cur.is_empty() {
                    words.push(std::mem::take(&mut cur));
                }
            }
            ';' => {
                if !cur.is_empty() {
                    words.push(std::mem::take(&mut cur));
                }
                words.push(";".to_owned());
            }
            '&' if chars.peek() == Some(&'&') => {
                chars.next();
                if !cur.is_empty() {
                    words.push(std::mem::take(&mut cur));
                }
                words.push("&&".to_owned());
            }
            other => cur.push(other),
        }
    }
    if !cur.is_empty() {
        words.push(cur);
    }
    words
}

fn extract_shell_commands(text: &str) -> Vec<(usize, Vec<String>)> {
    let mut out = Vec::new();
    let mut in_shell = false;
    let mut pending = String::new();
    let mut pending_line = 0usize;

    let flush = |pending: &mut String, line_no: usize, out: &mut Vec<(usize, Vec<String>)>| {
        if pending.trim().is_empty() {
            pending.clear();
            return;
        }
        let tokens = split_shell_words(pending);
        pending.clear();
        for segment in tokens.split(|t| t == "&&" || t == ";") {
            if !segment.is_empty() {
                out.push((line_no, segment.to_vec()));
            }
        }
    };

    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("```") {
            if in_shell {
                flush(&mut pending, pending_line, &mut out);
                in_shell = false;
            } else {
                let lang = rest.trim();
                in_shell = matches!(lang, "" | "sh" | "bash" | "shell" | "zsh");
            }
            continue;
        }
        if !in_shell {
            continue;
        }
        if pending.is_empty() {
            pending_line = idx + 1;
        }
        if let Some(before) = trimmed.strip_suffix('\\') {
            pending.push_str(before);
            pending.push(' ');
        } else {
            pending.push_str(trimmed);
            flush(&mut pending, pending_line, &mut out);
        }
    }
    flush(&mut pending, pending_line, &mut out);
    out
}

#[test]
fn cli_examples_in_docs_use_valid_commands_and_flags() {
    let root = repo_root();
    let mut checked = 0usize;
    let mut errors = Vec::new();
    for rel in ["README.md", "docs/USAGE.md"] {
        let text = read_lf(&root.join(rel));
        for (line_no, tokens) in extract_shell_commands(&text) {
            if tokens.first().map(String::as_str) != Some("entelechy") {
                continue;
            }
            let Some(subcmd) = tokens.get(1).map(String::as_str) else {
                continue;
            };
            if subcmd.starts_with('<') || subcmd.starts_with('-') {
                continue;
            }
            checked += 1;
            let Some(cmd) = entelechy::commands::command(subcmd) else {
                errors.push(format!(
                    "{rel}:{line_no}: unknown command `entelechy {subcmd}`"
                ));
                continue;
            };
            let rest: Vec<String> = tokens[2..].to_vec();
            if let Err(msg) = cmd.check(&rest) {
                errors.push(format!("{rel}:{line_no}: {msg}"));
            }
        }
    }
    assert!(
        checked >= 20,
        "expected at least 20 `entelechy` CLI examples across README.md and docs/USAGE.md, checked {checked}"
    );
    assert!(
        errors.is_empty(),
        "stale CLI examples in docs:\n{}",
        errors.join("\n")
    );
}
