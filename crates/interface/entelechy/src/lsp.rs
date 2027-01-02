//! Native Language Server Protocol (`entelechy lsp`) over stdio.
//!
//! Speaks LSP 3.17 (`Content-Length`-framed JSON-RPC 2.0) directly over
//! Entelechy's own frontend and incremental checker (`entelechy-language`,
//! `entelechy-compiler`, `entelechy-session`) with zero extra dependencies:
//! - Live multi-file diagnostics (`textDocument/publishDiagnostics`) over
//!   in-memory unsaved editor overlays (`Kept` store)
//! - Quick-fix code actions (`textDocument/codeAction`) for missing `use` items
//! - Rich hover (`textDocument/hover`) for Kernels, functions, structs, type
//!   aliases, nodes, builtins (`entelechy help`), and `///` doc comments
//! - Go-to-definition (`textDocument/definition`) across `.esn`, `.ent`, `use`
//!   files, and `.entpkg` packages (including `pkg::name` qualified references)
//! - Hierarchical document symbols (`textDocument/documentSymbol`)
//! - Context-aware completion (`textDocument/completion`)

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use entelechy_compiler::help::{Builtin, builtins as compiler_builtins, forms as compiler_forms};
use entelechy_language::doc::doc_above;
use entelechy_language::{Document, FnDecl, Kernel, NodeKind, Span, StructDecl, TypeAlias};
use entelechy_session::{
    Disk, Fix, Kept, Store, check_document_with, environment_packages, overrides::Overrides,
};
use serde_json::{Value as Json, json};

/// Maximum accepted LSP message body size (16 MiB) to guard against malformed headers.
const MAX_LSP_MESSAGE_BYTES: usize = 16 * 1024 * 1024;
/// Maximum header lines per LSP frame.
const MAX_LSP_HEADER_LINES: usize = 64;
/// Maximum directory recursion depth when scanning local/package `.ent`/`.esn` files.
const MAX_SCAN_DEPTH: usize = 6;
/// Maximum total `.ent`/`.esn` files collected in a single directory scan.
const MAX_SCAN_DOCS: usize = 256;

/// Runs the native `entelechy lsp` stdio Language Server until `exit` or EOF.
pub fn run(args: &[String]) -> Result<(), String> {
    if !args.is_empty() {
        return Err(format!(
            "`entelechy lsp` takes no arguments, got `{}`",
            args.join(" ")
        ));
    }
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut server = LspServer::new(environment_packages());
    serve(&mut server, BufReader::new(stdin.lock()), stdout.lock()).map_err(|e| e.to_string())
}

/// Runs `server` over arbitrary `BufRead` / `Write` streams (used by both stdio
/// and end-to-end protocol tests).
pub fn serve<R: BufRead, W: Write>(
    server: &mut LspServer,
    mut reader: R,
    mut writer: W,
) -> io::Result<()> {
    while let Some(msg) = read_lsp_message(&mut reader)? {
        let outgoing = server.handle_message(&msg);
        for out in outgoing {
            write_lsp_message(&mut writer, &out)?;
        }
        writer.flush()?;
        if server.should_exit {
            break;
        }
    }
    Ok(())
}

type UseTargets = Vec<(PathBuf, Option<String>)>;

/// Stateful Entelechy LSP server holding a persistent [`Disk`] store (keeping
/// parsed AST, compiled Kernel, `fn`-check, and mounted `.entpkg` caches hot),
/// an incremental [`Kept`] overlay for unsaved editor buffers, per-stamp symbol
/// caches, and cached diagnostics/quick-fixes.
pub struct LspServer {
    packages: Vec<PathBuf>,
    base: Arc<dyn Store>,
    overlay: Arc<Kept>,
    open_docs: HashMap<PathBuf, String>,
    fixes: HashMap<PathBuf, Vec<(u32, String, Fix)>>,
    unbound_kernels: HashMap<PathBuf, Vec<(u32, String)>>,
    published_related: HashMap<PathBuf, Vec<String>>,
    symbol_cache: RefCell<HashMap<PathBuf, CachedDocSymbols>>,
    use_cache: RefCell<HashMap<(PathBuf, String), UseTargets>>,
    builtins: Vec<Builtin>,
    shutdown_requested: bool,
    should_exit: bool,
}

struct CachedDocSymbols {
    stamp: entelechy_session::store::Stamp,
    pkg: Option<String>,
    symbols: Vec<SymbolInfo>,
    uses: Vec<String>,
}

#[derive(Clone, Debug)]
struct SymbolInfo {
    name: String,
    kind: SymbolRole,
    path: PathBuf,
    span: Span,
    detail: String,
    doc: Option<String>,
    package: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SymbolRole {
    Kernel,
    Function,
    Struct,
    Type,
    Node,
    Input,
    Param,
}

impl SymbolRole {
    fn completion_kind(self) -> u32 {
        match self {
            Self::Kernel => 9,   // Module
            Self::Function => 3, // Function
            Self::Struct => 22,  // Struct
            Self::Type => 25,    // TypeParameter / Alias
            Self::Node => 6,     // Variable / Node
            Self::Input => 5,    // Field
            Self::Param => 21,   // Constant / Param
        }
    }
}

impl LspServer {
    /// Creates a new LSP server configured with `packages` search paths.
    pub fn new(packages: Vec<PathBuf>) -> Self {
        let base: Arc<dyn Store> = Arc::new(Disk::with_packages(packages.clone()));
        let overlay = Arc::new(Kept::new(Arc::clone(&base)));
        Self {
            packages,
            base,
            overlay,
            open_docs: HashMap::new(),
            fixes: HashMap::new(),
            unbound_kernels: HashMap::new(),
            published_related: HashMap::new(),
            symbol_cache: RefCell::new(HashMap::new()),
            use_cache: RefCell::new(HashMap::new()),
            builtins: compiler_builtins(),
            shutdown_requested: false,
            should_exit: false,
        }
    }

    fn set_open_doc(&mut self, path: PathBuf, text: String) {
        let _ = self.overlay.write(&path, text.as_bytes());
        self.open_docs.insert(path, text);
    }

    fn rebuild_overlay(&mut self) {
        let kept = Kept::new(Arc::clone(&self.base));
        for (path, text) in &self.open_docs {
            let _ = kept.write(path, text.as_bytes());
        }
        self.overlay = Arc::new(kept);
        self.use_cache.borrow_mut().clear();
    }

    fn store(&self) -> &dyn Store {
        self.overlay.as_ref()
    }

    /// Processes one incoming LSP JSON-RPC message and returns zero or more
    /// outgoing responses/notifications.
    pub fn handle_message(&mut self, msg: &Json) -> Vec<Json> {
        let method = msg.get("method").and_then(Json::as_str).unwrap_or("");
        let id = msg.get("id").cloned();
        let params = msg.get("params").cloned().unwrap_or(Json::Null);

        match method {
            "initialize" => {
                let result = json!({
                    "capabilities": {
                        "textDocumentSync": {
                            "openClose": true,
                            "change": 1,
                            "save": { "includeText": true }
                        },
                        "hoverProvider": true,
                        "definitionProvider": true,
                        "documentSymbolProvider": true,
                        "completionProvider": {
                            "triggerCharacters": [".", ":", "@", "\"", "/"]
                        },
                        "codeActionProvider": {
                            "codeActionKinds": ["quickfix"]
                        }
                    },
                    "serverInfo": {
                        "name": "entelechy-lsp",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                });
                vec![response_ok(id, result)]
            }
            "initialized" => Vec::new(),
            "shutdown" => {
                self.shutdown_requested = true;
                vec![response_ok(id, Json::Null)]
            }
            "exit" => {
                self.should_exit = true;
                Vec::new()
            }
            "textDocument/didOpen" => {
                let Some((uri, path)) = extract_uri(&params, &["textDocument", "uri"]) else {
                    return Vec::new();
                };
                if let Some(text) = params
                    .pointer("/textDocument/text")
                    .and_then(Json::as_str)
                    .map(str::to_owned)
                {
                    self.set_open_doc(path.clone(), text);
                }
                self.publish_diagnostics(&uri, &path)
            }
            "textDocument/didChange" => {
                let Some((uri, path)) = extract_uri(&params, &["textDocument", "uri"]) else {
                    return Vec::new();
                };
                if let Some(changes) = params.get("contentChanges").and_then(Json::as_array)
                    && let Some(last) = changes.last()
                    && let Some(text) = last.get("text").and_then(Json::as_str)
                {
                    self.set_open_doc(path.clone(), text.to_owned());
                }
                self.publish_diagnostics(&uri, &path)
            }
            "textDocument/didSave" => {
                let Some((uri, path)) = extract_uri(&params, &["textDocument", "uri"]) else {
                    return Vec::new();
                };
                self.use_cache.borrow_mut().clear();
                if let Some(text) = params.get("text").and_then(Json::as_str) {
                    self.set_open_doc(path.clone(), text.to_owned());
                }
                self.publish_diagnostics(&uri, &path)
            }
            "textDocument/didClose" => {
                let Some((uri, path)) = extract_uri(&params, &["textDocument", "uri"]) else {
                    return Vec::new();
                };
                self.open_docs.remove(&path);
                self.rebuild_overlay();
                self.fixes.remove(&path);
                self.unbound_kernels.remove(&path);
                let mut out = vec![json!({
                    "jsonrpc": "2.0",
                    "method": "textDocument/publishDiagnostics",
                    "params": {
                        "uri": uri,
                        "diagnostics": []
                    }
                })];
                if let Some(stale) = self.published_related.remove(&path) {
                    for stale_uri in stale {
                        out.push(json!({
                            "jsonrpc": "2.0",
                            "method": "textDocument/publishDiagnostics",
                            "params": {
                                "uri": stale_uri,
                                "diagnostics": []
                            }
                        }));
                    }
                }
                out
            }
            "textDocument/documentSymbol" => {
                let result = extract_uri(&params, &["textDocument", "uri"])
                    .map(|(_, path)| self.document_symbols(&path))
                    .unwrap_or_else(|| json!([]));
                vec![response_ok(id, result)]
            }
            "textDocument/hover" => {
                let result = extract_uri_pos(&params)
                    .and_then(|(_, path, line, ch)| self.hover(&path, line, ch))
                    .unwrap_or(Json::Null);
                vec![response_ok(id, result)]
            }
            "textDocument/definition" => {
                let result = extract_uri_pos(&params)
                    .and_then(|(_, path, line, ch)| self.definition(&path, line, ch))
                    .unwrap_or(Json::Null);
                vec![response_ok(id, result)]
            }
            "textDocument/completion" => {
                let result = extract_uri_pos(&params)
                    .map(|(_, path, line, ch)| self.completion(&path, line, ch))
                    .unwrap_or_else(|| json!([]));
                vec![response_ok(id, result)]
            }
            "textDocument/codeAction" => {
                let result = extract_uri(&params, &["textDocument", "uri"])
                    .map(|(uri, path)| self.code_actions(&uri, &path, &params))
                    .unwrap_or_else(|| json!([]));
                vec![response_ok(id, result)]
            }
            _ => {
                if id.is_some() {
                    vec![json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": {
                            "code": -32601,
                            "message": format!("unsupported LSP method `{method}`")
                        }
                    })]
                } else {
                    Vec::new()
                }
            }
        }
    }

    fn read_text(&self, store: &dyn Store, path: &Path) -> Option<String> {
        if let Some(text) = self.open_docs.get(path) {
            return Some(text.clone());
        }
        let bytes = store.read(path).ok()?;
        String::from_utf8(bytes).ok()
    }

    fn publish_diagnostics(&mut self, uri: &str, path: &Path) -> Vec<Json> {
        let store = self.store();
        let checked = check_document_with(store, path, false, &Overrides::default());
        let canon_self = store.canonical(path).ok();

        let mut by_file: BTreeMap<PathBuf, Vec<Json>> = BTreeMap::new();
        by_file.entry(path.to_path_buf()).or_default();

        let mut doc_fixes: Vec<(u32, String, Fix)> = Vec::new();
        let mut doc_unbound: Vec<(u32, String)> = Vec::new();
        let fix_map: HashMap<&str, &Fix> = checked
            .fixes
            .iter()
            .map(|(line, fix)| (line.as_str(), fix))
            .collect();

        for (is_problem, raw_line) in &checked.lines {
            let (mut target_path, line_1, col_1, message) =
                parse_diagnostic_line(store, path, raw_line);
            if !*is_problem && !message.contains("warning:") && !message.contains("carries ") {
                continue;
            }
            if target_path != path
                && canon_self.is_some()
                && store.canonical(&target_path).ok() == canon_self
            {
                target_path = path.to_path_buf();
            }
            let severity = if *is_problem { 1 } else { 2 };
            let line_0 = line_1.saturating_sub(1);
            let col_0 = col_1.saturating_sub(1);
            let diag = json!({
                "range": {
                    "start": { "line": line_0, "character": col_0 },
                    "end": { "line": line_0, "character": col_0 + 1 }
                },
                "severity": severity,
                "source": "entelechy",
                "message": message
            });
            by_file.entry(target_path.clone()).or_default().push(diag);
            if let Some(&fix) = fix_map.get(raw_line.as_str()) {
                doc_fixes.push((line_0, message.clone(), fix.clone()));
            } else if let Some(kid) = extract_unbound_kernel_id(&message) {
                doc_unbound.push((line_0, kid.to_owned()));
            }
        }
        self.fixes.insert(path.to_path_buf(), doc_fixes);
        self.unbound_kernels.insert(path.to_path_buf(), doc_unbound);

        // Publish diagnostics for the edited document (preserving its exact URI),
        // any related workspace files with diagnostics, and clear any previously
        // reported related files that are now clean.
        let mut notifications = Vec::new();
        if let Some(diags) = by_file.remove(path) {
            notifications.push(json!({
                "jsonrpc": "2.0",
                "method": "textDocument/publishDiagnostics",
                "params": {
                    "uri": uri,
                    "diagnostics": diags
                }
            }));
        }
        let mut active_related = Vec::new();
        for (other_path, diags) in by_file {
            if !diags.is_empty() {
                let other_uri = path_to_uri(&other_path);
                active_related.push(other_uri.clone());
                notifications.push(json!({
                    "jsonrpc": "2.0",
                    "method": "textDocument/publishDiagnostics",
                    "params": {
                        "uri": other_uri,
                        "diagnostics": diags
                    }
                }));
            }
        }
        if let Some(prev_related) = self
            .published_related
            .insert(path.to_path_buf(), active_related.clone())
        {
            for stale_uri in prev_related {
                if !active_related.contains(&stale_uri) {
                    notifications.push(json!({
                        "jsonrpc": "2.0",
                        "method": "textDocument/publishDiagnostics",
                        "params": {
                            "uri": stale_uri,
                            "diagnostics": []
                        }
                    }));
                }
            }
        }
        notifications
    }

    fn code_actions(&self, uri: &str, path: &Path, params: &Json) -> Json {
        let store = self.store();
        let _sync = SyncGuard::begin(store);
        let canon_self = store.canonical(path).ok();
        let start_line = params
            .pointer("/range/start/line")
            .and_then(Json::as_u64)
            .unwrap_or(0) as u32;
        let end_line = params
            .pointer("/range/end/line")
            .and_then(Json::as_u64)
            .unwrap_or(u64::from(start_line)) as u32;
        let mut actions = Vec::new();
        let mut seen_titles: HashSet<String> = HashSet::new();

        if let Some(fixes) = self.fixes.get(path) {
            for (diag_line, _msg, fix) in fixes {
                if *diag_line + 1 < start_line || *diag_line > end_line + 1 {
                    continue;
                }
                let same_doc = fix.document == path
                    || (canon_self.is_some() && store.canonical(&fix.document).ok() == canon_self);
                let target_uri = if same_doc {
                    uri.to_owned()
                } else {
                    path_to_uri(&fix.document)
                };
                let title = format!("Add `{}`", fix.item());
                if !seen_titles.insert(title.clone()) {
                    continue;
                }
                let edit = json!({
                    "range": {
                        "start": { "line": 0, "character": 0 },
                        "end": { "line": 0, "character": 0 }
                    },
                    "newText": format!("{}\n", fix.item())
                });
                actions.push(json!({
                    "title": title,
                    "kind": "quickfix",
                    "edit": {
                        "changes": {
                            target_uri: [edit]
                        }
                    }
                }));
            }
        }

        // Also inspect diagnostics in range for unpublished Kernel IDs (`binds \`id\``)
        // and offer `use "..."` quick-fixes from local `kernels/` or configured packages.
        if let Some(diags) = params
            .pointer("/context/diagnostics")
            .and_then(Json::as_array)
        {
            for diag in diags {
                let Some(msg) = diag.get("message").and_then(Json::as_str) else {
                    continue;
                };
                if let Some(kernel_id) = extract_unbound_kernel_id(msg) {
                    for use_item in self.find_kernel_use_candidates(store, path, kernel_id) {
                        let stmt = format!("use \"{use_item}\";");
                        let title = format!("Add `{stmt}`");
                        if !seen_titles.insert(title.clone()) {
                            continue;
                        }
                        actions.push(json!({
                            "title": title,
                            "kind": "quickfix",
                            "edit": {
                                "changes": {
                                    uri: [{
                                        "range": {
                                            "start": { "line": 0, "character": 0 },
                                            "end": { "line": 0, "character": 0 }
                                        },
                                        "newText": format!("{stmt}\n")
                                    }]
                                }
                            }
                        }));
                    }
                }
            }
        }

        // Fallback when client omits `context.diagnostics`: check cached unbound diagnostics.
        if actions.is_empty()
            && let Some(unbound) = self.unbound_kernels.get(path)
        {
            for (diag_line, kernel_id) in unbound {
                if *diag_line + 1 < start_line || *diag_line > end_line + 1 {
                    continue;
                }
                for use_item in self.find_kernel_use_candidates(store, path, kernel_id) {
                    let stmt = format!("use \"{use_item}\";");
                    let title = format!("Add `{stmt}`");
                    if !seen_titles.insert(title.clone()) {
                        continue;
                    }
                    actions.push(json!({
                        "title": title,
                        "kind": "quickfix",
                        "edit": {
                            "changes": {
                                uri: [{
                                    "range": {
                                        "start": { "line": 0, "character": 0 },
                                        "end": { "line": 0, "character": 0 }
                                    },
                                    "newText": format!("{stmt}\n")
                                }]
                            }
                        }
                    }));
                }
            }
        }

        json!(actions)
    }

    fn find_kernel_use_candidates(
        &self,
        store: &dyn Store,
        doc_path: &Path,
        kernel_id: &str,
    ) -> Vec<String> {
        let mut results = Vec::new();
        let base_dir = doc_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));

        // 1. Local sibling `.ent` files and `kernels/` directory (bounded).
        let mut local_docs = Vec::new();
        collect_dir_docs(store, base_dir, None, &mut local_docs);
        for (file, _) in local_docs {
            if file == doc_path {
                continue;
            }
            if doc_declares_kernel(store, &file, kernel_id)
                && let Ok(rel) = file.strip_prefix(base_dir)
            {
                let rel_str = rel.to_string_lossy().replace('\\', "/");
                if !results.contains(&rel_str) {
                    results.push(rel_str);
                }
            }
        }

        // 2. Packages in `self.packages`.
        for pkg_root in &self.packages {
            let Ok(entries) = store.list(pkg_root) else {
                continue;
            };
            for entry in entries {
                let pkg_dir = pkg_root.join(&entry);
                let Some(name) = pkg_dir.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                if !name.ends_with(".entpkg") {
                    continue;
                }
                let mut pkg_docs = Vec::new();
                collect_dir_docs(store, &pkg_dir, None, &mut pkg_docs);
                if pkg_docs
                    .iter()
                    .any(|(f, _)| doc_declares_kernel(store, f, kernel_id))
                    && !results.iter().any(|r| r == name)
                {
                    results.push(name.to_owned());
                }
            }
        }
        results
    }

    fn document_symbols(&self, path: &Path) -> Json {
        let store = self.store();
        let _sync = SyncGuard::begin(store);
        let Ok((text, doc)) = store.document_with_text(path) else {
            return json!([]);
        };
        let mut symbols = Vec::new();
        for s in &doc.structs {
            symbols.push(make_doc_symbol(
                &text,
                &s.name.value,
                23,
                s.name.span,
                format!("struct ({} field(s))", s.fields.len()),
                Vec::new(),
            ));
        }
        for t in &doc.types {
            symbols.push(make_doc_symbol(
                &text,
                &t.name.value,
                26,
                t.name.span,
                format!("type = {}", t.target.value),
                Vec::new(),
            ));
        }
        for f in &doc.functions {
            symbols.push(make_doc_symbol(
                &text,
                &f.name.value,
                12,
                f.name.span,
                format_fn_sig(f),
                Vec::new(),
            ));
        }
        for k in &doc.kernels {
            let name =
                k.id.as_ref()
                    .map_or_else(|| "<kernel>".to_owned(), |id| id.value.clone());
            let span =
                k.id.as_ref()
                    .map_or(Span { line: 1, column: 1 }, |id| id.span);
            let mut children = Vec::new();
            for inp in &k.inputs {
                children.push(make_doc_symbol(
                    &text,
                    &inp.name.value,
                    8,
                    inp.name.span,
                    format!("input: {}", inp.ty.value),
                    Vec::new(),
                ));
            }
            for p in &k.params {
                children.push(make_doc_symbol(
                    &text,
                    &p.name.value,
                    14,
                    p.name.span,
                    format!("param: {}", p.ty.value),
                    Vec::new(),
                ));
            }
            for out in &k.outputs {
                children.push(make_doc_symbol(
                    &text,
                    &out.name.value,
                    8,
                    out.name.span,
                    format!("output: {}", out.ty.value),
                    Vec::new(),
                ));
            }
            for f in &k.functions {
                children.push(make_doc_symbol(
                    &text,
                    &f.name.value,
                    12,
                    f.name.span,
                    format_fn_sig(f),
                    Vec::new(),
                ));
            }
            symbols.push(make_doc_symbol(
                &text,
                &name,
                2,
                span,
                format_kernel_summary(k),
                children,
            ));
        }
        for inp in &doc.inputs {
            symbols.push(make_doc_symbol(
                &text,
                &inp.name.value,
                8,
                inp.name.span,
                format!("input: {}", inp.ty.value),
                Vec::new(),
            ));
        }
        for p in &doc.params {
            symbols.push(make_doc_symbol(
                &text,
                &p.name.value,
                14,
                p.name.span,
                format!("param: {}", p.ty.value),
                Vec::new(),
            ));
        }
        for n in &doc.nodes {
            let detail = match &n.kind {
                NodeKind::Reference(id) => id.value.clone(),
                NodeKind::Inline(_) => "inline kernel".to_owned(),
                _ => "node".to_owned(),
            };
            symbols.push(make_doc_symbol(
                &text,
                &n.name.value,
                13,
                n.name.span,
                detail,
                Vec::new(),
            ));
        }
        for (out_name, _) in &doc.outputs {
            symbols.push(make_doc_symbol(
                &text,
                &out_name.value,
                14,
                out_name.span,
                "output".to_owned(),
                Vec::new(),
            ));
        }
        json!(symbols)
    }

    fn resolve_use_cached(
        &self,
        store: &dyn Store,
        base_dir: &Path,
        use_path: &str,
    ) -> Vec<(PathBuf, Option<String>)> {
        let key = (base_dir.to_path_buf(), use_path.to_owned());
        if let Some(hit) = self.use_cache.borrow().get(&key) {
            return hit.clone();
        }
        let resolved = resolve_use_paths(store, base_dir, use_path);
        let mut cache = self.use_cache.borrow_mut();
        if cache.len() > 1024 {
            cache.clear();
        }
        cache.insert(key, resolved.clone());
        resolved
    }

    fn collect_visible_symbols(&self, store: &dyn Store, entry_path: &Path) -> Vec<SymbolInfo> {
        let mut visited: HashSet<PathBuf> = HashSet::new();
        let mut out: Vec<SymbolInfo> = Vec::new();
        let mut queue: Vec<(PathBuf, Option<String>)> = vec![(entry_path.to_path_buf(), None)];

        while let Some((cur_path, pkg_name)) = queue.pop() {
            let canon = normalize_path(&cur_path);
            if !visited.insert(canon.clone()) {
                continue;
            }
            let base_dir = cur_path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));

            let stamp = store.stamp(&cur_path);
            if let Some(stamp) = stamp
                && let Some(cached) = self.symbol_cache.borrow().get(&canon)
                && cached.stamp == stamp
            {
                let cur_pkg = pkg_name.or_else(|| cached.pkg.clone());
                if cur_pkg == cached.pkg {
                    out.extend(cached.symbols.iter().cloned());
                } else {
                    for sym in &cached.symbols {
                        let mut s = sym.clone();
                        if s.package.is_none() {
                            s.package.clone_from(&cur_pkg);
                        }
                        out.push(s);
                    }
                }
                for u in &cached.uses {
                    for (target, child_pkg) in self.resolve_use_cached(store, base_dir, u) {
                        queue.push((target, child_pkg.or_else(|| cur_pkg.clone())));
                    }
                }
                continue;
            }

            match store.document_with_text(&cur_path) {
                Ok((text, doc)) => {
                    let cur_pkg = pkg_name.or_else(|| {
                        doc.package.as_ref().map(|p| {
                            p.id.value
                                .split('@')
                                .next()
                                .unwrap_or(&p.id.value)
                                .to_owned()
                        })
                    });

                    let mut doc_syms = Vec::new();
                    collect_doc_symbols(&cur_path, &text, &doc, cur_pkg.as_deref(), &mut doc_syms);
                    let uses: Vec<String> = doc.uses.iter().map(|u| u.path.value.clone()).collect();
                    out.extend(doc_syms.iter().cloned());

                    if let Some(stamp) = stamp {
                        let mut cache = self.symbol_cache.borrow_mut();
                        if cache.len() > 2048 {
                            cache.clear();
                        }
                        cache.insert(
                            canon,
                            CachedDocSymbols {
                                stamp,
                                pkg: cur_pkg.clone(),
                                symbols: doc_syms,
                                uses: uses.clone(),
                            },
                        );
                    }

                    for u in &uses {
                        for (target, child_pkg) in self.resolve_use_cached(store, base_dir, u) {
                            queue.push((target, child_pkg.or_else(|| cur_pkg.clone())));
                        }
                    }
                }
                Err(_) if cur_path == entry_path => {
                    // When the active buffer has a mid-edit syntax error, still
                    // follow its `use "..."` lines so completion & hover keep
                    // working for imported Kernels, functions, and packages.
                    if let Some(text) = self.read_text(store, &cur_path) {
                        for use_path in scan_use_paths(&text) {
                            for (target, child_pkg) in
                                self.resolve_use_cached(store, base_dir, use_path)
                            {
                                queue.push((target, child_pkg.or_else(|| pkg_name.clone())));
                            }
                        }
                    }
                }
                Err(_) => {}
            }
        }
        out
    }

    fn hover(&self, path: &Path, line_0: u32, ch_0: u32) -> Option<Json> {
        let store = self.store();
        let _sync = SyncGuard::begin(store);
        let text = self.read_text(store, path)?;
        let token = word_at(&text, line_0, ch_0)?;
        let symbols = self.collect_visible_symbols(store, path);

        // 1. Exact symbol match (including kernel IDs `a.b@1` and qualified `pkg::fn`).
        if let Some(sym) = find_symbol(&symbols, &token, path) {
            let mut md = format!("```ent\n{}\n```", sym.detail);
            if let Some(doc) = &sym.doc {
                md.push_str("\n\n");
                md.push_str(doc);
            }
            if sym.path != path
                && let Some(file) = sym.path.file_name().and_then(|s| s.to_str())
            {
                md.push_str(&format!("\n\n*Defined in `{file}:{}`*", sym.span.line));
            }
            return Some(hover_markdown(&md));
        }

        // 2. Builtin function from `entelechy_compiler::help::builtins()`.
        let plain = token.rsplit("::").next().unwrap_or(&token);
        if let Some(b) = self.builtins.iter().find(|b| b.name == plain) {
            let sigs = b
                .signatures
                .iter()
                .take(8)
                .cloned()
                .collect::<Vec<_>>()
                .join("\n");
            let mut md = format!("```ent\n{sigs}\n```\n\n{}", b.doc);
            if let Some(cap) = b.requires {
                md.push_str(&format!("\n\nRequires capability: `{cap}`"));
            }
            if b.entry_only {
                md.push_str("\n\n*Entry-body only*");
            }
            return Some(hover_markdown(&md));
        }

        // 3. Language form / type help.
        if let Some(form) = compiler_forms().into_iter().find(|f| f.name == plain) {
            let md = format!(
                "**{}** — {}\n\n```ent\n{}\n```",
                form.name, form.doc, form.shape
            );
            return Some(hover_markdown(&md));
        }

        None
    }

    fn definition(&self, path: &Path, line_0: u32, ch_0: u32) -> Option<Json> {
        let store = self.store();
        let _sync = SyncGuard::begin(store);
        let text = self.read_text(store, path)?;

        // If cursor is inside a quoted `use "..."` string, jump straight to that file.
        if let Some(quoted_str) = quoted_string_at(&text, line_0, ch_0) {
            let base_dir = path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            if let Some((target, _)) = resolve_use_paths(store, base_dir, &quoted_str)
                .into_iter()
                .next()
            {
                return Some(json!({
                    "uri": path_to_uri(&target),
                    "range": {
                        "start": { "line": 0, "character": 0 },
                        "end": { "line": 0, "character": 0 }
                    }
                }));
            }
        }

        let token = word_at(&text, line_0, ch_0)?;
        let symbols = self.collect_visible_symbols(store, path);
        let sym = find_symbol(&symbols, &token, path)?;
        let line = sym.span.line.saturating_sub(1);
        let col = self
            .read_text(store, &sym.path)
            .and_then(|t| line_at(&t, line).map(|l| char_col_to_utf16(l, sym.span.column)))
            .unwrap_or_else(|| sym.span.column.saturating_sub(1));
        Some(json!({
            "uri": path_to_uri(&sym.path),
            "range": {
                "start": { "line": line, "character": col },
                "end": { "line": line, "character": col + utf16_len(&sym.name) }
            }
        }))
    }

    fn completion(&self, path: &Path, line_0: u32, ch_0: u32) -> Json {
        let store = self.store();
        let _sync = SyncGuard::begin(store);
        let text = self.read_text(store, path).unwrap_or_default();
        let prefix = word_prefix_at(&text, line_0, ch_0);
        let symbols = self.collect_visible_symbols(store, path);

        let mut items: Vec<Json> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();

        for sym in &symbols {
            let label = if let Some((pkg, _)) = prefix.split_once("::") {
                if sym.package.as_deref() == Some(pkg) {
                    format!("{pkg}::{}", sym.name)
                } else {
                    continue;
                }
            } else {
                sym.name.clone()
            };
            if !prefix.is_empty() && !label.starts_with(&prefix) {
                continue;
            }
            if !seen.insert(label.clone()) {
                continue;
            }
            let mut item = json!({
                "label": label,
                "kind": sym.kind.completion_kind(),
                "detail": sym.detail
            });
            if let Some(doc) = &sym.doc {
                item["documentation"] = json!(doc);
            }
            items.push(item);
        }

        if !prefix.contains("::") {
            for b in &self.builtins {
                if !prefix.is_empty() && !b.name.starts_with(&prefix) {
                    continue;
                }
                if !seen.insert(b.name.to_owned()) {
                    continue;
                }
                let detail = b
                    .signatures
                    .first()
                    .cloned()
                    .unwrap_or_else(|| b.kind.to_owned());
                items.push(json!({
                    "label": b.name,
                    "kind": 3,
                    "detail": detail,
                    "documentation": b.doc
                }));
            }
            for &kw in &[
                "kernel", "node", "input", "output", "param", "memory", "requires", "require",
                "ensure", "ensures", "compute", "scan", "scatter", "prefix", "reduce", "merge",
                "group", "struct", "type", "enum", "fn", "let", "var", "if", "else", "match",
                "loop", "with", "until", "break", "return", "use", "domain", "times", "carry",
                "from", "awake", "grad", "Float", "Int", "Bool", "Double", "Long", "Vec2", "Vec3",
                "Vec4", "IVec2", "IVec3", "Mat2", "Mat3", "Mat4", "Rows", "Grid", "Volume",
                "Image",
            ] {
                if !prefix.is_empty() && !kw.starts_with(&prefix) {
                    continue;
                }
                if seen.insert(kw.to_owned()) {
                    items.push(json!({
                        "label": kw,
                        "kind": 14
                    }));
                }
            }
        }

        json!(items)
    }
}

struct SyncGuard<'a>(&'a dyn Store);

impl<'a> SyncGuard<'a> {
    fn begin(store: &'a dyn Store) -> Self {
        store.sync_begins();
        Self(store)
    }
}

impl Drop for SyncGuard<'_> {
    fn drop(&mut self) {
        self.0.sync_ends();
    }
}

fn scan_use_paths(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("use ")
            && let Some(after_q) = rest.trim_start().strip_prefix('"')
            && let Some((path, _)) = after_q.split_once('"')
            && !path.is_empty()
        {
            out.push(path);
        }
    }
    out
}

fn extract_unbound_kernel_id(message: &str) -> Option<&str> {
    let rest = message.split_once("binds `")?.1;
    let id = rest.split_once('`')?.0;
    id.contains('@').then_some(id)
}

fn doc_declares_kernel(store: &dyn Store, file: &Path, kernel_id: &str) -> bool {
    let Ok((_, doc)) = store.document_with_text(file) else {
        return false;
    };
    doc.kernels
        .iter()
        .any(|k| k.id.as_ref().is_some_and(|id| id.value == kernel_id))
}

fn collect_doc_symbols(
    path: &Path,
    text: &str,
    doc: &Document,
    pkg: Option<&str>,
    out: &mut Vec<SymbolInfo>,
) {
    let pkg_owned = pkg.map(str::to_owned);
    for s in &doc.structs {
        out.push(SymbolInfo {
            name: s.name.value.clone(),
            kind: SymbolRole::Struct,
            path: path.to_path_buf(),
            span: s.name.span,
            detail: format_struct_sig(s),
            doc: doc_above(text, s.name.span.line),
            package: pkg_owned.clone(),
        });
    }
    for t in &doc.types {
        out.push(SymbolInfo {
            name: t.name.value.clone(),
            kind: SymbolRole::Type,
            path: path.to_path_buf(),
            span: t.name.span,
            detail: format_type_sig(t),
            doc: doc_above(text, t.name.span.line),
            package: pkg_owned.clone(),
        });
    }
    for f in &doc.functions {
        out.push(SymbolInfo {
            name: f.name.value.clone(),
            kind: SymbolRole::Function,
            path: path.to_path_buf(),
            span: f.name.span,
            detail: format_fn_sig(f),
            doc: doc_above(text, f.name.span.line),
            package: pkg_owned.clone(),
        });
    }
    for k in &doc.kernels {
        if let Some(id) = &k.id {
            out.push(SymbolInfo {
                name: id.value.clone(),
                kind: SymbolRole::Kernel,
                path: path.to_path_buf(),
                span: id.span,
                detail: format_kernel_hover(k),
                doc: doc_above(text, id.span.line),
                package: pkg_owned.clone(),
            });
        }
        for s in &k.structs {
            out.push(SymbolInfo {
                name: s.name.value.clone(),
                kind: SymbolRole::Struct,
                path: path.to_path_buf(),
                span: s.name.span,
                detail: format_struct_sig(s),
                doc: doc_above(text, s.name.span.line),
                package: pkg_owned.clone(),
            });
        }
        for f in &k.functions {
            out.push(SymbolInfo {
                name: f.name.value.clone(),
                kind: SymbolRole::Function,
                path: path.to_path_buf(),
                span: f.name.span,
                detail: format_fn_sig(f),
                doc: doc_above(text, f.name.span.line),
                package: pkg_owned.clone(),
            });
        }
    }
    for inp in &doc.inputs {
        out.push(SymbolInfo {
            name: inp.name.value.clone(),
            kind: SymbolRole::Input,
            path: path.to_path_buf(),
            span: inp.name.span,
            detail: format!("input {}: {};", inp.name.value, inp.ty.value),
            doc: doc_above(text, inp.name.span.line),
            package: pkg_owned.clone(),
        });
    }
    for p in &doc.params {
        out.push(SymbolInfo {
            name: p.name.value.clone(),
            kind: SymbolRole::Param,
            path: path.to_path_buf(),
            span: p.name.span,
            detail: format!("param {}: {};", p.name.value, p.ty.value),
            doc: doc_above(text, p.name.span.line),
            package: pkg_owned.clone(),
        });
    }
    for n in &doc.nodes {
        let target = match &n.kind {
            NodeKind::Reference(id) => id.value.clone(),
            NodeKind::Inline(_) => "kernel { ... }".to_owned(),
            _ => "node".to_owned(),
        };
        out.push(SymbolInfo {
            name: n.name.value.clone(),
            kind: SymbolRole::Node,
            path: path.to_path_buf(),
            span: n.name.span,
            detail: format!("node {}: {target}", n.name.value),
            doc: doc_above(text, n.name.span.line),
            package: pkg_owned.clone(),
        });
    }
}

fn find_symbol<'a>(
    symbols: &'a [SymbolInfo],
    token: &str,
    current_path: &Path,
) -> Option<&'a SymbolInfo> {
    if let Some((pkg, name)) = token.split_once("::") {
        return symbols
            .iter()
            .find(|s| s.package.as_deref() == Some(pkg) && s.name == name);
    }
    // Prefer exact match in the current file first, then any visible document.
    if let Some(local) = symbols
        .iter()
        .find(|s| s.path == current_path && s.name == token)
    {
        return Some(local);
    }
    if let Some(exact) = symbols.iter().find(|s| s.name == token) {
        return Some(exact);
    }
    // If cursor is on `node.port`, resolve `node`.
    if !token.contains('@')
        && let Some((head, _)) = entelechy_graph::split_port(token)
    {
        let head = head.0.as_str();
        return symbols
            .iter()
            .find(|s| s.path == current_path && s.name == head)
            .or_else(|| symbols.iter().find(|s| s.name == head));
    }
    None
}

fn resolve_package_dir(store: &dyn Store, base_dir: &Path, pkg_path: &str) -> PathBuf {
    let candidate = base_dir.join(pkg_path);
    if store.kind(&candidate) == Some(entelechy_session::store::Kind::Dir) {
        return candidate;
    }
    let Some(name) = Path::new(pkg_path).file_name() else {
        return candidate;
    };
    // Look beside an enclosing `.entpkg` first, then each configured package dir.
    let beside = base_dir
        .ancestors()
        .find(|a| a.extension().is_some_and(|e| e == "entpkg"))
        .and_then(|pkg| pkg.parent())
        .map(Path::to_path_buf);
    for dir in beside.iter().chain(store.packages()) {
        let found = dir.join(name);
        if store.kind(&found) == Some(entelechy_session::store::Kind::Dir) {
            return found;
        }
    }
    candidate
}

fn resolve_use_paths(
    store: &dyn Store,
    base_dir: &Path,
    use_path: &str,
) -> Vec<(PathBuf, Option<String>)> {
    let mut out = Vec::new();
    let candidate = base_dir.join(use_path);
    if use_path.ends_with(".entpkg") {
        let pkg_name = Path::new(use_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .map(str::to_owned);
        let resolved = resolve_package_dir(store, base_dir, use_path);
        let manifest = resolved.join("package.esn");
        if store.kind(&manifest) == Some(entelechy_session::store::Kind::File) {
            out.push((manifest, pkg_name.clone()));
        }
        collect_dir_docs(store, &resolved, pkg_name.as_deref(), &mut out);
        return out;
    }
    // Support paths routed through a package, e.g. `image.entpkg/graphs/blur.esn`.
    if let Some((pkg_head, tail)) = use_path.split_once(".entpkg/") {
        let pkg_dir_name = format!("{pkg_head}.entpkg");
        let pkg_name = Path::new(&pkg_dir_name)
            .file_stem()
            .and_then(|s| s.to_str())
            .map(str::to_owned);
        let resolved = resolve_package_dir(store, base_dir, &pkg_dir_name).join(tail);
        if store.kind(&resolved) == Some(entelechy_session::store::Kind::Dir) {
            collect_dir_docs(store, &resolved, pkg_name.as_deref(), &mut out);
        } else if store.kind(&resolved) == Some(entelechy_session::store::Kind::File) {
            out.push((resolved, pkg_name));
        }
        return out;
    }
    if store.kind(&candidate) == Some(entelechy_session::store::Kind::Dir) {
        collect_dir_docs(store, &candidate, None, &mut out);
    } else if store.kind(&candidate) == Some(entelechy_session::store::Kind::File) {
        out.push((candidate, None));
    }
    out
}

fn collect_dir_docs(
    store: &dyn Store,
    dir: &Path,
    pkg: Option<&str>,
    out: &mut Vec<(PathBuf, Option<String>)>,
) {
    collect_dir_docs_bounded(store, dir, pkg, 0, out);
}

fn is_ignored_scan_dir(name: &str) -> bool {
    name.starts_with('.')
        || matches!(
            name,
            "tests" | "target" | "node_modules" | "build" | "dist" | "out" | "__pycache__"
        )
}

fn collect_dir_docs_bounded(
    store: &dyn Store,
    dir: &Path,
    pkg: Option<&str>,
    depth: usize,
    out: &mut Vec<(PathBuf, Option<String>)>,
) {
    if depth > MAX_SCAN_DEPTH || out.len() >= MAX_SCAN_DOCS {
        return;
    }
    let Ok(entries) = store.list(dir) else {
        return;
    };
    for entry in entries {
        if out.len() >= MAX_SCAN_DOCS {
            return;
        }
        let path = if entry.is_absolute() {
            entry
        } else {
            dir.join(&entry)
        };
        match store.kind(&path) {
            Some(entelechy_session::store::Kind::Dir) => {
                let dir_name = path
                    .file_name()
                    .map(|n| n.to_string_lossy())
                    .unwrap_or_default();
                if !is_ignored_scan_dir(&dir_name) {
                    collect_dir_docs_bounded(store, &path, pkg, depth + 1, out);
                }
            }
            Some(entelechy_session::store::Kind::File) => {
                if path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| matches!(e, "ent" | "esn"))
                {
                    out.push((path, pkg.map(str::to_owned)));
                }
            }
            None => {}
        }
    }
}

fn format_fn_sig(f: &FnDecl) -> String {
    let gens = if f.generics.is_empty() {
        String::new()
    } else {
        format!(
            "<{}>",
            f.generics
                .iter()
                .map(|g| g.value.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    let args = f
        .args
        .iter()
        .map(|(n, t)| format!("{}: {}", n.value, t.value))
        .collect::<Vec<_>>()
        .join(", ");
    format!("fn {}{gens}({args}) -> {}", f.name.value, f.ret.value)
}

fn format_struct_sig(s: &StructDecl) -> String {
    let gens = if s.generics.is_empty() {
        String::new()
    } else {
        format!(
            "<{}>",
            s.generics
                .iter()
                .map(|g| g.value.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    let fields = s
        .fields
        .iter()
        .map(|(n, t)| format!("    {}: {};", n.value, t.value))
        .collect::<Vec<_>>()
        .join("\n");
    format!("struct {}{gens} {{\n{fields}\n}}", s.name.value)
}

fn format_type_sig(t: &TypeAlias) -> String {
    format!("type {} = {};", t.name.value, t.target.value)
}

fn format_kernel_summary(k: &Kernel) -> String {
    format!(
        "{} in, {} param, {} out",
        k.inputs.len(),
        k.params.len(),
        k.outputs.len()
    )
}

fn format_kernel_hover(k: &Kernel) -> String {
    let id = k.id.as_ref().map_or("<kernel>", |id| id.value.as_str());
    let mut lines = vec![format!("kernel {id} {{")];
    if !k.requires.is_empty() {
        let reqs = k
            .requires
            .iter()
            .map(|r| r.value.as_str())
            .collect::<Vec<_>>()
            .join("; ");
        lines.push(format!("    requires {{ {reqs}; }}"));
    }
    for inp in &k.inputs {
        lines.push(format!("    input {}: {};", inp.name.value, inp.ty.value));
    }
    for p in &k.params {
        lines.push(format!("    param {}: {};", p.name.value, p.ty.value));
    }
    for out in &k.outputs {
        lines.push(format!("    output {}: {};", out.name.value, out.ty.value));
    }
    lines.push("}".to_owned());
    lines.join("\n")
}

fn make_doc_symbol(
    text: &str,
    name: &str,
    kind: u32,
    span: Span,
    detail: String,
    children: Vec<Json>,
) -> Json {
    let line = span.line.saturating_sub(1);
    let col = line_at(text, line)
        .map(|l| char_col_to_utf16(l, span.column))
        .unwrap_or_else(|| span.column.saturating_sub(1));
    let range = json!({
        "start": { "line": line, "character": col },
        "end": { "line": line, "character": col + utf16_len(name) }
    });
    json!({
        "name": name,
        "detail": detail,
        "kind": kind,
        "range": range,
        "selectionRange": range,
        "children": children
    })
}

fn hover_markdown(md: &str) -> Json {
    json!({
        "contents": {
            "kind": "markdown",
            "value": md
        }
    })
}

fn response_ok(id: Option<Json>, result: Json) -> Json {
    json!({
        "jsonrpc": "2.0",
        "id": id.unwrap_or(Json::Null),
        "result": result
    })
}

fn extract_uri(params: &Json, path: &[&str]) -> Option<(String, PathBuf)> {
    let mut cur = params;
    for key in path {
        cur = cur.get(*key)?;
    }
    let uri = cur.as_str()?.to_owned();
    let file_path = uri_to_path(&uri)?;
    Some((uri, file_path))
}

fn extract_uri_pos(params: &Json) -> Option<(String, PathBuf, u32, u32)> {
    let (uri, path) = extract_uri(params, &["textDocument", "uri"])?;
    let line = params.pointer("/position/line")?.as_u64()? as u32;
    let ch = params.pointer("/position/character")?.as_u64()? as u32;
    Some((uri, path, line, ch))
}

/// Converts a `file://...` URI into a local `PathBuf` with percent-decoding.
pub fn uri_to_path(uri: &str) -> Option<PathBuf> {
    let raw = uri.strip_prefix("file://")?;
    let decoded = percent_decode(raw);
    #[cfg(windows)]
    let decoded = decoded.strip_prefix('/').unwrap_or(&decoded).to_owned();
    Some(PathBuf::from(decoded))
}

/// Converts a local `Path` into a RFC 8089 `file://` URI.
pub fn path_to_uri(path: &Path) -> String {
    let abs = normalize_path(path);
    let text = abs.to_string_lossy().replace('\\', "/");
    let mut encoded = String::with_capacity(text.len() + 8);
    encoded.push_str("file://");
    if !text.starts_with('/') {
        encoded.push('/');
    }
    for byte in text.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' | b'/' | b':' => {
                encoded.push(byte as char);
            }
            other => {
                encoded.push_str(&format!("%{other:02X}"));
            }
        }
    }
    encoded
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3])
            && let Ok(val) = u8::from_str_radix(hex, 16)
        {
            out.push(val);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn normalize_path(path: &Path) -> PathBuf {
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    };
    let mut out = PathBuf::new();
    for comp in joined.components() {
        match comp {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                out.pop();
            }
            other => out.push(other),
        }
    }
    out
}

fn parse_diagnostic_line(
    store: &dyn Store,
    default_path: &Path,
    line: &str,
) -> (PathBuf, u32, u32, String) {
    // Expected format from `check_document_with`: `path:line:col: message`,
    // `scene_stem:line:col: message`, or `path: message` when unplaced.
    let mut parts = line.splitn(4, ':');
    if let (Some(p), Some(l), Some(c), Some(msg)) =
        (parts.next(), parts.next(), parts.next(), parts.next())
        && let (Ok(ln), Ok(col)) = (l.trim().parse::<u32>(), c.trim().parse::<u32>())
    {
        let resolved = resolve_diag_path(store, default_path, p.trim());
        return (resolved, ln, col, msg.trim().to_owned());
    }
    if let Some((p, msg)) = line.split_once(": ") {
        let candidate = Path::new(p.trim());
        if candidate
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| matches!(e, "ent" | "esn"))
        {
            return (
                resolve_diag_path(store, default_path, p.trim()),
                1,
                1,
                msg.trim().to_owned(),
            );
        }
    }
    (default_path.to_path_buf(), 1, 1, line.to_owned())
}

fn resolve_diag_path(store: &dyn Store, default_path: &Path, raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() {
        return p.to_path_buf();
    }
    if default_path.ends_with(p) {
        return default_path.to_path_buf();
    }
    // Graph diagnostics from `check_document_with` prefix with the scene's stem
    // (e.g. `scene:3:6: ...`) rather than its filename (`scene.esn`).
    if p.extension().is_none() && default_path.file_stem() == Some(p.as_os_str()) {
        return default_path.to_path_buf();
    }
    if let Some(dir) = default_path.parent() {
        let joined = dir.join(p);
        if store.kind(&joined) == Some(entelechy_session::store::Kind::File) {
            return joined;
        }
    }
    if store.kind(p) == Some(entelechy_session::store::Kind::File) {
        return p.to_path_buf();
    }
    default_path.to_path_buf()
}

fn is_token_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '@' | ':')
}

fn line_at(text: &str, line_0: u32) -> Option<&str> {
    text.lines().nth(line_0 as usize)
}

fn utf16_len(s: &str) -> u32 {
    s.encode_utf16().count() as u32
}

/// Converts a 1-based Unicode scalar column (from [`Span::column`]) to a 0-based
/// LSP UTF-16 code-unit offset on `line`.
fn char_col_to_utf16(line: &str, col_1: u32) -> u32 {
    let target = col_1.saturating_sub(1) as usize;
    line.chars()
        .take(target)
        .map(|c| c.len_utf16() as u32)
        .sum()
}

/// Converts a 0-based LSP UTF-16 code-unit offset on `line` to a char index in
/// `chars = line.char_indices().collect()`.
fn utf16_col_to_char_idx(chars: &[(usize, char)], utf16_col: u32) -> usize {
    let mut seen = 0u32;
    for (idx, &(_, ch)) in chars.iter().enumerate() {
        let w = ch.len_utf16() as u32;
        if seen + w > utf16_col {
            return idx;
        }
        seen += w;
    }
    chars.len()
}

fn word_at(text: &str, line_0: u32, ch_0: u32) -> Option<String> {
    let line = line_at(text, line_0)?;
    let chars: Vec<(usize, char)> = line.char_indices().collect();
    if chars.is_empty() {
        return None;
    }
    let idx = utf16_col_to_char_idx(&chars, ch_0).min(chars.len().saturating_sub(1));
    let mut start = idx;
    if !is_token_char(chars[start].1) {
        if start > 0 && is_token_char(chars[start - 1].1) {
            start -= 1;
        } else {
            return None;
        }
    }
    while start > 0 && is_token_char(chars[start - 1].1) {
        start -= 1;
    }
    let mut end = idx;
    while end < chars.len() && is_token_char(chars[end].1) {
        end += 1;
    }
    let byte_start = chars[start].0;
    let byte_end = if end < chars.len() {
        chars[end].0
    } else {
        line.len()
    };
    let slice = line[byte_start..byte_end].trim_matches(|c| c == '.' || c == ':');
    (!slice.is_empty()).then(|| slice.to_owned())
}

fn word_prefix_at(text: &str, line_0: u32, ch_0: u32) -> String {
    let Some(line) = line_at(text, line_0) else {
        return String::new();
    };
    let chars: Vec<(usize, char)> = line.char_indices().collect();
    let end = utf16_col_to_char_idx(&chars, ch_0).min(chars.len());
    let mut start = end;
    while start > 0 && is_token_char(chars[start - 1].1) {
        start -= 1;
    }
    if start == end {
        return String::new();
    }
    let byte_start = chars[start].0;
    let byte_end = if end < chars.len() {
        chars[end].0
    } else {
        line.len()
    };
    line[byte_start..byte_end].to_owned()
}

fn quoted_string_at(text: &str, line_0: u32, ch_0: u32) -> Option<String> {
    let line = line_at(text, line_0)?;
    let chars: Vec<(usize, char)> = line.char_indices().collect();
    let char_idx = utf16_col_to_char_idx(&chars, ch_0);
    let byte_pos = chars.get(char_idx).map_or(line.len(), |(i, _)| *i);
    let left = line[..byte_pos].rfind('"')?;
    let right_rel = line[left + 1..].find('"')?;
    let right = left + 1 + right_rel;
    (byte_pos <= right).then(|| line[left + 1..right].to_owned())
}

/// Reads one `Content-Length`-framed LSP JSON-RPC message; returns `Ok(None)` on EOF.
pub fn read_lsp_message<R: BufRead>(reader: &mut R) -> io::Result<Option<Json>> {
    let mut content_length: Option<usize> = None;
    let mut header = String::new();
    let mut header_lines = 0usize;
    loop {
        header.clear();
        let n = reader.read_line(&mut header)?;
        if n == 0 {
            return Ok(None);
        }
        header_lines += 1;
        if header_lines > MAX_LSP_HEADER_LINES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "too many LSP header lines",
            ));
        }
        let trimmed = header.trim();
        if trimmed.is_empty() {
            if content_length.is_some() {
                break;
            }
            continue;
        }
        if let Some((k, v)) = trimmed.split_once(':')
            && k.eq_ignore_ascii_case("Content-Length")
        {
            content_length = Some(v.trim().parse::<usize>().map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid Content-Length `{v}`"),
                )
            })?);
        }
    }
    let len = content_length.ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, "missing Content-Length header")
    })?;
    if len > MAX_LSP_MESSAGE_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("LSP message exceeds limit ({len} > {MAX_LSP_MESSAGE_BYTES} bytes)"),
        ));
    }
    let mut body = vec![0u8; len];
    reader.read_exact(&mut body)?;
    serde_json::from_slice(&body)
        .map(Some)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

/// Writes one `Content-Length`-framed LSP JSON-RPC message.
pub fn write_lsp_message<W: Write>(writer: &mut W, msg: &Json) -> io::Result<()> {
    let bytes =
        serde_json::to_vec(msg).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    write!(writer, "Content-Length: {}\r\n\r\n", bytes.len())?;
    writer.write_all(&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(msg: &Json) -> Vec<u8> {
        let mut buf = Vec::new();
        write_lsp_message(&mut buf, msg).unwrap();
        buf
    }

    fn read_all(bytes: &[u8]) -> Vec<Json> {
        let mut cursor = io::Cursor::new(bytes);
        let mut out = Vec::new();
        while let Some(m) = read_lsp_message(&mut cursor).unwrap() {
            out.push(m);
        }
        out
    }

    #[test]
    fn lsp_end_to_end_diagnostics_hover_definition_symbols_and_completion() {
        let dir = std::env::temp_dir().join(format!("entelechy_lsp_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("kernels")).unwrap();

        let lib_path = dir.join("kernels/ops.ent");
        let lib_text = r#"/// Doubles a color channel.
fn boost(x: Float) -> Float {
    return mix(x, 1.0, 0.5);
}

/// Tint image kernel.
kernel demo.tint@1 {
    requires { field.write; }
    param gain: Float = 1.0;
    output result: Image;
    compute {
        return vec4(boost(gain), 0.25, 0.5, 1.0);
    }
}
"#;
        std::fs::write(&lib_path, lib_text).unwrap();

        let scene_path = dir.join("scene.esn");
        let scene_text = r#"use "kernels/ops.ent";

node img: demo.tint@1 {
    gain = 0.5;
    domain = vec2(16, 16);
}

output result <- img.result;
"#;
        std::fs::write(&scene_path, scene_text).unwrap();

        let scene_uri = path_to_uri(&scene_path);
        let lib_uri = path_to_uri(&lib_path);

        let mut input = Vec::new();
        // 1. initialize + initialized
        input.extend(frame(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {}
        })));
        input.extend(frame(&json!({
            "jsonrpc": "2.0",
            "method": "initialized",
            "params": {}
        })));
        // 2. didOpen clean scene.esn
        input.extend(frame(&json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": {
                "textDocument": {
                    "uri": scene_uri,
                    "languageId": "entelechy",
                    "version": 1,
                    "text": scene_text
                }
            }
        })));
        // 3. documentSymbol on scene.esn
        input.extend(frame(&json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "textDocument/documentSymbol",
            "params": { "textDocument": { "uri": scene_uri } }
        })));
        // 4. definition on `demo.tint@1` (line 2, col 12) -> jumps to kernels/ops.ent!
        input.extend(frame(&json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "textDocument/definition",
            "params": {
                "textDocument": { "uri": scene_uri },
                "position": { "line": 2, "character": 12 }
            }
        })));
        // 4b. definition on quoted `use "kernels/ops.ent";` (line 0, col 10)
        input.extend(frame(&json!({
            "jsonrpc": "2.0",
            "id": 31,
            "method": "textDocument/definition",
            "params": {
                "textDocument": { "uri": scene_uri },
                "position": { "line": 0, "character": 10 }
            }
        })));
        // 5. hover on `demo.tint@1` -> shows kernel signature + /// doc comment!
        input.extend(frame(&json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "textDocument/hover",
            "params": {
                "textDocument": { "uri": scene_uri },
                "position": { "line": 2, "character": 12 }
            }
        })));
        // 6. didOpen kernels/ops.ent + hover on builtin `mix` (line 2, col 12)
        input.extend(frame(&json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": {
                "textDocument": {
                    "uri": lib_uri,
                    "languageId": "entelechy",
                    "version": 1,
                    "text": lib_text
                }
            }
        })));
        input.extend(frame(&json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "textDocument/hover",
            "params": {
                "textDocument": { "uri": lib_uri },
                "position": { "line": 2, "character": 12 }
            }
        })));
        // 7. completion on `boo` -> suggests `boost`
        input.extend(frame(&json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "textDocument/completion",
            "params": {
                "textDocument": { "uri": lib_uri },
                "position": { "line": 11, "character": 25 }
            }
        })));
        // 8. didChange with broken unsaved buffer -> live diagnostic emitted!
        let broken = scene_text.replace("demo.tint@1", "demo.missing@1");
        input.extend(frame(&json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didChange",
            "params": {
                "textDocument": { "uri": scene_uri, "version": 2 },
                "contentChanges": [{ "text": broken }]
            }
        })));
        // 8b. didChange removing `use` -> codeAction offers quick-fix to restore it!
        let missing_use = scene_text.replace("use \"kernels/ops.ent\";\n\n", "");
        input.extend(frame(&json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didChange",
            "params": {
                "textDocument": { "uri": scene_uri, "version": 3 },
                "contentChanges": [{ "text": missing_use }]
            }
        })));
        input.extend(frame(&json!({
            "jsonrpc": "2.0",
            "id": 8,
            "method": "textDocument/codeAction",
            "params": {
                "textDocument": { "uri": scene_uri },
                "range": {
                    "start": { "line": 0, "character": 0 },
                    "end": { "line": 2, "character": 0 }
                }
            }
        })));
        // 9. shutdown + exit
        input.extend(frame(&json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "shutdown",
            "params": null
        })));
        input.extend(frame(&json!({
            "jsonrpc": "2.0",
            "method": "exit"
        })));

        let mut output = Vec::new();
        let mut server = LspServer::new(Vec::new());
        serve(&mut server, io::Cursor::new(&input), &mut output).unwrap();
        let responses = read_all(&output);

        // Verify initialize capabilities.
        let init = responses
            .iter()
            .find(|m| m.get("id") == Some(&json!(1)))
            .unwrap();
        assert_eq!(init["result"]["serverInfo"]["name"], "entelechy-lsp");

        // Verify initial scene.esn diagnostics are clean.
        let first_diag = responses
            .iter()
            .find(|m| {
                m.get("method") == Some(&json!("textDocument/publishDiagnostics"))
                    && m["params"]["uri"] == scene_uri
            })
            .unwrap();
        assert_eq!(first_diag["params"]["diagnostics"], json!([]));

        // Verify documentSymbol includes `img` node.
        let syms = responses
            .iter()
            .find(|m| m.get("id") == Some(&json!(2)))
            .unwrap();
        let sym_names: Vec<&str> = syms["result"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|s| s["name"].as_str())
            .collect();
        assert!(sym_names.contains(&"img"), "{sym_names:?}");

        // Verify go-to-definition jumps to kernels/ops.ent (both kernel ref and `use` string).
        let def = responses
            .iter()
            .find(|m| m.get("id") == Some(&json!(3)))
            .unwrap();
        assert_eq!(def["result"]["uri"], lib_uri);
        assert_eq!(def["result"]["range"]["start"]["line"], 6);
        let use_def = responses
            .iter()
            .find(|m| m.get("id") == Some(&json!(31)))
            .unwrap();
        assert_eq!(use_def["result"]["uri"], lib_uri);
        assert_eq!(use_def["result"]["range"]["start"]["line"], 0);

        // Verify hover on kernel shows signature and /// doc comment.
        let k_hover = responses
            .iter()
            .find(|m| m.get("id") == Some(&json!(4)))
            .unwrap();
        let k_md = k_hover["result"]["contents"]["value"].as_str().unwrap();
        assert!(k_md.contains("kernel demo.tint@1"), "{k_md}");
        assert!(k_md.contains("Tint image kernel."), "{k_md}");

        // Verify hover on builtin `mix`.
        let b_hover = responses
            .iter()
            .find(|m| m.get("id") == Some(&json!(5)))
            .unwrap();
        let b_md = b_hover["result"]["contents"]["value"].as_str().unwrap();
        assert!(b_md.contains("mix("), "{b_md}");

        // Verify completion contains `boost`.
        let comp = responses
            .iter()
            .find(|m| m.get("id") == Some(&json!(6)))
            .unwrap();
        let labels: Vec<&str> = comp["result"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|i| i["label"].as_str())
            .collect();
        assert!(labels.contains(&"boost"), "{labels:?}");

        // Verify live broken buffers produced non-empty diagnostics on scene_uri!
        let scene_diags: Vec<&Json> = responses
            .iter()
            .filter(|m| {
                m.get("method") == Some(&json!("textDocument/publishDiagnostics"))
                    && m["params"]["uri"] == scene_uri
            })
            .collect();
        assert!(
            scene_diags.len() >= 3,
            "expected 3 diagnostic passes: {scene_diags:#?}"
        );
        let missing_kernel_diags = scene_diags[1]["params"]["diagnostics"].as_array().unwrap();
        assert!(
            !missing_kernel_diags.is_empty(),
            "expected error diagnostic for missing kernel; responses = {responses:#?}"
        );
        assert!(
            missing_kernel_diags[0]["message"]
                .as_str()
                .unwrap()
                .contains("demo.missing@1"),
            "{missing_kernel_diags:#?}"
        );

        // Verify quick-fix codeAction offers adding `use "kernels/ops.ent";`!
        let actions = responses
            .iter()
            .find(|m| m.get("id") == Some(&json!(8)))
            .unwrap();
        let action_arr = actions["result"].as_array().unwrap();
        assert!(
            action_arr.iter().any(|a| {
                a["kind"] == "quickfix"
                    && a["title"]
                        .as_str()
                        .is_some_and(|t| t.contains("kernels/ops.ent"))
            }),
            "expected quickfix for missing use; got {action_arr:#?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn lsp_enforces_frame_cap_utf16_columns_ignored_dirs_and_broken_line_completion() {
        // 1. Oversized Content-Length is refused before allocation.
        let huge = format!("Content-Length: {}\r\n\r\n", MAX_LSP_MESSAGE_BYTES + 1);
        let err = read_lsp_message(&mut io::Cursor::new(huge.as_bytes())).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        // 2. UTF-16 positions handle non-BMP emoji (2 UTF-16 code units per char).
        // `// 🎨 demo.tint@1`:
        //  0:'/', 1:'/', 2:' ', 3..5:'🎨', 5:' ', 6..17:'demo.tint@1'
        let line = "// 🎨 demo.tint@1";
        assert_eq!(word_at(line, 0, 8).as_deref(), Some("demo.tint@1"));
        assert_eq!(word_prefix_at(line, 0, 10), "demo");

        // 3. `collect_dir_docs` skips `target/` and mid-edit broken syntax still
        // completes symbols from `use "..."` files.
        let dir =
            std::env::temp_dir().join(format!("entelechy_lsp_bounds_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("kernels")).unwrap();
        std::fs::create_dir_all(dir.join("target/debug")).unwrap();
        std::fs::write(
            dir.join("kernels/ops.ent"),
            "kernel demo.tint@1 {\n    requires { field.write; }\n    output result: Image;\n    compute { return vec4(1.0); }\n}\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("target/debug/ignored.ent"),
            "kernel demo.ignored@1 {\n    requires { field.write; }\n    output result: Image;\n    compute { return vec4(0.0); }\n}\n",
        )
        .unwrap();

        let scene_path = dir.join("scene.esn");
        let broken_typing = "use \"kernels/ops.ent\";\nnode x: demo.ti\n";
        std::fs::write(&scene_path, broken_typing).unwrap();

        let mut server = LspServer::new(Vec::new());
        let mut scanned = Vec::new();
        collect_dir_docs(server.store(), &dir, None, &mut scanned);
        assert!(
            !scanned
                .iter()
                .any(|(p, _)| p.to_string_lossy().contains("ignored.ent")),
            "target/ should be skipped during dir scan: {scanned:?}"
        );

        let scene_uri = path_to_uri(&scene_path);
        let _ = server.handle_message(&json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": {
                "textDocument": {
                    "uri": scene_uri,
                    "languageId": "entelechy",
                    "version": 1,
                    "text": broken_typing
                }
            }
        }));
        let comp = server.completion(&scene_path, 1, 15);
        let labels: Vec<&str> = comp
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|i| i["label"].as_str())
            .collect();
        assert!(
            labels.contains(&"demo.tint@1"),
            "mid-edit broken buffer should still complete imported kernels: {labels:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
