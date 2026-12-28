//! Domain-grouped internal state structs owned by [`Inspector`], keeping
//! `CAPSULE`, `GRAPH`, `DEBUG`, `SESSION`, `Solve`, `Search`, and `Dock`
//! state boundaries explicit instead of flat-packing 116 fields on one struct.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use entelechy_kernel::clock::Moment;

use super::capsule_tab::{CapsuleSnapshotCache, CapsuleTreeSearchCache};
use super::code_editor::CodeEditor;
use super::code_view::{CodeLayoutCache, CodeSearchCache};
use super::graph_tab::KernelViewCache;
use super::param_popovers::ParamPopover;
use super::proof_cache::ProofCache;
use super::types::{
    ConsoleLine, GraphDrag, GraphPaneMode, InspectorDock, PaneCollapse, ParamInlineEdit,
    ProtocolEvent, ScrubDrag, StreamEntry,
};
use super::{ConsoleLineKind, MAX_CONSOLE_LINES, MAX_PROTOCOL_EVENTS, SceneParamUiMap};

/// Docked/floating drawer geometry and per-tab split ratios.
#[derive(Debug)]
pub(super) struct DockGeometryState {
    pub(super) side_w_logical: f32,
    pub(super) bottom_h_logical: Option<f32>,
    pub(super) float_w_logical: f32,
    pub(super) float_h_logical: f32,
    pub(super) float_pos_logical: Option<(f32, f32)>,
    pub(super) capsule_split_ratio: f32,
    pub(super) graph_split_ratio: f32,
    pub(super) debug_split_ratio: f32,
    pub(super) session_split_ratio: f32,
    pub(super) portrait_auto_folded: bool,
}

impl Default for DockGeometryState {
    fn default() -> Self {
        Self {
            side_w_logical: 364.0,
            bottom_h_logical: None,
            float_w_logical: 384.0,
            float_h_logical: 460.0,
            float_pos_logical: None,
            capsule_split_ratio: 0.31,
            graph_split_ratio: 0.54,
            debug_split_ratio: 0.52,
            session_split_ratio: 0.52,
            portrait_auto_folded: false,
        }
    }
}

/// Unified Studio Search bar state (`Ctrl/Cmd+F`).
#[derive(Debug, Default)]
pub(super) struct SearchUiState {
    pub(super) open: bool,
    pub(super) focused: bool,
    pub(super) query: String,
    pub(super) cursor: usize,
    pub(super) match_idx: usize,
}

/// O(1) cached active kernel/node block span `(edit_rev, target_sig, range)`.
pub(super) type KernelFocusCache = (u64, u64, Option<(usize, usize)>);

/// `GRAPH` Houdini parameter/kernel/tool pane state and caches.
#[derive(Debug, Default)]
pub(super) struct GraphUiState {
    pub(super) drag: Option<GraphDrag>,
    pub(super) params_collapsed: bool,
    pub(super) canvas_collapsed: bool,
    pub(super) tool_solo: bool,
    pub(super) prev_dock_before_solo: Option<InspectorDock>,
    pub(super) last_wheel: Option<Moment>,
    pub(super) last_preview_node: Option<String>,
    pub(super) pane_mode: GraphPaneMode,
    pub(super) param_scroll: usize,
    pub(super) kernel_scroll: usize,
    pub(super) kernel_view_cache: Option<Arc<KernelViewCache>>,
    /// True when `GRAPH -> [kernel]` is actively mounting the shared `CodeEditor`.
    pub(super) kernel_editing: bool,
    /// Selected graph node ID when inline `GRAPH -> [kernel]` edit began (`None` = root scene).
    pub(super) kernel_edit_target: Option<String>,
    /// O(1) cached active kernel/node block span `(edit_rev, target_sig, range)` for gutter focus.
    pub(super) kernel_focus_cache: Option<KernelFocusCache>,
    /// Double-click tracker on read-only `GRAPH -> [kernel]` code pane to enter inline edit.
    pub(super) last_kernel_view_click: Option<(Moment, u32, u32)>,
    pub(super) proof_cache: ProofCache,
    pub(super) scene_param_ui_cache: Option<(usize, u64, SceneParamUiMap)>,
    pub(super) scrub: Option<ScrubDrag>,
    pub(super) param_edit: Option<ParamInlineEdit>,
    pub(super) param_popover: Option<ParamPopover>,
    pub(super) folded_param_groups: BTreeSet<String>,
    pub(super) expanded_records: BTreeSet<String>,
    pub(super) param_ai_touch: BTreeMap<String, Moment>,
}

/// `CAPSULE` Living X-Ray tree, source viewer, code editor, and caches.
#[derive(Debug, Default)]
pub(super) struct CapsuleUiState {
    pub(super) selected_item: Option<String>,
    pub(super) universe: Option<String>,
    pub(super) tree_scroll: usize,
    pub(super) view_scroll: usize,
    pub(super) tree_collapsed: bool,
    pub(super) view_collapsed: bool,
    pub(super) folded_groups: BTreeSet<u8>,
    pub(super) cache: Option<Arc<CapsuleSnapshotCache>>,
    pub(super) editor: Option<CodeEditor>,
    /// Per-file unsaved editor drafts preserved while peeking at other capsule files.
    pub(super) drafts: BTreeMap<String, CodeEditor>,
    /// True while dragging with left mouse button inside `CodeEditor` to select text.
    pub(super) editor_selecting: bool,
    /// Click streak tracker `(moment, x, y, count)` for double/triple-click selection.
    pub(super) last_editor_click: Option<(Moment, u32, u32, u8)>,
    /// Double-click tracker on read-only `CAPSULE` source pane to enter live edit at that line.
    pub(super) last_code_view_click: Option<(Moment, u32, u32)>,
    /// Double-click tracker on writable `CAPSULE` file-tree rows.
    pub(super) last_tree_click: Option<(Moment, String)>,
    pub(super) tree_search_cache: Option<Arc<CapsuleTreeSearchCache>>,
    pub(super) code_layout_cache: Option<Arc<CodeLayoutCache>>,
    pub(super) code_search_cache: Option<Arc<CodeSearchCache>>,
    /// Per-document (`content_hash`) set of folded top-level block `start_line`s.
    pub(super) folded_blocks: BTreeMap<u64, BTreeSet<usize>>,
    pub(super) count_cache: usize,
}

/// `DEBUG` telemetry tab state (preview picker, split collapse, frame wave ring).
#[derive(Debug, Default)]
pub(super) struct DebugUiState {
    pub(super) preview_scroll: usize,
    pub(super) preview_images_only: bool,
    pub(super) collapse: PaneCollapse,
    pub(super) frame_wave: crate::probe::FrameWave,
}

/// Frosted Multiverse x Adjoint `:solve` Basin Card state.
#[derive(Debug, Default)]
pub(super) struct SolveUiState {
    /// Latest live `:solve` or MCP `op: "solve"` Multiverse x Adjoint snapshot.
    pub(super) snapshot: Option<Arc<crate::solve_ui::SolveSnapshot>>,
    /// Whether the frosted Solve Basin Card is folded to a single header strip.
    pub(super) collapsed: bool,
}

/// `SESSION` Human x AI co-creation stream, protocol feed, and command console state.
#[derive(Debug)]
pub(super) struct SessionUiState {
    pub(super) collapse: PaneCollapse,
    pub(super) protocol_events: VecDeque<ProtocolEvent>,
    pub(super) protocol_seq: u64,
    pub(super) protocol_ok_count: u64,
    pub(super) protocol_err_count: u64,
    pub(super) selected_event: Option<u64>,
    pub(super) selected_mention: Option<u64>,
    pub(super) detail_scroll: usize,
    pub(super) mention_cache: Vec<entelechy_stage::attention::MentionRecord>,
    pub(super) stream: VecDeque<StreamEntry>,
    pub(super) cmd_focused: bool,
    pub(super) cmd_input: String,
    pub(super) cmd_cursor: usize,
    pub(super) cmd_history: Vec<String>,
    pub(super) cmd_history_pos: Option<usize>,
    pub(super) cmd_lines: VecDeque<ConsoleLine>,
    pub(super) cmd_scroll_from_bottom: usize,
    pub(super) cmd_selected: usize,
    pub(super) cmd_suggest_scroll: usize,
    pub(super) cmd_navigated: bool,
    pub(super) cmd_catalog_forced: bool,
    pub(super) cmd_popup_dismissed: bool,
    pub(super) cmd_suggestions: Vec<crate::cmd::CommandSuggestion>,
    pub(super) seen_mention_ids: Vec<u64>,
    pub(super) cached_online_agents: Vec<String>,
    pub(super) has_working_agent: bool,
    /// Focused Multiverse branch currently mirrored by `SESSION`.
    pub(super) universe: Option<String>,
    /// When false (default), multi-universe `SESSION` follows the focused
    /// universe just like `GRAPH` and `DEBUG`; when true, shows all universes.
    pub(super) scope_all: bool,
}

impl Default for SessionUiState {
    fn default() -> Self {
        let greeting = ConsoleLine {
            kind: ConsoleLineKind::Info,
            text: "human x ai session · @agent <msg>, cmd, { json, or tab".to_owned(),
            universe: None,
        };
        let mut cmd_lines = VecDeque::with_capacity(MAX_CONSOLE_LINES);
        cmd_lines.push_back(greeting.clone());
        let mut stream = VecDeque::with_capacity(MAX_CONSOLE_LINES + MAX_PROTOCOL_EVENTS);
        stream.push_back(StreamEntry::Console(greeting));
        Self {
            collapse: PaneCollapse::None,
            protocol_events: VecDeque::with_capacity(MAX_PROTOCOL_EVENTS),
            protocol_seq: 0,
            protocol_ok_count: 0,
            protocol_err_count: 0,
            selected_event: None,
            selected_mention: None,
            detail_scroll: 0,
            mention_cache: Vec::new(),
            stream,
            cmd_focused: false,
            cmd_input: String::new(),
            cmd_cursor: 0,
            cmd_history: Vec::new(),
            cmd_history_pos: None,
            cmd_lines,
            cmd_scroll_from_bottom: 0,
            cmd_selected: 0,
            cmd_suggest_scroll: 0,
            cmd_navigated: false,
            cmd_catalog_forced: false,
            cmd_popup_dismissed: false,
            cmd_suggestions: Vec::new(),
            seen_mention_ids: Vec::new(),
            cached_online_agents: Vec::new(),
            has_working_agent: false,
            universe: None,
            scope_all: false,
        }
    }
}
