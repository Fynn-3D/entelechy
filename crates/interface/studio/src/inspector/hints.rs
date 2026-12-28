//! Dynamic Blender/Houdini-style bottom Hint status bar.
//!
//! Resolves the currently hovered [`super::HitTarget`] (including live hovered
//! nodes inside the `GRAPH` canvas) into a crisp two-tone status hint:
//! `[ACCENT BADGE] · description & shortcut`. When idle, falls back cleanly to
//! concise per-tab navigation shortcuts.

use entelechy_session::Session;
use entelechy_stage::hud;

use crate::graph_canvas::{GraphLayoutMode, GraphNodeKind};

use super::icons::{StudioIcon, draw_icon};
use super::render::draw_tapered_v;
use super::{
    DockBlend, GraphPaneMode, HitTarget, Inspector, InspectorDock, InspectorFrameInfo,
    InspectorTab, PaneCollapse, Rect, ResizeEdge, ScrollKind, SplitterKind,
};

/// Resolved two-tone content for the bottom Hint bar.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct FooterHint {
    /// Short uppercase/instrument accent tag (e.g. `FIT`, `LABELS ON`, `SIM`).
    pub(super) badge: String,
    /// Concise human-readable description + shortcut or command.
    pub(super) detail: String,
    /// True when actively describing a hovered control or editing state.
    pub(super) active: bool,
}

impl FooterHint {
    pub(super) fn active(badge: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            badge: badge.into(),
            detail: detail.into(),
            active: true,
        }
    }

    fn idle(badge: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            badge: badge.into(),
            detail: detail.into(),
            active: false,
        }
    }
}

impl Inspector {
    /// Computes the contextual bottom Hint bar message for the current focus
    /// and mouse hover state.
    pub(super) fn resolve_footer_hint(
        &self,
        session: &Session,
        info: &InspectorFrameInfo,
    ) -> FooterHint {
        // Active inline typing modes take priority over ambient idle text,
        // while still letting explicit button hovers explain themselves.
        if let Some(resize) = self.panel_resize
            && resize.collapse_imminent
        {
            return FooterHint::active(
                "COLLAPSE",
                "keep pulling past edge to collapse Studio · release to keep",
            );
        }

        if let Some((hx, hy)) = self.hover_pos
            && let Some(pop_hint) = self.popover_hover_hint(hx, hy)
        {
            return pop_hint;
        }
        let hovered = self
            .hover_pos
            .and_then(|(hx, hy)| self.layout.hit_test(hx, hy));

        if let Some(target) = hovered
            && let Some(hint) = self.hint_for_target(target, session, info)
        {
            return hint;
        }

        if self.graph.wire_cut().is_some() {
            let n = self.graph.wire_cut_intersections().len();
            return FooterHint::active(
                "KNIFE CUT",
                format!("release right-button to cut {n} crossed wire(s) · esc cancel"),
            );
        }

        if let Some(edge) = self.graph.splice_target() {
            return FooterHint::active(
                "SPLICE",
                format!(
                    "release to insert node into {}.{} -> {}.{}",
                    edge.from_node, edge.from_port, edge.to_node, edge.to_port
                ),
            );
        }

        if self.graph.box_select().is_some() {
            return FooterHint::active(
                "BOX SELECT",
                "drag across nodes to multi-select (hold Shift to add) · esc cancel",
            );
        }

        if self.graph.picker().is_some() {
            return FooterHint::active(
                "ADD NODE",
                "type to filter · up/dn pick · enter place · esc cancel",
            );
        }

        if let Some(drag) = self.graph.wire_drag() {
            let detail = match &drag.snap_target {
                Some(t) => format!(
                    "release to wire {}.{} -> {}.{} ({})",
                    drag.anchor_node, drag.anchor_port, t.node_id, t.port, t.ty
                ),
                None => format!(
                    "drag from {}.{} ({}) · drop on compatible socket or empty space to add node · esc cancel",
                    drag.anchor_node, drag.anchor_port, drag.anchor_ty
                ),
            };
            return FooterHint::active("WIRE", detail);
        }

        if self.search.focused {
            return match self.tab {
                InspectorTab::Capsule | InspectorTab::Graph => FooterHint::active(
                    "FIND",
                    "type query · enter next · shift+enter prev · esc close",
                ),
                InspectorTab::Debug | InspectorTab::Session => {
                    FooterHint::active("FILTER", "type to narrow list · esc close")
                }
            };
        }

        if self.graph_ui.param_edit.is_some() {
            return FooterHint::active("EDIT", "type value · enter apply · esc cancel");
        }

        if self.is_code_editor_active() {
            return FooterHint::active(
                if self.tab == InspectorTab::Graph {
                    "KERNEL EDIT"
                } else {
                    "LIVE EDIT"
                },
                "Ctrl+S hot-swap · Ctrl+F find · Ctrl+/ comment · Alt+↑/↓ move · Esc exit",
            );
        }

        match self.tab {
            InspectorTab::Capsule => FooterHint::idle(
                "CAPSULE",
                "ctrl+f find · click v/> fold · wheel scroll · f12 hide",
            ),
            InspectorTab::Graph => {
                let sel_n = self.graph.selected_set().len();
                if sel_n > 1 {
                    FooterHint::active(
                        format!("{sel_n} SELECTED"),
                        "drag move all · ctrl+d duplicate · ctrl+c/v copy · f focus · del delete",
                    )
                } else if self.touch_mode {
                    FooterHint::idle(
                        "TOUCH GRAPH",
                        "drag pan · pinch zoom · hold menu · drag port wire · tap [+] add",
                    )
                } else if self.graph_ui.params_collapsed {
                    FooterHint::idle(
                        "GRAPH",
                        "drag box-select · mid/space pan · tab add · ctrl+d dup · ctrl+rdrag cut",
                    )
                } else {
                    FooterHint::idle(
                        "GRAPH",
                        "drag box-select · mid/space pan · tab add · ctrl+d dup · del bypass",
                    )
                }
            }
            InspectorTab::Debug => FooterHint::idle(
                "DEBUG",
                "ctrl+f filter preview · click hotspot inspect · click node preview",
            ),
            InspectorTab::Session => {
                if self.cmd_popup_visible() {
                    FooterHint::active("CMD", "enter run · tab/right fill · up/dn pick · esc hide")
                } else if self.session_ui.cmd_focused {
                    FooterHint::active(
                        "INPUT",
                        "type command or @agent · tab catalog · ctrl+f filter · esc",
                    )
                } else {
                    FooterHint::idle(
                        "SESSION",
                        "click input command/@agent · ctrl+f filter · drag header dock",
                    )
                }
            }
        }
    }

    fn hint_for_target(
        &self,
        target: &HitTarget,
        session: &Session,
        info: &InspectorFrameInfo,
    ) -> Option<FooterHint> {
        Some(match target {
            HitTarget::ToggleCollapsed => {
                FooterHint::active("COLLAPSE", "fold Studio into edge pill · F12")
            }
            HitTarget::ToggleMaximize => FooterHint::active(
                if self.maximized { "RESTORE" } else { "MAX" },
                "toggle full-window Studio layout · :dock max",
            ),
            HitTarget::ToggleDockBlend => match self.dock_blend {
                DockBlend::Overlay => FooterHint::active(
                    "OVERLAY DOCK",
                    "Player stays 100% full-viewport under glass Studio (click for split) · Ctrl+Shift+\\ · :dock split",
                ),
                DockBlend::Split => FooterHint::active(
                    "SPLIT DOCK",
                    "2-pane split shrinks Player beside Studio (click for overlay) · Ctrl+Shift+\\ · :dock overlay",
                ),
            },
            HitTarget::CycleTheme => FooterHint::active(
                format!("THEME · {}", self.theme.label().to_ascii_uppercase()),
                "cycle Studio skin (soul / dark / anime / blender) · :theme",
            ),
            HitTarget::GlassOpacity => {
                let pct = (self.glass_opacity * 100.0).round() as u32;
                FooterHint::active(
                    format!("OPACITY · {pct}%"),
                    "drag or scroll wheel to adjust glass opacity · right-click resets (20%) · :opacity",
                )
            }
            HitTarget::SetDock(mode) => FooterHint::active(
                format!("DOCK · {}", mode.label().to_ascii_uppercase()),
                match mode {
                    InspectorDock::Left => "snap Studio to left edge · :dock left",
                    InspectorDock::Bottom => "snap Studio to bottom edge · :dock bottom",
                    InspectorDock::Right => "snap Studio to right edge · :dock right",
                    InspectorDock::Float => {
                        "detach Studio as draggable floating window · :dock float"
                    }
                },
            ),
            HitTarget::HeaderDrag => FooterHint::active(
                "HEADER",
                "drag to float or snap to Left / Bottom / Right edge",
            ),
            HitTarget::ResizeEdge(edge) => FooterHint::active(
                "RESIZE",
                match edge {
                    ResizeEdge::Left | ResizeEdge::Right => {
                        "drag edge horizontally to resize · pull past outer edge to collapse"
                    }
                    ResizeEdge::Top => {
                        "drag top edge vertically to resize · pull past bottom edge to collapse"
                    }
                    ResizeEdge::BottomRight => "drag corner to resize floating window",
                },
            ),
            HitTarget::Tab(tab) => match tab {
                InspectorTab::Capsule => FooterHint::active(
                    "CAPSULE",
                    "browse project sources, .ent kernels, .esn graph, and sealed manifest",
                ),
                InspectorTab::Graph => FooterHint::active(
                    "GRAPH",
                    "interactive 4-mode node graph, live params, and kernel inspector",
                ),
                InspectorTab::Debug => FooterHint::active(
                    "DEBUG",
                    "frame telemetry, GPU hotspots, and live node preview picker",
                ),
                InspectorTab::Session => FooterHint::active(
                    "SESSION",
                    "command bar, @agent timeline, and Creation Protocol stream",
                ),
            },
            HitTarget::ToggleSearch => FooterHint::active(
                if self.search.open { "FIND ON" } else { "FIND" },
                "search files, graph nodes, previews, or timeline · Ctrl+F",
            ),
            HitTarget::SearchInputBox => FooterHint::active(
                "SEARCH",
                "click to type · enter next · shift+enter prev · esc",
            ),
            HitTarget::SearchPrev => {
                FooterHint::active("PREV", "jump to previous match · Shift+Enter")
            }
            HitTarget::SearchNext => FooterHint::active("NEXT", "jump to next match · Enter"),
            HitTarget::CloseSearch => FooterHint::active("CLOSE", "dismiss search bar · Esc"),
            HitTarget::ActionFork => FooterHint::active(
                "FORK",
                "clone verified .entc capsule into a writable local session · :fork",
            ),
            HitTarget::ToggleCapsuleTree => FooterHint::active(
                if self.capsule_ui.tree_collapsed {
                    "CAPSULE"
                } else {
                    "HIDE TREE"
                },
                "expand or collapse the capsule sidebar",
            ),
            HitTarget::ToggleCapsuleGroup(gid) => {
                let gname = match gid {
                    0 => "SCENE",
                    1 => "KERNELS",
                    2 => "DATA",
                    3 => "REPLAYS",
                    4 => "ASSETS",
                    _ => "GROUP",
                };
                FooterHint::active(gname, "click category header to fold or expand items")
            }
            HitTarget::SelectCapsuleItem(rel) => {
                let lower = rel.to_ascii_lowercase();
                let (kind_badge, kind_desc) =
                    if lower == "capsule.manifest" || lower.ends_with(".entc") {
                        ("PQ SEAL", "post-quantum capsule manifest & lineage")
                    } else if lower.ends_with(".esn") {
                        ("SCENE", "declarative scene graph (.esn)")
                    } else if lower.ends_with(".ent") {
                        ("KERNEL", "compiled law source (.ent)")
                    } else if lower.ends_with(".field") {
                        ("FIELD", "typed numeric field asset (.field)")
                    } else if lower.ends_with(".csv")
                        || lower.ends_with(".json")
                        || lower.ends_with(".txt")
                    {
                        ("DATA", "structured project data")
                    } else if lower.ends_with(".replay") {
                        ("REPLAY", "declarative input & assertion test (.replay)")
                    } else {
                        ("ASSET", "bundled media or binary asset")
                    };
                FooterHint::active(kind_badge, format!("{rel} · {kind_desc}"))
            }
            HitTarget::CopyCapsuleItem => {
                FooterHint::active("COPY", "copy entire document source to clipboard")
            }
            HitTarget::CapsuleStartEdit => FooterHint::active(
                "LIVE EDIT",
                "edit .ent / .esn / .csv / .json / .txt in place with live diff and Ctrl+S hot-swap",
            ),
            HitTarget::CapsuleApplyEdit => FooterHint::active(
                "HOT-SWAP",
                "compile, validate, and atomically swap into live world (Ctrl+S)",
            ),
            HitTarget::CapsuleRevertEdit => {
                FooterHint::active("REVERT", "discard unsaved edits and restore live document")
            }
            HitTarget::CapsuleCloseEdit => {
                FooterHint::active("EXIT EDIT", "return to read-only X-Ray code viewer (Esc)")
            }
            HitTarget::CapsuleEditorDiagnostic => FooterHint::active(
                "JUMP ERROR",
                "click diagnostic ribbon to center caret on compiler error location",
            ),
            HitTarget::CapsuleEditorArea => FooterHint::active(
                "LIVE EDITOR",
                "drag select · 2x/3x click · Ctrl+S apply · Ctrl+F find · Ctrl+/ comment · Alt+↑/↓ move",
            ),
            HitTarget::ToggleCodeFold { .. } => {
                FooterHint::active("FOLD", "click gutter arrow to fold or expand this block")
            }
            HitTarget::ToggleCodeFoldAll(hash) => {
                let (_, all_folded) = self.code_fold_status(*hash);
                FooterHint::active(
                    if all_folded { "UNFOLD ALL" } else { "FOLD ALL" },
                    "collapse or expand all top-level functions and node blocks",
                )
            }
            HitTarget::CapsuleTreeArea => FooterHint::active(
                "CAPSULE",
                "click file to inspect · click group header to fold",
            ),
            HitTarget::CapsuleContentArea => FooterHint::active(
                "SOURCE",
                "wheel scroll · click v/> fold · double-click line to live edit · ctrl+f find",
            ),
            HitTarget::GraphLayout(mode) => match mode {
                GraphLayoutMode::Nebula => FooterHint::active(
                    "NEBULA",
                    "spiral galaxy star constellation layout · :graph nebula",
                ),
                GraphLayoutMode::Ring => {
                    FooterHint::active("RING", "concentric topological orbit layout · :graph ring")
                }
                GraphLayoutMode::Flow => FooterHint::active(
                    "FLOW",
                    "left-to-right engineering DAG flow cards · :graph flow",
                ),
                GraphLayoutMode::Seed => FooterHint::active(
                    "SEED",
                    "bottom-to-top Living Seed vertical DAG · :graph seed",
                ),
            },
            HitTarget::GraphToggleLabels => FooterHint::active(
                if self.graph.show_labels() {
                    "LABELS ON"
                } else {
                    "LABELS OFF"
                },
                "show/hide node names across all 4 modes (hover always shows) · :graph labels",
            ),
            HitTarget::GraphToggleGroups => FooterHint::active(
                if self.graph.has_collapsed_groups() {
                    "GROUPS ON"
                } else {
                    "GROUPS"
                },
                "collapse or expand dotted-prefix node subgraphs",
            ),
            HitTarget::GraphFit => {
                FooterHint::active("FIT VIEW", "center and frame entire graph · :graph fit")
            }
            HitTarget::BackdropReset => FooterHint::active(
                "BACKDROP",
                "click or Alt+Home to reset Player backdrop · Alt+Mid-Drag pan · Alt+Wheel zoom",
            ),
            HitTarget::GraphAddNode => FooterHint::active(
                "ADD NODE",
                "browse Catalog Kernels & preset graphs to place on canvas · Tab / Shift+A",
            ),
            HitTarget::GraphUndo => FooterHint::active(
                "UNDO",
                self.graph
                    .undo_summary()
                    .map(|s| format!("undo {s} · Ctrl+Z"))
                    .unwrap_or_else(|| "undo last graph edit · Ctrl+Z".to_owned()),
            ),
            HitTarget::GraphRedo => FooterHint::active(
                "REDO",
                self.graph
                    .redo_summary()
                    .map(|s| format!("redo {s} · Ctrl+Shift+Z"))
                    .unwrap_or_else(|| "redo graph edit · Ctrl+Shift+Z".to_owned()),
            ),
            HitTarget::GraphDeleteSelected => FooterHint::active(
                "DELETE",
                "remove selected node (auto-bypasses matching upstream wire when possible) · Del",
            ),
            HitTarget::GraphCanvas => {
                if let Some(drag) = self.graph.wire_drag() {
                    let msg = match &drag.snap_target {
                        Some(t) => format!(
                            "snap {}.{} -> {}.{} ({}) · release to connect",
                            drag.anchor_node, drag.anchor_port, t.node_id, t.port, t.ty
                        ),
                        None => format!(
                            "wiring {}.{} ({}) · drop on glowing socket or blank canvas to add node",
                            drag.anchor_node, drag.anchor_port, drag.anchor_ty
                        ),
                    };
                    FooterHint::active("WIRE", msg)
                } else if let Some(hp) = self.graph.hovered_port() {
                    let dir = match hp.direction {
                        crate::graph_canvas::PortDirection::Input => "in",
                        crate::graph_canvas::PortDirection::Output => "out",
                    };
                    FooterHint::active(
                        format!("PORT · {}", hp.port.to_ascii_uppercase()),
                        format!(
                            "{}.{} [{dir} : {}] · drag to wire · right-click options",
                            hp.node_id, hp.port, hp.ty
                        ),
                    )
                } else if let Some(hov_id) = self.graph.hovered() {
                    if let Some(detail) =
                        self.graph
                            .inspect_node(session, hov_id, &info.stats.busiest_nodes)
                    {
                        let meta = match detail.kind {
                            GraphNodeKind::Node => {
                                let k = detail.kernel.as_deref().unwrap_or("kernel");
                                let doc_pfx = detail
                                    .doc
                                    .as_deref()
                                    .map(|d| format!("{d} · "))
                                    .unwrap_or_default();
                                if let Some(ms) = detail.gpu_ms {
                                    format!(
                                        "{doc_pfx}{k} ({ms:.2}ms) · click inspect · dbl-click pv · right-click menu"
                                    )
                                } else {
                                    format!("{doc_pfx}{k} · click inspect · dbl-click pv · right-click menu")
                                }
                            }
                            GraphNodeKind::Draft => {
                                let k = detail.kernel.as_deref().unwrap_or("draft");
                                let doc_pfx = detail
                                    .doc
                                    .as_deref()
                                    .map(|d| format!("{d} · "))
                                    .unwrap_or_default();
                                format!("{doc_pfx}{k} · draft · wire remaining inputs to activate")
                            }
                            GraphNodeKind::Subgraph => format!(
                                "subgraph ({} nodes) · click inspect · dbl-click expand",
                                detail.child_nodes.len()
                            ),
                            GraphNodeKind::Input => {
                                "external input · drag socket to wire · click inspect".to_owned()
                            }
                            GraphNodeKind::Output => {
                                "scene output · drop output wire here to switch display · dbl-click final view".to_owned()
                            }
                        };
                        FooterHint::active(detail.id.to_ascii_uppercase(), meta)
                    } else {
                        FooterHint::active(
                            hov_id.to_ascii_uppercase(),
                            "click inspect · dbl-click preview · drag move",
                        )
                    }
                } else if let Some(he) = self.graph.hovered_edge() {
                    FooterHint::active(
                        "WIRE",
                        format!(
                            "{}.{} -> {}.{} · Del or right-click disconnect",
                            he.from_node, he.from_port, he.to_node, he.to_port
                        ),
                    )
                } else if let (Some(bounds), Some((hx, hy))) = (self.layout.bounds, self.hover_pos)
                    && self
                        .graph
                        .hit_test_hud_fit(hx.saturating_sub(bounds.x), hy.saturating_sub(bounds.y))
                {
                    FooterHint::active("FIT VIEW", "click to frame entire Node Graph · F")
                } else {
                    FooterHint::active(
                        "CANVAS",
                        "drag box-select · mid/space pan · Alt+drag grid-snap · tab add · ctrl+rdrag cut",
                    )
                }
            }
            HitTarget::PaneSplitter { kind, .. } => FooterHint::active(
                "SPLIT",
                match kind {
                    SplitterKind::Graph => {
                        "drag to resize or snap-fold either pane · dbl-click fold params"
                    }
                    SplitterKind::Capsule => {
                        "drag to resize or snap-fold either pane · dbl-click reset"
                    }
                    SplitterKind::Debug => {
                        "drag to resize or snap-fold either pane · dbl-click reset"
                    }
                    SplitterKind::Session => {
                        "drag to resize or snap-fold either pane · dbl-click reset"
                    }
                },
            ),
            HitTarget::SplitterFold { kind, side } => {
                let (tag, body) = match (kind, *side) {
                    (SplitterKind::Graph, PaneCollapse::First) => {
                        ("SOLO PARAMS", "fold Node Graph to edge · full-width Params")
                    }
                    (SplitterKind::Graph, PaneCollapse::Second) => {
                        ("SOLO GRAPH", "fold Params to edge · full-width Node Graph")
                    }
                    (SplitterKind::Graph, PaneCollapse::None) => {
                        ("RESTORE", "restore split Node Graph + Params view")
                    }
                    (SplitterKind::Capsule, PaneCollapse::First) => {
                        ("SOLO SOURCE", "fold file tree to edge · full-width source")
                    }
                    (SplitterKind::Capsule, PaneCollapse::Second) => {
                        ("SOLO TREE", "fold source viewer to edge · full-width tree")
                    }
                    (SplitterKind::Capsule, PaneCollapse::None) => {
                        ("RESTORE", "restore split file tree + source view")
                    }
                    (SplitterKind::Debug, PaneCollapse::First) => (
                        "SOLO PREVIEW",
                        "fold telemetry to edge · full-width preview list",
                    ),
                    (SplitterKind::Debug, PaneCollapse::Second) => (
                        "SOLO TELEMETRY",
                        "fold preview list to edge · full-width telemetry",
                    ),
                    (SplitterKind::Debug, PaneCollapse::None) => {
                        ("RESTORE", "restore split telemetry + preview view")
                    }
                    (SplitterKind::Session, PaneCollapse::First) => (
                        "SOLO DETAIL",
                        "fold stream to edge · full-width detail viewer",
                    ),
                    (SplitterKind::Session, PaneCollapse::Second) => (
                        "SOLO STREAM",
                        "fold detail to edge · full-width live stream",
                    ),
                    (SplitterKind::Session, PaneCollapse::None) => {
                        ("RESTORE", "restore split stream + detail view")
                    }
                };
                FooterHint::active(tag, body)
            }
            HitTarget::ToggleGraphParams => FooterHint::active(
                if self.graph_ui.params_collapsed {
                    "SHOW PANE"
                } else {
                    "HIDE PANE"
                },
                "fold or unfold contextual Params / Kernel inspector · :graph params",
            ),
            HitTarget::ToggleGraphCanvasSolo => FooterHint::active(
                if self.graph_ui.canvas_collapsed {
                    "SHOW GRAPH"
                } else {
                    "TOOL SOLO"
                },
                if self.graph_ui.canvas_collapsed {
                    "restore full Node Graph + Inspector split view"
                } else {
                    "hide Node Graph into a slim right-edge Tool Palette (zero canvas overlap)"
                },
            ),
            HitTarget::SetGraphPane(mode) => match mode {
                GraphPaneMode::Params => {
                    FooterHint::active("PARAMS", "edit live scene & node parameters in real time")
                }
                GraphPaneMode::Tool => FooterHint::active(
                    "TOOL",
                    "interactive tool workbench: toggles, swatches, steppers & state reset · :graph tool",
                ),
                GraphPaneMode::Kernel => FooterHint::active(
                    "KERNEL",
                    "inspect selected node's live .ent law source · :graph kernel",
                ),
            },
            HitTarget::CopySelectedKernel => {
                FooterHint::active("COPY", "copy active .ent kernel source to clipboard")
            }
            HitTarget::OpenCapsuleItem(rel) => {
                FooterHint::active("OPEN", format!("jump to {rel} inside CAPSULE tab"))
            }
            HitTarget::GraphStartKernelEdit => FooterHint::active(
                "LIVE EDIT",
                "edit this kernel law in place with live diff and Ctrl+S atomic hot-swap (or double-click code)",
            ),
            HitTarget::GraphKernelArea => {
                if self
                    .graph_ui
                    .kernel_view_cache
                    .as_ref()
                    .is_some_and(|k| k.inline_editable)
                {
                    FooterHint::active(
                        "KERNEL",
                        "wheel scroll · click v/> fold · double-click line to live edit · ctrl+f find",
                    )
                } else {
                    let ro = self
                        .graph_ui
                        .kernel_view_cache
                        .as_ref()
                        .and_then(|k| k.readonly_tag)
                        .unwrap_or("read-only");
                    FooterHint::active(
                        format!("KERNEL · {}", ro.to_ascii_uppercase()),
                        "read-only law · wheel scroll · click v/> fold · ctrl+f find",
                    )
                }
            }
            HitTarget::GraphSelectNode(None) => FooterHint::active(
                "ALL PARAMS",
                "clear node focus and show all scene parameters",
            ),
            HitTarget::GraphSelectNode(Some(id)) => {
                FooterHint::active("NODE", format!("focus {id} in Node Graph and inspector"))
            }
            HitTarget::GraphExpandGroup(pfx) => FooterHint::active(
                "EXPAND",
                format!("expand subgraph {pfx}.* into individual stars"),
            ),
            HitTarget::ProveNode(id) => FooterHint::active(
                "PROVE",
                format!("run static interval proof on `{id}` (finite, div0, bounds) · :prove"),
            ),
            HitTarget::OptimizeNode(id) => FooterHint::active(
                "E-GRAPH OPT",
                format!(
                    "E-Graph optimize `{id}` with formal equivalence proof & atomic hot-swap · :opt"
                ),
            ),
            HitTarget::TogglePreviewFilter => FooterHint::active(
                if self.debug_ui.preview_images_only {
                    "IMG ONLY"
                } else {
                    "ALL NODES"
                },
                "toggle preview list between Image outputs and all graph nodes",
            ),
            HitTarget::ToggleProbe => FooterHint::active(
                if info.probe_active {
                    "PROBE ON"
                } else {
                    "PIXEL PROBE"
                },
                "inspect linear HDR RGBA, sRGB hex, and UV under cursor (Alt+I · click pins pixel)",
            ),
            HitTarget::UnlockProbe => FooterHint::active(
                "UNPIN PROBE",
                "release locked pixel and resume live hover sampling",
            ),
            HitTarget::CopyProbeHex(_) => {
                FooterHint::active("COPY HEX", "copy sampled sRGB #RRGGBB color to clipboard")
            }
            HitTarget::CopyProbeVec4(_) => FooterHint::active(
                "COPY VEC4",
                "copy linear HDR vec4(r, g, b, a) literal for .ent kernels",
            ),
            HitTarget::FieldScopeSlice(delta) => FooterHint::active(
                if *delta < 0 { "SLICE Z-" } else { "SLICE Z+" },
                "step 3D Volume Field Scope cross-section slice along Z",
            ),
            HitTarget::SelectPreviewNode(None) => {
                FooterHint::active("FINAL OUT", "restore live viewport to final scene output")
            }
            HitTarget::SelectPreviewNode(Some(id)) => FooterHint::active(
                "PREVIEW",
                format!("display `{id}` output directly in viewport (click again to clear)"),
            ),
            HitTarget::StartServe => FooterHint::active(
                "SERVE",
                "start local Creation Protocol server on 127.0.0.1:7788",
            ),
            HitTarget::CopyMcp => FooterHint::active(
                "COPY MCP",
                "copy ready-to-use MCP attach command for AI agents",
            ),
            HitTarget::SelectProtocolEvent(_) => {
                FooterHint::active("EVENT", "click to inspect full JSON payload and latency")
            }
            HitTarget::CopyProtocolEvent(_) => {
                FooterHint::active("COPY", "copy protocol event summary to clipboard")
            }
            HitTarget::SelectMention(_) => {
                FooterHint::active("MESSAGE", "click to inspect full @agent dialogue bubble")
            }
            HitTarget::CopyMention(_) => {
                FooterHint::active("COPY", "copy @agent message text to clipboard")
            }
            HitTarget::DetailCardArea => {
                FooterHint::active("DETAIL", "wheel scroll full event/message content")
            }
            HitTarget::ToggleParamGroup(group) => FooterHint::active(
                group.to_ascii_uppercase(),
                "click to fold or unfold parameter group",
            ),
            HitTarget::ToggleRecordParam(_) => FooterHint::active(
                "RECORD",
                "click to expand or fold struct / array child fields",
            ),
            HitTarget::ParamOpenDropdown { name, .. } => FooterHint::active(
                name.to_ascii_uppercase(),
                "click to open dropdown · Alt+wheel cycle options",
            ),
            HitTarget::ParamOpenColor { name, .. } => FooterHint::active(
                name.to_ascii_uppercase(),
                "click swatch or label to open HSV / Alpha / #HEX color picker",
            ),
            HitTarget::ParamOpenXyPad { name, .. } => FooterHint::active(
                name.to_ascii_uppercase(),
                "click pad or label to open 2D XY glass touchpad",
            ),
            HitTarget::ParamOpenDirSphere { name, .. } => FooterHint::active(
                name.to_ascii_uppercase(),
                "click orb or label to aim normalized 3D direction sphere",
            ),
            HitTarget::ParamOpenMatrix { name, .. } => FooterHint::active(
                name.to_ascii_uppercase(),
                "click to open N×N matrix grid editor",
            ),
            HitTarget::ParamToggleFlag { name, label, .. } => FooterHint::active(
                label.to_ascii_uppercase(),
                format!("click to toggle bitmask flag `{label}` on `{name}`"),
            ),
            HitTarget::RecordFieldToggleBool { name, field, .. } => FooterHint::active(
                format!("{}[{field}]", name.to_ascii_uppercase()),
                "click to toggle boolean field",
            ),
            HitTarget::RecordFieldStepInt {
                name, field, delta, ..
            } => FooterHint::active(
                if *delta < 0 { "STEP -" } else { "STEP +" },
                format!("step `{name}[{field}]` by {delta:+}"),
            ),
            HitTarget::RecordFieldScrub { name, field, .. } => FooterHint::active(
                format!("{}[{field}]", name.to_ascii_uppercase()),
                "drag L/R (Shift fine) · Alt+wheel nudge · click to type",
            ),
            HitTarget::ParamToggleBool(name) => FooterHint::active(
                name.to_ascii_uppercase(),
                "click to toggle boolean true / false",
            ),
            HitTarget::ParamReset(name) => FooterHint::active(
                "RESET",
                format!("restore `{name}` to authored default value"),
            ),
            HitTarget::ParamResetAll => FooterHint::active(
                "RESET ALL",
                "restore every modified scene parameter to default",
            ),
            HitTarget::ParamScrub { name, component } => {
                let axis = match component {
                    Some(0) => ".x",
                    Some(1) => ".y",
                    Some(2) => ".z",
                    Some(_) => ".w",
                    None => "",
                };
                FooterHint::active(
                    format!("{}{axis}", name.to_ascii_uppercase()),
                    "drag L/R (Shift fine) · Alt+wheel nudge · click to type",
                )
            }
            HitTarget::ParamStepInt { name, delta, .. } => FooterHint::active(
                if *delta < 0 { "STEP -" } else { "STEP +" },
                format!("step scene param `{name}` by {delta:+}"),
            ),
            HitTarget::ParamSetInt {
                name, value, label, ..
            } => FooterHint::active(
                label.to_ascii_uppercase(),
                format!("select `{label}` (`{name} = {value}`)"),
            ),
            HitTarget::ParamSetColor { name, rgb } => FooterHint::active(
                "SWATCH",
                format!(
                    "set scene color `{name}` to #{:02x}{:02x}{:02x}",
                    rgb[0], rgb[1], rgb[2]
                ),
            ),
            HitTarget::NodeResetState { node, .. } => FooterHint::active(
                "RESET STATE",
                format!("clear committed `<~` state of `{node}` (restarts from `from`)"),
            ),
            HitTarget::NodeEnableStateLoop {
                node,
                from_port,
                to_port,
            } => FooterHint::active(
                "ENABLE <~ LOOP",
                format!(
                    "wire `{node}.{to_port} <~ {node}.{from_port}` so strokes/state persist across frames"
                ),
            ),
            HitTarget::NodeParamToggleBool { node, name } => FooterHint::active(
                format!(
                    "{}.{}",
                    node.to_ascii_uppercase(),
                    name.to_ascii_uppercase()
                ),
                "click to toggle node literal boolean in .esn (Ctrl+Z undo)",
            ),
            HitTarget::NodeParamStepInt {
                node, name, delta, ..
            } => FooterHint::active(
                if *delta < 0 { "STEP -" } else { "STEP +" },
                format!("step `{node}.{name}` by {delta:+} directly in .esn"),
            ),
            HitTarget::NodeParamSetInt {
                node,
                name,
                value,
                label,
            } => FooterHint::active(
                label.to_ascii_uppercase(),
                format!("select `{label}` (`{node}.{name} = {value}` in .esn)"),
            ),
            HitTarget::NodeParamSetColor { node, name, rgb } => FooterHint::active(
                "SWATCH",
                format!(
                    "set `{node}.{name}` to #{:02x}{:02x}{:02x} directly in .esn",
                    rgb[0], rgb[1], rgb[2]
                ),
            ),
            HitTarget::NodeParamReset { node, name } => FooterHint::active(
                "RESET LAW",
                format!("remove `{node}.{name}` override and restore Kernel default"),
            ),
            HitTarget::NodeParamPromote { node, name, .. } => FooterHint::active(
                "PROMOTE",
                format!("promote `{node}.{name}` into a live scene param for 60 FPS scrubbing"),
            ),
            HitTarget::NodeParamScrub {
                node,
                name,
                component,
            } => {
                let axis = match component {
                    Some(0) => ".x",
                    Some(1) => ".y",
                    Some(2) => ".z",
                    Some(_) => ".w",
                    None => "",
                };
                FooterHint::active(
                    format!(
                        "{}.{}{axis}",
                        node.to_ascii_uppercase(),
                        name.to_ascii_uppercase()
                    ),
                    "drag L/R (commits on release) · Alt+wheel nudge · click type · [^] promote",
                )
            }
            HitTarget::ParamEditBox => FooterHint::active(
                "EDIT",
                "type exact numeric value · enter apply · esc cancel",
            ),
            HitTarget::CmdInputBox => FooterHint::active(
                "COMMAND",
                "click to run commands or talk to @agent · tab catalog",
            ),
            HitTarget::CmdHelp => {
                FooterHint::active("HELP", "toggle interactive command & @agent catalog · Tab")
            }
            HitTarget::CmdClear => FooterHint::active("CLEAR", "clear session console log history"),
            HitTarget::ToggleSessionScope => FooterHint::active(
                if self.session_ui.scope_all {
                    "SCOPE ALL"
                } else {
                    "SCOPE THIS"
                },
                "switch timeline between current universe and all parallel universes",
            ),
            HitTarget::SessionFocusBranch(branch) => FooterHint::active(
                "UNIVERSE",
                format!("switch live HEAD focus to Multiverse branch `{branch}`"),
            ),
            HitTarget::SessionToggleCompare(Some((a, b))) => FooterHint::active(
                "A|B WIPE",
                format!("launch live Multiverse A/B wipe curtain comparing `{a}` vs `{b}`"),
            ),
            HitTarget::SessionToggleCompare(None) => {
                FooterHint::active("CLOSE WIPE", "close active Multiverse A/B wipe curtain")
            }
            HitTarget::SessionSwapCompare => FooterHint::active(
                "SWAP A|B",
                "swap left (A) and right (B) comparison universes",
            ),
            HitTarget::SolveToggleCollapse => FooterHint::active(
                "SOLVE CARD",
                "fold or expand Multiverse x Adjoint solve basin details",
            ),
            HitTarget::SolveDismiss => {
                FooterHint::active("DISMISS", "close active Solve Basin Card · :solve clear")
            }
            HitTarget::SolveApplyCandidate(rank) => FooterHint::active(
                format!("APPLY #{}", rank + 1),
                "apply solved candidate values to live scene params (or copy assignment)",
            ),
            HitTarget::SolveCompareBranch(br) => FooterHint::active(
                "COMPARE A|B",
                format!("launch live A/B wipe curtain comparing HEAD vs `{br}`"),
            ),
            HitTarget::StopAgent => {
                FooterHint::active("STOP", "interrupt active @agent turn cleanly · :stop")
            }
            HitTarget::SelectLiveAgent(_) => FooterHint::active(
                "LIVE AGENT",
                "click to inspect active @agent thinking & steps",
            ),
            HitTarget::CmdLogArea => FooterHint::active(
                "TIMELINE",
                "wheel scroll · click any row to inspect details",
            ),
            HitTarget::CmdSuggestionRow(_) => {
                FooterHint::active("PICK", "click to run or fill command / @agent mention")
            }
            HitTarget::Scrollbar(kind) => FooterHint::active(
                "SCROLL",
                match kind {
                    ScrollKind::CapsuleTree => "drag scrollbar to browse capsule items",
                    ScrollKind::CapsuleContent => "drag scrollbar to browse document source",
                    ScrollKind::GraphKernel => "drag scrollbar to browse kernel source",
                    ScrollKind::Params => "drag scrollbar to browse parameters",
                    ScrollKind::DebugNodes => "drag scrollbar to browse preview nodes",
                    ScrollKind::SessionStream => "drag scrollbar to browse session timeline",
                    ScrollKind::SessionDetail => "drag scrollbar to read detail card",
                    ScrollKind::CmdSuggestions => "drag scrollbar to browse command suggestions",
                },
            ),
            HitTarget::DrawerBody => return None,
        })
    }

    /// Renders the 14px bottom Hint bar (plus floating corner grip when detached)
    /// into `panel`, using the geometry recorded during `render_drawer`.
    /// When `only_if_changed` is `true`, skips repainting and returns `None` if
    /// the resolved hint matches what is already resident in `panel`, keeping
    /// pure graph pan/zoom GPU uploads strictly tight to the canvas row band.
    pub(super) fn draw_footer_bar(
        &mut self,
        panel: &mut hud::Panel,
        session: &Session,
        info: &InspectorFrameInfo,
        only_if_changed: bool,
    ) -> Option<(u32, u32)> {
        let m = self.layout.footer?;
        if m.y + m.h > panel.height || m.chrome_x + m.chrome_w > panel.width {
            return None;
        }
        let hint = self.resolve_footer_hint(session, info);
        if only_if_changed
            && self.layout.last_footer_hint.as_ref() == Some(&hint)
            && self.layout.last_footer_backdrop_pct == info.backdrop_zoom_pct
        {
            return None;
        }
        let pal = self.theme.palette();
        let s = m.scale.max(1);
        let (cell_w, _) = hud::glyph_cell();
        let char_w = cell_w * s;

        hud::fill_rect_argb(panel, m.chrome_x, m.y, m.chrome_w, m.h, m.bg_argb);
        let right_reserve = if m.float_grip { 14 * s } else { 0 };
        let bg_badge_str = info.backdrop_zoom_pct.map(|pct| format!("bg {pct}%"));
        let icon_span = 9 * s;
        let bg_badge_w = bg_badge_str.as_ref().map_or(0, |t| {
            (hud::str_display_cols(t) as u32) * char_w + icon_span + 10 * s
        });
        let total_right_reserve = right_reserve
            + if bg_badge_w > 0 {
                bg_badge_w + 6 * s
            } else {
                0
            };
        let avail_w =
            (m.chrome_x + m.chrome_w).saturating_sub(m.pad_x + total_right_reserve + 4 * s);
        let max_cols = (avail_w / char_w) as usize;
        if max_cols > 0 {
            let badge_cols = hud::str_display_cols(&hint.badge).min(max_cols.min(20));
            let badge_col = if hint.active {
                pal.accent
            } else {
                pal.border_accent | 0xFF00_0000
            };
            let text_y = m.y + 4 * s;
            hud::draw_text_argb(
                panel,
                &hint.badge,
                m.pad_x,
                text_y,
                s,
                badge_cols,
                badge_col,
            );

            let after_badge = badge_cols + 2;
            if max_cols > after_badge + 3 {
                let sep_x = m.pad_x + (badge_cols as u32) * char_w + 3 * s;
                draw_tapered_v(
                    panel,
                    sep_x,
                    m.y + 4 * s,
                    s,
                    6 * s,
                    crate::theme::scale_alpha(pal.muted, 1, 3),
                );
                let detail_x = sep_x + 5 * s;
                let detail_cols = (m.chrome_x + m.chrome_w)
                    .saturating_sub(detail_x + total_right_reserve + 4 * s)
                    / char_w;
                if detail_cols >= 3 {
                    let detail_col = if hint.active { pal.ivory } else { pal.muted };
                    hud::draw_text_argb(
                        panel,
                        &hint.detail,
                        detail_x,
                        text_y,
                        s,
                        detail_cols as usize,
                        detail_col,
                    );
                }
            }
        }

        if let Some(bg_txt) = bg_badge_str
            && bg_badge_w + right_reserve + 8 * s < m.chrome_w
        {
            let bx = (m.chrome_x + m.chrome_w).saturating_sub(right_reserve + bg_badge_w + 4 * s);
            let by = m.y + 2 * s;
            let bh = m.h.saturating_sub(3 * s).max(10 * s);
            let hovered = self.layout.bounds.is_some_and(|b| {
                self.hover_pos.is_some_and(|(hx, hy)| {
                    Rect {
                        x: b.x + bx,
                        y: b.y + by,
                        w: bg_badge_w,
                        h: bh,
                    }
                    .contains(hx, hy)
                })
            });
            super::render::blend_rect_argb(
                panel,
                bx,
                by,
                bg_badge_w,
                bh,
                crate::theme::scale_alpha_f32(
                    pal.row_sel_bg,
                    if hovered {
                        0.72
                    } else {
                        self.mist_alpha(0.32, 0.56)
                    },
                ),
            );
            super::render::draw_tapered_h(
                panel,
                bx + 2 * s,
                by + bh.saturating_sub(s),
                bg_badge_w.saturating_sub(4 * s),
                s,
                crate::theme::scale_alpha_f32(pal.accent, if hovered { 0.85 } else { 0.45 }),
            );
            let txt_ink = if hovered { pal.ivory } else { pal.accent };
            let txt_cols = hud::str_display_cols(&bg_txt);
            hud::draw_text_argb(
                panel,
                &bg_txt,
                bx + 5 * s,
                m.y + 4 * s,
                s,
                txt_cols,
                txt_ink,
            );
            draw_icon(
                panel,
                bx + 5 * s + (txt_cols as u32) * char_w + 2 * s,
                m.y + 4 * s,
                s,
                txt_ink,
                StudioIcon::Reset,
            );
            if !only_if_changed && let Some(b) = self.layout.bounds {
                self.layout.hits.push((
                    Rect {
                        x: b.x + bx,
                        y: b.y + by,
                        w: bg_badge_w,
                        h: bh,
                    },
                    HitTarget::BackdropReset,
                ));
            }
        }

        if m.float_grip {
            let grip_hot = self.panel_resize.is_some()
                || self.hover_pos.is_some_and(|(hx, hy)| {
                    matches!(
                        self.layout.hit_test(hx, hy),
                        Some(HitTarget::ResizeEdge(ResizeEdge::BottomRight))
                    )
                });
            let grip_col = if grip_hot {
                crate::theme::scale_alpha(pal.accent, 3, 4)
            } else {
                crate::theme::scale_alpha(pal.muted, 1, 4)
            };
            let width = panel.width;
            let height = panel.height;
            for i in 0..4u32 {
                hud::fill_rect_argb(
                    panel,
                    width.saturating_sub((4 + i * 2) * s),
                    height.saturating_sub((4 + (3 - i) * 2) * s),
                    s,
                    s,
                    grip_col,
                );
            }
            for i in 0..2u32 {
                hud::fill_rect_argb(
                    panel,
                    width.saturating_sub((4 + i * 2) * s),
                    height.saturating_sub((4 + (1 - i) * 2) * s),
                    s,
                    s,
                    grip_col,
                );
            }
        }

        self.layout.last_footer_hint = Some(hint);
        self.layout.last_footer_backdrop_pct = info.backdrop_zoom_pct;
        Some((m.y, (m.y + m.h).min(panel.height)))
    }
}
