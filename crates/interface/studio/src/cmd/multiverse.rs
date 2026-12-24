//! Multiverse branching, stage layout, capsule signing, and workspace commands.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

#[cfg(feature = "documents")]
use entelechy_session::UniverseSpawnRequest;
use entelechy_session::play::Play;
use entelechy_session::{Session, StageBackground, StageConfig};

use super::dispatch::DispatchResult;
use super::tools::{format_bytes, parse_param_value};
use super::{CommandPalette, PaletteRow};

impl CommandPalette {
    pub(super) fn cmd_ls(
        &self,
        args: &[String],
        session: &mut Session,
    ) -> Result<DispatchResult, String> {
        let status = session.universe_status()?;
        let stage = session.stage_status();
        let filter = args.first().map(|s| s.to_ascii_lowercase());
        let visible_set: BTreeSet<&str> = stage.tiles.iter().map(|t| t.branch.as_str()).collect();
        let mut rows = Vec::new();
        for (name, sum) in &status.branches {
            if let Some(ref f) = filter
                && !name.to_ascii_lowercase().contains(f)
            {
                continue;
            }
            let is_head = status.head_branch.as_deref() == Some(name.as_str());
            let tag = if visible_set.contains(name.as_str()) {
                "vis"
            } else if sum.dormant {
                "sleep"
            } else {
                "bg"
            };
            let iso = if sum.isolated { "iso" } else { "cow" };
            rows.push(PaletteRow {
                primary: name.clone(),
                detail: format!(
                    "{} · f{} · {} · {iso} · {tag}",
                    sum.id,
                    sum.frame,
                    sum.world_hash.short()
                ),
                completion: Some(format!("focus {name}")),
                quick_exec: Some(format!("focus {name}")),
                active: is_head,
            });
        }
        let banner = format!(
            "{} universes · {} nodes · p{}/{} · {} dormant · cow {:.2}x",
            status.branches.len(),
            status.node_count,
            stage.page + 1,
            stage.total_pages,
            stage.dormant_count,
            status.sharing.sharing_ratio
        );
        Ok(DispatchResult::Inspect { banner, rows })
    }

    pub(super) fn cmd_tree(&self, session: &mut Session) -> Result<DispatchResult, String> {
        let tree = session.universe_tree()?;
        let mut rows = Vec::with_capacity(tree.nodes.len());
        for node in tree.nodes.iter().rev() {
            let parent = node
                .parent
                .map(|p| format!("<- {p}"))
                .unwrap_or_else(|| "root".to_owned());
            let merged = node
                .merged_from
                .map(|m| format!(" + {m}"))
                .unwrap_or_default();
            let branches = if node.branches.is_empty() {
                String::new()
            } else {
                format!(" [{}]", node.branches.join(", "))
            };
            let label = node
                .label
                .as_deref()
                .map(|l| format!(" \"{l}\""))
                .unwrap_or_default();
            rows.push(PaletteRow {
                primary: format!("{} {parent}{merged}{branches}{label}", node.id),
                detail: format!("f{} · {}", node.frame, node.world_hash.short()),
                completion: None,
                quick_exec: None,
                active: node.id == tree.head_node,
            });
        }
        let banner = format!(
            "dag: {} nodes · {} branches · saved {}",
            tree.nodes.len(),
            tree.branches.len(),
            format_bytes(tree.sharing.saved_bytes)
        );
        Ok(DispatchResult::Inspect { banner, rows })
    }

    pub(super) fn cmd_focus(
        &self,
        args: &[String],
        session: &mut Session,
    ) -> Result<DispatchResult, String> {
        let Some(target) = args.first() else {
            return Err("usage: focus <branch | slot 1..9>".into());
        };
        if let Ok(slot) = target.parse::<usize>()
            && (1..=9).contains(&slot)
            && slot <= session.stage_visible_count()
        {
            let st = session.stage_focus_index(slot - 1)?;
            let name = st.focused_branch.as_deref().unwrap_or("main");
            return Ok(DispatchResult::Done(format!(
                "focused [{slot}] {name} (p{}/{})",
                st.page + 1,
                st.total_pages
            )));
        }
        let st = session.universe_stage(StageConfig {
            focus: Some(target.clone()),
            ..StageConfig::default()
        })?;
        Ok(DispatchResult::Done(format!(
            "focused {target} · p{}/{}",
            st.page + 1,
            st.total_pages
        )))
    }

    pub(super) fn cmd_fork(
        &self,
        args: &[String],
        session: &mut Session,
    ) -> Result<DispatchResult, String> {
        if let Some(trust) = session.capsule_trust() {
            if !trust.forkable {
                return Err(
                    "this PQ capsule carries no signed source documents and cannot be forked"
                        .into(),
                );
            }
            let name = args.first().cloned();
            return Ok(DispatchResult::ForkCapsule(name));
        }
        let Some(name) = args.first() else {
            return Err("usage: fork <name> [from] [param=value...]".into());
        };
        let mut from: Option<&str> = None;
        let mut overrides = BTreeMap::new();
        for arg in &args[1..] {
            if let Some((k, v)) = arg.split_once('=') {
                let val = parse_param_value(session, k, v)?;
                overrides.insert(k.to_owned(), val);
            } else if from.is_none() {
                from = Some(arg.as_str());
            } else {
                return Err(format!(
                    "unexpected argument `{arg}`; expected `param=value`"
                ));
            }
        }
        let params_opt = (!overrides.is_empty()).then_some(overrides);
        let sum =
            session.universe_fork_ext(name, from, None, params_opt.as_ref(), false, false, true)?;
        let st = session.stage_status();
        Ok(DispatchResult::Done(format!(
            "forked {name} ({}) · staged p{}/{}",
            sum.world_hash.short(),
            st.page + 1,
            st.total_pages
        )))
    }

    pub(super) fn cmd_trust(&self, session: &Session) -> Result<DispatchResult, String> {
        if let Some(trust) = session.capsule_trust() {
            let mut rows = vec![
                PaletteRow {
                    primary: "signature".to_owned(),
                    detail: format!(
                        "{} ({}) · verified",
                        trust.suite.name(),
                        trust.suite.standard()
                    ),
                    completion: None,
                    quick_exec: None,
                    active: true,
                },
                PaletteRow {
                    primary: "author".to_owned(),
                    detail: trust.author_fingerprint.clone(),
                    completion: None,
                    quick_exec: None,
                    active: true,
                },
                PaletteRow {
                    primary: "world-uri".to_owned(),
                    detail: format!("ent://{}", trust.world_hash_hex()),
                    completion: None,
                    quick_exec: None,
                    active: false,
                },
                PaletteRow {
                    primary: "sandbox".to_owned(),
                    detail: if trust.sandboxed {
                        "zero-trust (512 MiB · 1B work · no fs · no clipboard)".to_owned()
                    } else {
                        "verified (custom policy)".to_owned()
                    },
                    completion: None,
                    quick_exec: None,
                    active: trust.sandboxed,
                },
                PaletteRow {
                    primary: "capabilities".to_owned(),
                    detail: if trust.capabilities.is_empty() {
                        "(none)".to_owned()
                    } else {
                        trust.capabilities.join(", ")
                    },
                    completion: None,
                    quick_exec: None,
                    active: false,
                },
                PaletteRow {
                    primary: "max-budget".to_owned(),
                    detail: format!("{} iterations/element", trust.max_budget),
                    completion: None,
                    quick_exec: None,
                    active: false,
                },
                PaletteRow {
                    primary: "forkable".to_owned(),
                    detail: if trust.forkable {
                        format!(
                            "yes ({} signed sources · run `:fork [name]` to remix)",
                            trust.source_count
                        )
                    } else {
                        "no (compiled IR capsule only)".to_owned()
                    },
                    completion: trust.forkable.then(|| "fork ".to_owned()),
                    quick_exec: trust.forkable.then(|| "fork".to_owned()),
                    active: trust.forkable,
                },
            ];
            if let Some(parent) = trust.parent_world_hash_hex() {
                rows.insert(
                    3,
                    PaletteRow {
                        primary: "parent".to_owned(),
                        detail: format!("ent://{parent}"),
                        completion: None,
                        quick_exec: None,
                        active: false,
                    },
                );
            }
            for (id, ir) in &trust.ir_hashes {
                rows.push(PaletteRow {
                    primary: format!("ir {id}"),
                    detail: ir.short(),
                    completion: None,
                    quick_exec: None,
                    active: false,
                });
            }
            for proof in &trust.proofs {
                rows.push(PaletteRow {
                    primary: format!("proof {}", proof.kernel_id),
                    detail: format!("[{}] {}", proof.kind, proof.summary),
                    completion: None,
                    quick_exec: None,
                    active: false,
                });
            }
            let banner = format!("pq capsule: {} {}", trust.title, trust.badge_label());
            return Ok(DispatchResult::Inspect { banner, rows });
        }

        if let Some(parent) = session.forked_from() {
            let hex = entelechy_session::pq::encode_hex(&parent);
            let rows = vec![
                PaletteRow {
                    primary: "mode".to_owned(),
                    detail: "live editable remix (in-memory overlay)".to_owned(),
                    completion: None,
                    quick_exec: None,
                    active: true,
                },
                PaletteRow {
                    primary: "forked-from".to_owned(),
                    detail: format!("ent://{hex}"),
                    completion: None,
                    quick_exec: None,
                    active: false,
                },
                PaletteRow {
                    primary: "re-sign".to_owned(),
                    detail: "run `:capsule <out.entc> <key.pqkey> [title]` to sign child world"
                        .to_owned(),
                    completion: Some("capsule ".to_owned()),
                    quick_exec: None,
                    active: false,
                },
            ];
            return Ok(DispatchResult::Inspect {
                banner: format!("forked remix ← ent://{}", &hex[..12]),
                rows,
            });
        }

        Ok(DispatchResult::Done(
            "local editable scene (not a signed PQ capsule)".into(),
        ))
    }

    pub(super) fn cmd_capsule(
        &self,
        args: &[String],
        session: &Session,
    ) -> Result<DispatchResult, String> {
        if args.is_empty() {
            return Ok(DispatchResult::Inspector(Some("capsule".into())));
        }
        if session.capsule_trust().is_some() {
            return Err(
                "viewing a read-only signed capsule; run `:fork [name]` first to remix and re-sign"
                    .into(),
            );
        }
        let out = PathBuf::from(&args[0]);
        if out
            .extension()
            .and_then(|e| e.to_str())
            .is_none_or(|e| !e.eq_ignore_ascii_case("entc"))
        {
            return Err(format!(
                "capsule output path must end with `.entc`, got `{}`",
                args[0]
            ));
        }
        let (key, title) = if args.len() == 1 {
            (PathBuf::from("auto"), None)
        } else if args[1].eq_ignore_ascii_case("auto") {
            let title = (args.len() > 2).then(|| args[2..].join(" "));
            (PathBuf::from("auto"), title)
        } else {
            let key = PathBuf::from(&args[1]);
            if key
                .extension()
                .and_then(|e| e.to_str())
                .is_none_or(|e| !e.eq_ignore_ascii_case("pqkey"))
            {
                return Err(format!(
                    "capsule signing key must end with `.pqkey` (or `auto` in browser), got `{}`",
                    args[1]
                ));
            }
            let title = (args.len() > 2).then(|| args[2..].join(" "));
            (key, title)
        };
        Ok(DispatchResult::PackCapsule { out, key, title })
    }

    #[cfg(feature = "documents")]
    pub(super) fn cmd_spawn(
        &self,
        args: &[String],
        session: &mut Session,
    ) -> Result<DispatchResult, String> {
        let Some(name) = args.first() else {
            return Err("usage: spawn <name> [scene.esn|world.entc]".into());
        };
        let scene = (args.len() >= 2).then(|| PathBuf::from(args[1..].join(" ")));
        let sum = session.universe_spawn(UniverseSpawnRequest {
            name: name.clone(),
            scene,
            stage: true,
            ..UniverseSpawnRequest::default()
        })?;
        let st = session.stage_status();
        Ok(DispatchResult::Done(format!(
            "spawned {name} ({}) · {} worlds · p{}/{}",
            sum.world_hash.short(),
            st.total_branches,
            st.page + 1,
            st.total_pages
        )))
    }

    #[cfg(not(feature = "documents"))]
    pub(super) fn cmd_spawn(
        &self,
        _args: &[String],
        _session: &mut Session,
    ) -> Result<DispatchResult, String> {
        Err("`spawn` requires a live document-backed player build".into())
    }

    pub(super) fn cmd_stage(
        &self,
        args: &[String],
        session: &mut Session,
    ) -> Result<DispatchResult, String> {
        let Some(first) = args.first().map(String::as_str) else {
            let st = session.stage_status();
            return Ok(DispatchResult::Done(format!(
                "stage {}x{} · p{}/{} · {} branches · {}",
                st.cols,
                st.rows,
                st.page + 1,
                st.total_pages,
                st.total_branches,
                st.background.as_str()
            )));
        };
        let cfg = match first {
            "all" => StageConfig {
                all: true,
                enabled: Some(true),
                ..StageConfig::default()
            },
            "clear" => StageConfig {
                clear: true,
                ..StageConfig::default()
            },
            "live" => StageConfig {
                background: Some(StageBackground::Live),
                ..StageConfig::default()
            },
            "frozen" | "hold" => StageConfig {
                background: Some(StageBackground::Frozen),
                ..StageConfig::default()
            },
            "add" => {
                let b = args
                    .get(1)
                    .ok_or_else(|| "usage: stage add <branch>".to_owned())?;
                StageConfig {
                    add: Some(b.clone()),
                    ..StageConfig::default()
                }
            }
            "rm" | "remove" => {
                let b = args
                    .get(1)
                    .ok_or_else(|| "usage: stage rm <branch>".to_owned())?;
                StageConfig {
                    remove: Some(b.clone()),
                    ..StageConfig::default()
                }
            }
            "focus" => {
                let b = args
                    .get(1)
                    .ok_or_else(|| "usage: stage focus <branch>".to_owned())?;
                StageConfig {
                    focus: Some(b.clone()),
                    ..StageConfig::default()
                }
            }
            other if other.ends_with('/') || other.ends_with('*') => {
                let prefix = other.trim_end_matches('*').to_owned();
                StageConfig {
                    prefix: Some(prefix),
                    ..StageConfig::default()
                }
            }
            _ => StageConfig {
                branches: Some(args.to_vec()),
                ..StageConfig::default()
            },
        };
        let st = session.universe_stage(cfg)?;
        Ok(DispatchResult::Done(format!(
            "stage: {} branches · {}x{} · p{}/{}",
            st.total_branches,
            st.cols,
            st.rows,
            st.page + 1,
            st.total_pages
        )))
    }

    pub(super) fn cmd_page(
        &self,
        args: &[String],
        session: &mut Session,
    ) -> Result<DispatchResult, String> {
        let Some(arg) = args.first().map(String::as_str) else {
            let st = session.stage_status();
            return Ok(DispatchResult::Done(format!(
                "page {}/{} ({} per page · {} staged)",
                st.page + 1,
                st.total_pages,
                st.page_size,
                st.total_branches
            )));
        };
        let st = match arg {
            "next" | "n" => session.stage_page_next()?,
            "prev" | "p" => session.stage_page_prev()?,
            num => {
                let one_based = num.parse::<usize>().map_err(|_| {
                    format!("`page` expects a page number, `next`, or `prev`; got `{num}`")
                })?;
                if one_based == 0 {
                    return Err("page numbers start at 1".into());
                }
                session.stage_set_page(one_based - 1)?
            }
        };
        Ok(DispatchResult::Done(format!(
            "page {}/{} · focus: {} · {} dormant",
            st.page + 1,
            st.total_pages,
            st.focused_branch.as_deref().unwrap_or("main"),
            st.dormant_count
        )))
    }

    pub(super) fn cmd_layout(
        &self,
        args: &[String],
        session: &mut Session,
    ) -> Result<DispatchResult, String> {
        let Some(arg) = args.first().map(String::as_str) else {
            let st = session.stage_status();
            return Ok(DispatchResult::Done(format!(
                "layout: {} per page ({}x{})",
                st.page_size, st.cols, st.rows
            )));
        };
        let size = if arg == "auto" || arg == "0" {
            None
        } else {
            let n = arg
                .parse::<usize>()
                .map_err(|_| format!("usage: layout <1..=9 | auto>, got `{arg}`"))?;
            Some(n)
        };
        let st = session.stage_set_page_size(size)?;
        Ok(DispatchResult::Done(format!(
            "layout: {}x{} ({}/page · p{}/{})",
            st.cols,
            st.rows,
            st.page_size,
            st.page + 1,
            st.total_pages
        )))
    }

    pub(super) fn cmd_sleep(
        &self,
        args: &[String],
        session: &mut Session,
    ) -> Result<DispatchResult, String> {
        let target = args
            .first()
            .map(String::as_str)
            .filter(|s| *s != "offstage");
        let res = session.universe_sleep(target)?;
        Ok(DispatchResult::Done(format!(
            "slept {} worlds · released {} handles · freed {}",
            res.slept_branches.len(),
            res.released_handles,
            format_bytes(res.freed_bytes)
        )))
    }

    pub(super) fn cmd_step(
        &self,
        args: &[String],
        session: &mut Session,
    ) -> Result<DispatchResult, String> {
        match args {
            [] => {
                let res = session.universe_step(None, 1, None, None, None, None, false)?;
                Ok(DispatchResult::Done(format!(
                    "stepped {} -> f{}",
                    res.branch, res.node.frame
                )))
            }
            [only] => {
                let n = only
                    .parse::<u64>()
                    .map_err(|_| "usage: step [branch|all] <steps>".to_owned())?;
                if !(1..=1000).contains(&n) {
                    return Err(format!("`steps` must be 1..=1000, got {n}"));
                }
                let res = session.universe_step(None, n, None, None, None, None, false)?;
                Ok(DispatchResult::Done(format!(
                    "stepped {} +{n} -> f{}",
                    res.branch, res.node.frame
                )))
            }
            [target, count, ..] => {
                let n = count
                    .parse::<u64>()
                    .map_err(|_| format!("expected integer step count, got `{count}`"))?;
                if !(1..=1000).contains(&n) {
                    return Err(format!("`steps` must be 1..=1000, got {n}"));
                }
                if target == "all" {
                    let status = session.universe_status()?;
                    let branches: Vec<String> = status.branches.keys().cloned().collect();
                    for b in &branches {
                        session.universe_step(Some(b), n, None, None, None, None, false)?;
                    }
                    Ok(DispatchResult::Done(format!(
                        "stepped {} universes +{n} frames",
                        branches.len()
                    )))
                } else {
                    let res =
                        session.universe_step(Some(target), n, None, None, None, None, false)?;
                    Ok(DispatchResult::Done(format!(
                        "stepped {} +{n} -> f{}",
                        res.branch, res.node.frame
                    )))
                }
            }
        }
    }

    pub(super) fn cmd_diff(
        &self,
        args: &[String],
        session: &mut Session,
    ) -> Result<DispatchResult, String> {
        let from = args.first().map(String::as_str);
        let to = args.get(1).map(String::as_str);
        let diff = session.universe_diff(from, to)?;
        let mut rows = Vec::new();
        for (id, _) in &diff.kernels_added {
            rows.push(PaletteRow {
                primary: format!("+ kernel {id}"),
                detail: "added".into(),
                completion: None,
                quick_exec: None,
                active: false,
            });
        }
        for (id, _) in &diff.kernels_removed {
            rows.push(PaletteRow {
                primary: format!("- kernel {id}"),
                detail: "removed".into(),
                completion: None,
                quick_exec: None,
                active: false,
            });
        }
        for k in &diff.kernels_changed {
            rows.push(PaletteRow {
                primary: format!("~ kernel {}", k.id),
                detail: format!("g{} -> g{}", k.from_generation.0, k.to_generation.0),
                completion: None,
                quick_exec: None,
                active: true,
            });
        }
        for (name, v) in &diff.params_added {
            rows.push(PaletteRow {
                primary: format!("+ param {name} = {v}"),
                detail: "added".into(),
                completion: None,
                quick_exec: None,
                active: false,
            });
        }
        for (name, from_v, to_v) in &diff.params_changed {
            rows.push(PaletteRow {
                primary: format!("~ param {name}: {from_v} -> {to_v}"),
                detail: "changed".into(),
                completion: None,
                quick_exec: None,
                active: true,
            });
        }
        for s in &diff.states_diverged {
            rows.push(PaletteRow {
                primary: format!("~ state {}", s.port),
                detail: format_bytes(s.to_bytes),
                completion: None,
                quick_exec: None,
                active: false,
            });
        }
        if rows.is_empty() {
            rows.push(PaletteRow {
                primary: if diff.same_world {
                    "identical worlds (same world_hash)".into()
                } else {
                    "no law, param, or state divergence".into()
                },
                detail: format!("{} shared states", diff.states_shared.len()),
                completion: None,
                quick_exec: None,
                active: false,
            });
        }
        let banner = format!(
            "diff {} -> {} · {} shared states ({} cow)",
            diff.from.id,
            diff.to.id,
            diff.states_shared.len(),
            format_bytes(diff.cow_shared_bytes)
        );
        Ok(DispatchResult::Inspect { banner, rows })
    }

    pub(super) fn cmd_merge(
        &self,
        args: &[String],
        session: &mut Session,
    ) -> Result<DispatchResult, String> {
        let Some(from) = args.first() else {
            return Err("usage: merge <from> [into]".into());
        };
        let into = args.get(1).map(String::as_str);
        let sum = session.universe_merge(from, into, None, true)?;
        Ok(DispatchResult::Done(format!(
            "merged {from} -> {} ({})",
            sum.id,
            sum.world_hash.short()
        )))
    }

    #[cfg(feature = "documents")]
    pub(super) fn cmd_adopt(
        &self,
        args: &[String],
        session: &mut Session,
    ) -> Result<DispatchResult, String> {
        let Some(from) = args.first() else {
            return Err("usage: adopt <from_branch> [path|dir]".into());
        };
        let filter = args.get(1).map(String::as_str);
        let res = session.universe_adopt(from, filter)?;
        let preview = if res.copied.len() <= 3 {
            res.copied.join(", ")
        } else {
            format!(
                "{}, +{} more",
                res.copied[..3].join(", "),
                res.copied.len() - 3
            )
        };
        Ok(DispatchResult::Done(format!(
            "adopted {} file(s) from {} -> {}: {preview}",
            res.copied.len(),
            res.from_branch,
            res.into_branch
        )))
    }

    #[cfg(not(feature = "documents"))]
    pub(super) fn cmd_adopt(
        &self,
        _args: &[String],
        _session: &mut Session,
    ) -> Result<DispatchResult, String> {
        Err("`adopt` requires a live document-backed player build".into())
    }

    pub(super) fn cmd_checkout(
        &self,
        args: &[String],
        session: &mut Session,
    ) -> Result<DispatchResult, String> {
        let Some(target) = args.first() else {
            return Err("usage: checkout <branch | uN>".into());
        };
        let sum = session.universe_checkout(target, false)?;
        Ok(DispatchResult::Done(format!(
            "checked out {target} ({} · {})",
            sum.id,
            sum.world_hash.short()
        )))
    }

    pub(super) fn cmd_drop(
        &self,
        args: &[String],
        session: &mut Session,
        play: &mut Play,
    ) -> Result<DispatchResult, String> {
        let Some(target) = args.first() else {
            return Err("usage: drop <branch>".into());
        };
        let res = session.universe_drop(target)?;
        let _ = play.note_universe_dropped(&res.dropped_branch);
        Ok(DispatchResult::Done(format!(
            "dropped {} · freed {} nodes, {} handles",
            res.dropped_branch, res.freed_nodes, res.released_handles
        )))
    }

    #[cfg(feature = "documents")]
    pub(super) fn cmd_save(
        &self,
        args: &[String],
        session: &mut Session,
    ) -> Result<DispatchResult, String> {
        let target = args.first().map(String::as_str);
        let dir = args.get(1).map(PathBuf::from);
        let res = session.universe_save(target, dir.as_deref())?;
        Ok(DispatchResult::Done(format!(
            "saved {} ({} files) -> {}",
            res.branch,
            res.written.len(),
            res.directory.display()
        )))
    }

    #[cfg(not(feature = "documents"))]
    pub(super) fn cmd_save(
        &self,
        _args: &[String],
        _session: &mut Session,
    ) -> Result<DispatchResult, String> {
        Err("`save` requires a live document-backed player build".into())
    }
}
