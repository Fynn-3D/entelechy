//! Parameter pane click handlers: groups, records, popovers, flags, scrubs,
//! steppers, resets, and node-local parameter edits.

use entelechy_kernel::Value;
use entelechy_session::Session;

use super::super::helpers::{
    current_node_param_value, current_param_value, replace_record_field, resolve_field_value,
    value_differs_from_default,
};
use super::super::{HitTarget, Inspector, InspectorAction, ScrubDrag};

impl Inspector {
    pub(super) fn try_handle_param_hit(
        &mut self,
        target: HitTarget,
        px: f64,
        session: &mut Session,
    ) -> Result<InspectorAction, HitTarget> {
        let action = match target {
            HitTarget::ToggleParamGroup(group_key) => {
                self.graph_ui.param_popover = None;
                if !self.graph_ui.folded_param_groups.remove(&group_key) {
                    self.graph_ui.folded_param_groups.insert(group_key);
                }
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::ToggleRecordParam(rec_key) => {
                self.graph_ui.param_popover = None;
                if !self.graph_ui.expanded_records.remove(&rec_key) {
                    self.graph_ui.expanded_records.insert(rec_key);
                }
                self.bump();
                InspectorAction::Consumed
            }
            HitTarget::ParamOpenDropdown {
                node,
                name,
                options,
                anchor,
            } => {
                self.open_dropdown_popover(node, name, options, anchor, session);
                InspectorAction::Consumed
            }
            HitTarget::ParamOpenColor { node, name, anchor } => {
                self.open_color_popover(node, name, anchor, session);
                InspectorAction::Consumed
            }
            HitTarget::ParamOpenXyPad { node, name, anchor } => {
                self.open_xy_popover(node, name, anchor, session);
                InspectorAction::Consumed
            }
            HitTarget::ParamOpenDirSphere { node, name, anchor } => {
                self.open_dir_popover(node, name, anchor, session);
                InspectorAction::Consumed
            }
            HitTarget::ParamOpenMatrix { node, name, anchor } => {
                self.open_matrix_popover(node, name, anchor, session);
                InspectorAction::Consumed
            }
            HitTarget::ParamToggleFlag {
                node, name, mask, ..
            } => {
                let cur = match node.as_deref() {
                    Some(nid) => current_node_param_value(session, nid, &name),
                    None => current_param_value(session, &name),
                };
                let next = match cur {
                    Some(Value::Int(i)) => Some(Value::Int(i ^ (mask as i32))),
                    Some(Value::Long(l)) => Some(Value::Long(l ^ mask)),
                    _ => None,
                };
                if let Some(val) = next {
                    self.apply_popover_value(node.as_deref(), &name, val, true, session)
                } else {
                    InspectorAction::Consumed
                }
            }
            HitTarget::RecordFieldToggleBool { node, name, field } => {
                let parent = match node.as_deref() {
                    Some(nid) => current_node_param_value(session, nid, &name),
                    None => current_param_value(session, &name),
                };
                if let Some(parent) = parent
                    && let Some(Value::Bool(b)) = resolve_field_value(&parent, Some(field))
                    && let Some(next) = replace_record_field(&parent, field, Value::Bool(!b))
                {
                    self.apply_popover_value(node.as_deref(), &name, next, true, session)
                } else {
                    InspectorAction::Consumed
                }
            }
            HitTarget::RecordFieldStepInt {
                node,
                name,
                field,
                delta,
            } => {
                let parent = match node.as_deref() {
                    Some(nid) => current_node_param_value(session, nid, &name),
                    None => current_param_value(session, &name),
                };
                if let Some(parent) = parent
                    && let Some(child) = resolve_field_value(&parent, Some(field))
                {
                    let next_child = match child {
                        Value::Int(i) => Some(Value::Int(i.saturating_add(delta))),
                        Value::Long(l) => Some(Value::Long(l.saturating_add(i64::from(delta)))),
                        _ => None,
                    };
                    if let Some(nc) = next_child
                        && let Some(next) = replace_record_field(&parent, field, nc)
                    {
                        return Ok(self.apply_popover_value(
                            node.as_deref(),
                            &name,
                            next,
                            true,
                            session,
                        ));
                    }
                }
                InspectorAction::Consumed
            }
            HitTarget::RecordFieldScrub {
                node,
                name,
                field,
                component,
            } => {
                let cur = match node.as_deref() {
                    Some(nid) => current_node_param_value(session, nid, &name),
                    None => current_param_value(session, &name),
                };
                if let Some(cur) = cur {
                    self.graph_ui.scrub = Some(ScrubDrag {
                        node,
                        name,
                        record_field: Some(field),
                        component,
                        start_x: px,
                        start_value: cur.clone(),
                        current_value: cur,
                        ui_meta: None,
                        moved: false,
                    });
                    self.bump();
                }
                InspectorAction::Consumed
            }
            HitTarget::ParamToggleBool(name) => {
                let next = match current_param_value(session, &name) {
                    Some(Value::Bool(b)) => Value::Bool(!b),
                    _ => Value::Bool(true),
                };
                if session.set_param(&name, next.clone()).is_ok() {
                    self.bump();
                    InspectorAction::ParamChanged { name, value: next }
                } else {
                    InspectorAction::Consumed
                }
            }
            HitTarget::ParamReset(name) => {
                let default_val = session.graph().and_then(|g| {
                    g.params
                        .iter()
                        .find(|p| p.name == name)
                        .map(|p| p.default.clone())
                });
                if let Some(val) = default_val
                    && session.set_param(&name, val.clone()).is_ok()
                {
                    self.sync_popover_value(None, &name, &val);
                    self.bump();
                    InspectorAction::ParamChanged { name, value: val }
                } else {
                    InspectorAction::Consumed
                }
            }
            HitTarget::ParamResetAll => {
                let to_reset: Vec<(String, Value)> = session
                    .graph()
                    .map(|g| {
                        let overrides = session.params();
                        g.params
                            .iter()
                            .filter(|p| {
                                overrides
                                    .get(&p.name)
                                    .is_some_and(|v| value_differs_from_default(v, &p.default))
                            })
                            .map(|p| (p.name.clone(), p.default.clone()))
                            .collect()
                    })
                    .unwrap_or_default();
                let mut count = 0usize;
                for (name, val) in to_reset {
                    if session.set_param(&name, val).is_ok() {
                        count += 1;
                    }
                }
                if count > 0 {
                    self.graph_ui.param_popover = None;
                    self.bump();
                    InspectorAction::ParamsReset(count)
                } else {
                    InspectorAction::Consumed
                }
            }
            HitTarget::ParamScrub { name, component } => {
                if let Some(cur) = current_param_value(session, &name) {
                    let ui_meta = self.lookup_param_ui_meta(session, None, &name);
                    self.graph_ui.scrub = Some(ScrubDrag {
                        node: None,
                        name,
                        record_field: None,
                        component,
                        start_x: px,
                        start_value: cur.clone(),
                        current_value: cur,
                        ui_meta,
                        moved: false,
                    });
                    self.bump();
                }
                InspectorAction::Consumed
            }
            HitTarget::ParamStepInt {
                name,
                delta,
                min,
                max,
            } => {
                let clamp_i32 = |v: i32| {
                    let lo = min.unwrap_or(i32::MIN);
                    let hi = max.unwrap_or(i32::MAX);
                    v.clamp(lo, hi)
                };
                let next = match current_param_value(session, &name) {
                    Some(Value::Int(i)) => Some(Value::Int(clamp_i32(i.saturating_add(delta)))),
                    Some(Value::Long(l)) => {
                        let lo = min.map(i64::from).unwrap_or(i64::MIN);
                        let hi = max.map(i64::from).unwrap_or(i64::MAX);
                        Some(Value::Long(
                            l.saturating_add(i64::from(delta)).clamp(lo, hi),
                        ))
                    }
                    _ => None,
                };
                if let Some(val) = next
                    && session.set_param(&name, val.clone()).is_ok()
                {
                    self.bump();
                    InspectorAction::ParamChanged { name, value: val }
                } else {
                    InspectorAction::Consumed
                }
            }
            HitTarget::ParamSetInt { name, value, .. } => {
                let next = match current_param_value(session, &name) {
                    Some(Value::Long(_)) => Value::Long(i64::from(value)),
                    _ => Value::Int(value),
                };
                if session.set_param(&name, next.clone()).is_ok() {
                    self.bump();
                    InspectorAction::ParamChanged { name, value: next }
                } else {
                    InspectorAction::Consumed
                }
            }
            HitTarget::ParamSetColor { name, rgb } => {
                let r = (f32::from(rgb[0]) / 255.0 * 1000.0).round() / 1000.0;
                let g = (f32::from(rgb[1]) / 255.0 * 1000.0).round() / 1000.0;
                let b = (f32::from(rgb[2]) / 255.0 * 1000.0).round() / 1000.0;
                let next = match current_param_value(session, &name) {
                    Some(Value::Vec4(v)) => Some(Value::Vec4([r, g, b, v[3]])),
                    Some(Value::Vec3(_)) => Some(Value::Vec3([r, g, b])),
                    _ => None,
                };
                if let Some(val) = next
                    && session.set_param(&name, val.clone()).is_ok()
                {
                    self.bump();
                    InspectorAction::ParamChanged { name, value: val }
                } else {
                    InspectorAction::Consumed
                }
            }
            HitTarget::NodeResetState { node, ports } => {
                #[cfg(feature = "documents")]
                let reset_ok = {
                    let mut ok = 0usize;
                    for (src_node, src_port) in &ports {
                        if session
                            .reset_port(&entelechy_graph::NodeId::from(src_node.as_str()), src_port)
                            .is_ok()
                        {
                            ok += 1;
                        }
                    }
                    ok
                };
                #[cfg(not(feature = "documents"))]
                let reset_ok = {
                    let _ = &ports;
                    0usize
                };
                if reset_ok == 0 {
                    session.reset_state();
                }
                self.bump();
                InspectorAction::GraphEdited {
                    summary: format!("reset state of `{node}`"),
                    committed: false,
                }
            }
            HitTarget::NodeEnableStateLoop {
                node,
                from_port,
                to_port,
            } => {
                let out = self
                    .graph
                    .connect_ports(session, &node, &from_port, &node, &to_port);
                self.finish_graph_edit(out)
            }
            HitTarget::NodeParamToggleBool { node, name } => {
                let next = match current_node_param_value(session, &node, &name) {
                    Some(Value::Bool(b)) => Value::Bool(!b),
                    _ => Value::Bool(true),
                };
                let out = self
                    .graph
                    .set_node_literal_param(session, &node, &name, next);
                self.finish_graph_edit(out)
            }
            HitTarget::NodeParamStepInt {
                node,
                name,
                delta,
                min,
                max,
            } => {
                let clamp_i32 = |v: i32| {
                    let lo = min.unwrap_or(i32::MIN);
                    let hi = max.unwrap_or(i32::MAX);
                    v.clamp(lo, hi)
                };
                let next = match current_node_param_value(session, &node, &name) {
                    Some(Value::Int(i)) => Some(Value::Int(clamp_i32(i.saturating_add(delta)))),
                    Some(Value::Long(l)) => {
                        let lo = min.map(i64::from).unwrap_or(i64::MIN);
                        let hi = max.map(i64::from).unwrap_or(i64::MAX);
                        Some(Value::Long(
                            l.saturating_add(i64::from(delta)).clamp(lo, hi),
                        ))
                    }
                    _ => None,
                };
                if let Some(val) = next {
                    let out = self
                        .graph
                        .set_node_literal_param(session, &node, &name, val);
                    self.finish_graph_edit(out)
                } else {
                    InspectorAction::Consumed
                }
            }
            HitTarget::NodeParamSetInt {
                node, name, value, ..
            } => {
                let next = match current_node_param_value(session, &node, &name) {
                    Some(Value::Long(_)) => Value::Long(i64::from(value)),
                    _ => Value::Int(value),
                };
                let out = self
                    .graph
                    .set_node_literal_param(session, &node, &name, next);
                self.finish_graph_edit(out)
            }
            HitTarget::NodeParamSetColor { node, name, rgb } => {
                let r = (f32::from(rgb[0]) / 255.0 * 1000.0).round() / 1000.0;
                let g = (f32::from(rgb[1]) / 255.0 * 1000.0).round() / 1000.0;
                let b = (f32::from(rgb[2]) / 255.0 * 1000.0).round() / 1000.0;
                let next = match current_node_param_value(session, &node, &name) {
                    Some(Value::Vec4(v)) => Some(Value::Vec4([r, g, b, v[3]])),
                    Some(Value::Vec3(_)) => Some(Value::Vec3([r, g, b])),
                    _ => None,
                };
                if let Some(val) = next {
                    let out = self
                        .graph
                        .set_node_literal_param(session, &node, &name, val);
                    self.finish_graph_edit(out)
                } else {
                    InspectorAction::Consumed
                }
            }
            HitTarget::NodeParamReset { node, name } => {
                let out = self.graph.reset_node_literal_param(session, &node, &name);
                if let Some(val) = current_node_param_value(session, &node, &name) {
                    self.sync_popover_value(Some(&node), &name, &val);
                } else {
                    self.graph_ui.param_popover = None;
                }
                self.finish_graph_edit(out)
            }
            HitTarget::NodeParamPromote { node, name, ty } => {
                if let Some(cur) = current_node_param_value(session, &node, &name) {
                    let out = self
                        .graph
                        .promote_node_param(session, &node, &name, &ty, cur);
                    self.finish_graph_edit(out)
                } else {
                    InspectorAction::Consumed
                }
            }
            HitTarget::NodeParamScrub {
                node,
                name,
                component,
            } => {
                if let Some(cur) = current_node_param_value(session, &node, &name) {
                    let ui_meta = self.lookup_param_ui_meta(session, Some(&node), &name);
                    self.graph_ui.scrub = Some(ScrubDrag {
                        node: Some(node),
                        name,
                        record_field: None,
                        component,
                        start_x: px,
                        start_value: cur.clone(),
                        current_value: cur,
                        ui_meta,
                        moved: false,
                    });
                    self.bump();
                }
                InspectorAction::Consumed
            }
            HitTarget::ParamEditBox => InspectorAction::Consumed,
            other => return Err(other),
        };
        Ok(action)
    }
}
