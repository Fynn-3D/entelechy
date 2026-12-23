//! Pretty-printing a [`Graph`] back into `.esn` scene document text.

use entelechy_abi::Value;
use entelechy_graph::{Graph, ParamValue};

/// A graph written as a scene document. One that places no graph lowers
/// back to the same graph; a placed graph's nodes are named by their path
/// (`title.advances`), which shows the plan and does not read back. A
/// file input is written as a caller-supplied image.
pub fn print(graph: &Graph) -> String {
    Printed(graph).to_string()
}

/// A graph as [`print()`] writes it.
struct Printed<'a>(&'a Graph);

impl std::fmt::Display for Printed<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "// {}", self.0.name)?;
        for external in &self.0.externals {
            match self.0.texts.iter().find(|(name, _)| name == external) {
                Some((_, text)) => writeln!(
                    f,
                    "input {external}: Rows<Int> = text {};",
                    entelechy_language::quoted(text)
                )?,
                None => writeln!(f, "input {external}: Image;")?,
            }
        }
        for param in &self.0.params {
            writeln!(
                f,
                "param {}: {} = {};",
                param.name,
                param.ty,
                literal_text(&param.default)
            )?;
        }
        for requirement in &self.0.requirements {
            writeln!(f, "require {requirement};")?;
        }
        for node in &self.0.nodes {
            writeln!(f)?;
            if let Some(adj) = self.0.adjoints.get(&node.id) {
                writeln!(f, "node {}: grad {{", node.id)?;
                if let Some(of) = Graph::adjoint_of(node) {
                    writeln!(f, "    of <- {of};")?;
                }
                if let Some(cot) = Graph::adjoint_cotangent(node) {
                    writeln!(f, "    cotangent <- {cot};")?;
                }
                if let Some(field) = &adj.field {
                    writeln!(f, "    field = {field};")?;
                }
                if adj.weight != 1.0 {
                    writeln!(
                        f,
                        "    weight = {};",
                        literal_text(&Value::Float(adj.weight as f32))
                    )?;
                }
                for port in &adj.targets {
                    if let Some(src) = Graph::adjoint_target(node, port) {
                        let label = if port == "result" {
                            "wrt"
                        } else {
                            port.as_str()
                        };
                        writeln!(f, "    {label} <- {src};")?;
                    }
                }
                for awake in &node.awake {
                    writeln!(f, "    awake = value({}, {});", awake.source, awake.row)?;
                }
                writeln!(f, "}}")?;
                continue;
            }
            writeln!(f, "node {}: {} {{", node.id, node.kernel)?;
            for (port, binding) in &node.inputs {
                writeln!(f, "    {port} {binding};")?;
            }
            for (name, value) in &node.params {
                match value {
                    ParamValue::Literal(value) => {
                        writeln!(f, "    {name} = {};", literal_text(value))?
                    }
                    ParamValue::Graph(param) => writeln!(f, "    {name} = {param};")?,
                }
            }
            if let Some(domain) = &node.domain {
                writeln!(f, "    domain = {domain};")?;
            }
            if node.is_async {
                writeln!(f, "    async = true;")?;
            }
            for awake in &node.awake {
                writeln!(f, "    awake = value({}, {});", awake.source, awake.row)?;
            }
            writeln!(f, "}}")?;
        }
        writeln!(f)?;
        for (name, source) in &self.0.outputs {
            writeln!(f, "output {name} <- {source};")?;
        }
        Ok(())
    }
}
/// Renders a value in the literal grammar shared with `.ent`.
pub fn literal_text(value: &Value) -> String {
    // A scene number reads back as written, without `d`.
    match value {
        Value::Double(v) => format!("{v:?}"),
        Value::Long(v) => v.to_string(),
        Value::Record(members) => format!(
            "[{}]",
            members
                .iter()
                .map(literal_text)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        other => other.to_string(),
    }
}
