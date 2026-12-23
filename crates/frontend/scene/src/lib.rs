#![warn(missing_docs)]
//! Scene documents: a parsed `.esn` lowered into the Graph model, with
//! sub-graphs flattened in place.
//!
//! The frontend half of composition: this crate reads and checks what
//! was written (nodes, wiring, domains, `times`, placed sub-graphs,
//! inline Kernels) and hands the loader the inline Kernels to publish.
//! The caller supplies files through a [`Loader`].

pub mod domain;
pub mod edit;
mod lower;
mod place;
mod print;
#[cfg(test)]
mod tests;
mod types;

pub use domain::domain_expr;
pub use print::{literal_text, print};
pub use types::{
    Asset, Declare, DocumentError, FIELDS_OUTPUTS, FILES_OUTPUTS, FONT_OUTPUTS, Feed, FieldsNode,
    Files, FilesNode, FontNode, InlineKernel, Loader, Lowered, MAX_PLACED, Present, Write,
    anonymous_id, publishable_text,
};

use std::collections::BTreeMap;
use std::path::PathBuf;

use entelechy_abi::Value;
use entelechy_graph::Graph;

use lower::lower;

/// Parses a `.esn` document that references published Kernels only.
/// Inline Kernels and sub-graphs take [`load`].
pub fn parse(text: &str) -> Result<Graph, DocumentError> {
    let document = entelechy_language::parse_document(text).map_err(DocumentError::from)?;
    let mut loader = |path: &std::path::Path| -> Result<(PathBuf, String), String> {
        Err(format!(
            "sub-graph `{}` cannot be loaded here",
            path.display()
        ))
    };
    let mut none: Box<Declare<'_>> =
        Box::new(|_, _, _| Ok(entelechy_language::Declarations::default()));
    let lowered = lower(
        &document,
        text,
        "graph",
        std::path::Path::new("."),
        &mut loader,
        &mut none,
        &BTreeMap::new(),
    )?;
    if let Some(inline) = lowered.inline.first() {
        return Err(DocumentError {
            span: inline
                .kernel
                .id
                .as_ref()
                .map(|id| id.span)
                .unwrap_or_default(),
            message: format!(
                "node `{}` carries an inline kernel; load this document through a session",
                inline.node
            ),
        });
    }
    Ok(lowered.graph)
}

/// Lowers a parsed document that places no sub-graphs into a Graph named
/// `name`, reporting inline Kernels for the loader to publish. Anonymous
/// inline Kernels are named by [`anonymous_id`].
pub fn from_document(
    document: &entelechy_language::Document,
    name: &str,
) -> Result<Lowered, DocumentError> {
    let mut loader = |path: &std::path::Path| -> Result<(PathBuf, String), String> {
        Err(format!(
            "sub-graph `{}` cannot be loaded here; use entelechy_scene::load with a loader",
            path.display()
        ))
    };
    let mut none: Box<Declare<'_>> =
        Box::new(|_, _, _| Ok(entelechy_language::Declarations::default()));
    lower(
        document,
        "",
        name,
        std::path::Path::new("."),
        &mut loader,
        &mut none,
        &BTreeMap::new(),
    )
}

/// Lowers a parsed document into a Graph, loading its sub-graphs
/// through `loader` (paths resolved against `base`) and flattening them
/// in place: nodes prefixed with the placing node's name, inputs and
/// params taken from the parent.
pub fn load(
    document: &entelechy_language::Document,
    text: &str,
    name: &str,
    base: &std::path::Path,
    loader: &mut Loader<'_>,
) -> Result<Lowered, DocumentError> {
    let mut none: Box<Declare<'_>> =
        Box::new(|_, _, _| Ok(entelechy_language::Declarations::default()));
    lower(
        document,
        text,
        name,
        base,
        loader,
        &mut none,
        &BTreeMap::new(),
    )
}

/// Loads like [`load`], also resolving every document's `use` items
/// through `declare` for all its Kernels.
pub fn load_with(
    document: &entelechy_language::Document,
    text: &str,
    name: &str,
    base: &std::path::Path,
    loader: &mut Loader<'_>,
    declare: &mut Declare<'_>,
) -> Result<Lowered, DocumentError> {
    lower(
        document,
        text,
        name,
        base,
        loader,
        declare,
        &BTreeMap::new(),
    )
}

/// As [`load_with`], with parameter overrides a node's `times` may read.
pub fn load_with_params(
    document: &entelechy_language::Document,
    text: &str,
    name: &str,
    base: &std::path::Path,
    loader: &mut Loader<'_>,
    declare: &mut Declare<'_>,
    overrides: &BTreeMap<String, Value>,
) -> Result<Lowered, DocumentError> {
    lower(document, text, name, base, loader, declare, overrides)
}
