//! Standalone zero-backend file inspector (`entelechy inspect <file>...`).
//!
//! Decodes any Host Field file `entelechy_formats` reads (`.field`, `.png`,
//! `.ktx2`, `.dds`, `.ppm`, `.pgm`, `.wav`, `.mid`, `.ies`) using the shared
//! [`entelechy_session::summary::summarize`] statistics core, plus lightweight
//! previews of `.csv` and `.json` data tables.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use entelechy_kernel::{Domain, Number, Scalar};
use entelechy_session::ElementIndex;
use entelechy_session::summary::{FieldSummary, MAX_HISTOGRAM_BUCKETS, ScalarSummary, summarize};
use serde_json::{Value as Json, json};

/// Distinct-value ceiling for automatically displaying a histogram on a
/// single-column `Int`, `Long`, or `Bool` Field without `--histogram`.
const AUTO_HISTOGRAM_LIMIT: usize = 32;

/// Options controlling what `entelechy inspect` prints.
#[derive(Clone, Debug)]
pub struct Options {
    /// Specific element indices or coordinates to inspect (`--at`).
    pub at: Vec<ElementIndex>,
    /// Number of leading elements/rows to print (`--head`, default `4`).
    pub head: usize,
    /// Print discrete `Int`/`Long`/`Bool` histograms on every eligible column.
    pub histogram: bool,
    /// Emit structured JSON instead of human-readable text (`--json`).
    pub json: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            at: Vec::new(),
            head: 4,
            histogram: false,
            json: false,
        }
    }
}

/// Parses an `--at` coordinate (`i`, `x,y`, or `x,y,z`).
pub fn parse_index(text: &str) -> Result<ElementIndex, String> {
    ElementIndex::parse(text)
        .map_err(|_| "--at takes 1, 2, or 3 whole numbers: `i`, `x,y`, or `x,y,z`".to_owned())
}

/// Inspection result for one file.
#[derive(Clone, Debug)]
pub struct Report {
    /// File path as given.
    pub path: PathBuf,
    /// File size on disk in bytes.
    pub file_bytes: usize,
    /// Kind-specific payload.
    pub kind: Kind,
}

/// What a file inspected as: a Host Field or a data table preview.
#[derive(Clone, Debug)]
pub enum Kind {
    /// A decoded Host Field file.
    Field(Box<FieldReport>),
    /// A lightweight CSV or JSON data table preview.
    Table(TableReport),
}

/// Summary of one numerical Field file.
#[derive(Clone, Debug)]
pub struct FieldReport {
    /// Short format tag (e.g. `field v2 shuffle+zlib`, `png`, `ktx2`).
    pub format: String,
    /// Extra detail from the codec (sample rate, track count, block format).
    pub detail: Option<String>,
    /// Element layout string (`i`, `f,f,f,f`, `f:f16,...`).
    pub schema: String,
    /// Uncompressed bytes per element.
    pub element_bytes: usize,
    /// Whether the Field is a 2D RGBA pixel grid (`r`, `g`, `b`, `a` labels).
    pub is_rgba_grid: bool,
    /// Shared per-scalar statistics from [`summarize`].
    pub summary: FieldSummary,
    /// Leading elements (`--head`).
    pub head: Vec<(ElementIndex, Vec<Number>)>,
    /// Queried elements (`--at`).
    pub samples: Vec<(ElementIndex, Vec<Number>)>,
}

/// Lightweight preview of one CSV or JSON data table.
#[derive(Clone, Debug)]
pub struct TableReport {
    /// Table extension (`csv` or `json`).
    pub format: String,
    /// Ordered column/key names.
    pub columns: Vec<String>,
    /// Total rows in the table.
    pub rows: usize,
    /// Leading rows (`--head`).
    pub head: Vec<(usize, Vec<(String, String)>)>,
    /// Queried rows (`--at`).
    pub samples: Vec<(usize, Vec<(String, String)>)>,
}

/// Inspects a single file without opening any execution backend.
pub fn inspect_file(path: &Path, options: &Options) -> Result<Report, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let ext = entelechy_formats::extension(path);
    let kind = if entelechy_formats::table::is_table(&ext) {
        Kind::Table(
            inspect_table(&bytes, &ext, options).map_err(|e| format!("{}: {e}", path.display()))?,
        )
    } else {
        Kind::Field(Box::new(
            inspect_field(&bytes, path, &ext, options)
                .map_err(|e| format!("{}: {e}", path.display()))?,
        ))
    };
    Ok(Report {
        path: path.to_path_buf(),
        file_bytes: bytes.len(),
        kind,
    })
}

fn inspect_table(bytes: &[u8], ext: &str, options: &Options) -> Result<TableReport, String> {
    let entelechy_formats::table::TableData { columns, rows } =
        entelechy_formats::table::inspect(bytes, ext)?;
    let head = rows
        .iter()
        .take(options.head)
        .enumerate()
        .map(|(i, row)| (i, row.clone()))
        .collect();
    let mut samples = Vec::with_capacity(options.at.len());
    for index in &options.at {
        let ElementIndex::Flat(row_idx) = *index else {
            return Err(format!(
                "table row index must be a whole number, found `{index}`"
            ));
        };
        let row = rows
            .get(row_idx as usize)
            .ok_or_else(|| format!("row {row_idx} is out of bounds ({} row(s))", rows.len()))?;
        samples.push((row_idx as usize, row.clone()));
    }
    Ok(TableReport {
        format: ext.to_owned(),
        columns,
        rows: rows.len(),
        head,
        samples,
    })
}

fn inspect_field(
    bytes: &[u8],
    path: &Path,
    ext: &str,
    options: &Options,
) -> Result<FieldReport, String> {
    let format = if ext == "field" {
        match entelechy_formats::file::header_info(bytes) {
            Ok((_, _, entelechy_formats::file::Compression::None, _)) => "field v1".to_owned(),
            Ok((_, _, comp, _)) => format!("field v2 {}", comp.token()),
            Err(_) => "field".to_owned(),
        }
    } else if ext.is_empty() {
        "unknown".to_owned()
    } else {
        ext.to_owned()
    };
    let (data, detail_line) = entelechy_formats::decode(bytes, path, None, usize::MAX)?;
    let base = entelechy_formats::describe(&data);
    let extra = detail_line
        .strip_prefix(&base)
        .unwrap_or(&detail_line)
        .trim();
    let detail = (!extra.is_empty()).then(|| extra.to_owned());

    let domain = data.domain();
    let count = domain.count();
    let summary = summarize(&data);
    let read_at = |flat: u32| -> Result<Vec<Number>, String> {
        let words = data.element(flat).map_err(|e| e.to_string())?;
        Ok(Number::of_element(data.schema(), &words))
    };

    let head_count = options.head.min(count);
    let mut head = Vec::with_capacity(head_count);
    for i in 0..head_count {
        head.push((ElementIndex::of_flat(domain, i), read_at(i as u32)?));
    }
    let mut samples = Vec::with_capacity(options.at.len());
    for &index in &options.at {
        let flat = index.to_flat(domain)?;
        samples.push((index, read_at(flat)?));
    }

    Ok(FieldReport {
        format,
        detail,
        schema: data.schema().to_string(),
        element_bytes: data.schema().element_bytes(),
        is_rgba_grid: data.schema().is_pixel() && matches!(domain, Domain::Grid(_, _)),
        summary,
        head,
        samples,
    })
}

/// Formats one or more inspection reports as human-readable text.
pub fn format_text(reports: &[Report], options: &Options) -> String {
    let mut out = String::new();
    for (idx, report) in reports.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        match &report.kind {
            Kind::Field(field) => write_field_text(&mut out, report, field, options),
            Kind::Table(table) => write_table_text(&mut out, report, table),
        }
    }
    out
}

fn col_label(is_rgba: bool, idx: usize) -> String {
    if is_rgba && idx < 4 {
        ["r", "g", "b", "a"][idx].to_owned()
    } else {
        format!("[{idx}]")
    }
}

fn write_field_text(out: &mut String, report: &Report, field: &FieldReport, options: &Options) {
    let domain = field.summary.domain;
    let count = domain.count();
    let _ = write!(
        out,
        "{}  ({}, {})",
        report.path.display(),
        human_bytes(report.file_bytes),
        field.format
    );
    if let Some(detail) = &field.detail {
        let _ = write!(out, "  {detail}");
    }
    out.push('\n');
    let _ = writeln!(
        out,
        "  domain: {} ({count} elements)",
        format_domain(domain)
    );
    let _ = writeln!(
        out,
        "  schema: {} ({} scalar(s), {} B/elem, {} raw)",
        field.schema,
        field.summary.scalars.len(),
        field.element_bytes,
        human_bytes(count.saturating_mul(field.element_bytes)),
    );

    if !field.summary.scalars.is_empty() {
        out.push_str("  stats:\n");
        for (i, col) in field.summary.scalars.iter().enumerate() {
            let label = col_label(field.is_rgba_grid, i);
            let _ = write!(out, "    {label} ({}): ", scalar_tag(col.scalar));
            if let (Some((min, min_at)), Some((max, max_at))) = (col.min, col.max) {
                let _ = write!(
                    out,
                    "min={} (at {min_at})  max={} (at {max_at})",
                    format_stat_num(min, col.scalar),
                    format_stat_num(max, col.scalar),
                );
                if let Some(mean) = col.mean {
                    let _ = write!(out, "  mean={}", format_float(mean));
                }
                if matches!(col.scalar, Scalar::Float | Scalar::Double)
                    && let Some(rms) = col.rms
                {
                    let _ = write!(out, "  rms={}", format_float(rms));
                }
                let _ = write!(out, "  nonzero={}", col.nonzero);
                if let Some(hist) = &col.histogram {
                    let _ = write!(out, "  distinct={}", hist.len());
                }
            } else {
                out.push_str("no finite values");
            }
            if col.nan + col.inf > 0 {
                let _ = write!(
                    out,
                    "  NONFINITE={} (nan={}, inf={}",
                    col.nan + col.inf,
                    col.nan,
                    col.inf
                );
                if let Some(at) = col.first_nonfinite {
                    let _ = write!(out, ", first at {at}");
                }
                out.push(')');
            }
            out.push('\n');
        }
    }

    let auto_hist = !options.histogram
        && field.summary.scalars.len() == 1
        && field.summary.scalars[0]
            .histogram
            .as_ref()
            .is_some_and(|h| h.len() <= AUTO_HISTOGRAM_LIMIT);
    if options.histogram || auto_hist {
        for (i, col) in field.summary.scalars.iter().enumerate() {
            let label = col_label(field.is_rgba_grid, i);
            let discrete = matches!(col.scalar, Scalar::Int | Scalar::Long | Scalar::Bool);
            match &col.histogram {
                Some(hist) => {
                    let _ = writeln!(out, "  histogram ({label}, {} distinct):", hist.len());
                    for &(val, n) in hist {
                        let key = format_bucket(val, col.scalar);
                        let pct = if count > 0 {
                            (n as f64) * 100.0 / (count as f64)
                        } else {
                            0.0
                        };
                        let _ = writeln!(out, "    {key}: {n} ({pct:.1}%)");
                    }
                }
                None if options.histogram && discrete => {
                    let _ = writeln!(
                        out,
                        "  histogram ({label}): >{MAX_HISTOGRAM_BUCKETS} distinct values"
                    );
                }
                None => {}
            }
        }
    }

    if !field.head.is_empty() {
        let _ = writeln!(out, "  head ({}):", field.head.len());
        for (idx, nums) in &field.head {
            let _ = writeln!(out, "    [{idx}] = {}", format_numbers(nums));
        }
    }
    if !field.samples.is_empty() {
        out.push_str("  at:\n");
        for (idx, nums) in &field.samples {
            let _ = writeln!(out, "    [{idx}] = {}", format_numbers(nums));
        }
    }
}

fn write_table_text(out: &mut String, report: &Report, table: &TableReport) {
    let _ = writeln!(
        out,
        "{}  ({}, {} table)",
        report.path.display(),
        human_bytes(report.file_bytes),
        table.format
    );
    let _ = writeln!(
        out,
        "  rows: {}  columns ({}): {}",
        table.rows,
        table.columns.len(),
        table.columns.join(", ")
    );
    if !table.head.is_empty() {
        let _ = writeln!(out, "  head ({}):", table.head.len());
        for (i, row) in &table.head {
            let _ = writeln!(out, "    [{i}] = {}", format_row(row));
        }
    }
    if !table.samples.is_empty() {
        out.push_str("  at:\n");
        for (i, row) in &table.samples {
            let _ = writeln!(out, "    [{i}] = {}", format_row(row));
        }
    }
}

/// Formats one or more inspection reports as JSON: one object for a single
/// file, or an array of objects when several files were inspected.
pub fn format_json(reports: &[Report]) -> Json {
    let items: Vec<Json> = reports.iter().map(report_json).collect();
    if items.len() == 1 {
        items.into_iter().next().expect("checked")
    } else {
        Json::Array(items)
    }
}

fn report_json(report: &Report) -> Json {
    match &report.kind {
        Kind::Field(field) => {
            let domain = field.summary.domain;
            let mut obj = json!({
                "path": report.path.display().to_string(),
                "kind": "field",
                "format": field.format,
                "file_bytes": report.file_bytes,
                "shape": domain.shape().to_string(),
                "extent": [domain.width(), domain.height(), domain.depth()],
                "count": domain.count(),
                "schema": field.schema,
                "element_bytes": field.element_bytes,
                "columns": field
                    .summary
                    .scalars
                    .iter()
                    .enumerate()
                    .map(|(i, c)| column_json(&col_label(field.is_rgba_grid, i), c))
                    .collect::<Vec<_>>(),
                "head": field.head.iter().map(|(idx, nums)| json!({
                    "at": index_json(*idx),
                    "values": numbers_json(nums),
                })).collect::<Vec<_>>(),
            });
            if let Some(detail) = &field.detail {
                obj["detail"] = json!(detail);
            }
            if !field.samples.is_empty() {
                obj["samples"] = json!(
                    field
                        .samples
                        .iter()
                        .map(|(idx, nums)| json!({
                            "at": index_json(*idx),
                            "values": numbers_json(nums),
                        }))
                        .collect::<Vec<_>>()
                );
            }
            obj
        }
        Kind::Table(table) => {
            let row_json = |&(i, ref row): &(usize, Vec<(String, String)>)| {
                json!({
                    "row": i,
                    "cells": row
                        .iter()
                        .map(|(k, v)| (k.clone(), json!(v)))
                        .collect::<serde_json::Map<String, Json>>(),
                })
            };
            let mut obj = json!({
                "path": report.path.display().to_string(),
                "kind": "table",
                "format": table.format,
                "file_bytes": report.file_bytes,
                "rows": table.rows,
                "columns": table.columns,
                "head": table.head.iter().map(row_json).collect::<Vec<_>>(),
            });
            if !table.samples.is_empty() {
                obj["samples"] = json!(table.samples.iter().map(row_json).collect::<Vec<_>>());
            }
            obj
        }
    }
}

fn column_json(label: &str, col: &ScalarSummary) -> Json {
    let mut obj = json!({
        "label": label,
        "scalar": scalar_tag(col.scalar),
        "nonzero": col.nonzero,
    });
    if let Some((min, at)) = col.min {
        obj["min"] = stat_num_json(min, col.scalar);
        obj["min_at"] = index_json(at);
    }
    if let Some((max, at)) = col.max {
        obj["max"] = stat_num_json(max, col.scalar);
        obj["max_at"] = index_json(at);
    }
    if let Some(mean) = col.mean {
        obj["mean"] = json!(mean);
    }
    if let Some(rms) = col.rms {
        obj["rms"] = json!(rms);
    }
    if col.nan + col.inf > 0 {
        obj["nonfinite"] = json!(col.nan + col.inf);
        obj["nan"] = json!(col.nan);
        obj["inf"] = json!(col.inf);
        if let Some(at) = col.first_nonfinite {
            obj["first_nonfinite"] = index_json(at);
        }
    }
    if let Some(hist) = &col.histogram {
        obj["distinct"] = json!(hist.len());
        obj["histogram"] = json!(
            hist.iter()
                .map(|&(k, v)| json!({ "value": format_bucket(k, col.scalar), "count": v }))
                .collect::<Vec<_>>()
        );
    }
    obj
}

fn index_json(idx: ElementIndex) -> Json {
    match idx {
        ElementIndex::Flat(i) => json!(i),
        ElementIndex::Grid(x, y) => json!([x, y]),
        ElementIndex::Volume(x, y, z) => json!([x, y, z]),
    }
}

fn number_json(n: Number) -> Json {
    match n {
        Number::Float(v) => json!(v),
        Number::Double(v) => json!(v),
        Number::Int(v) => json!(v),
        Number::Long(v) => json!(v),
        Number::Bool(v) => json!(v),
    }
}

fn numbers_json(nums: &[Number]) -> Json {
    match nums {
        [one] => number_json(*one),
        many => Json::Array(many.iter().copied().map(number_json).collect()),
    }
}

fn stat_num_json(v: f64, scalar: Scalar) -> Json {
    match scalar {
        Scalar::Int | Scalar::Long => json!(v as i64),
        Scalar::Bool => json!(v != 0.0),
        Scalar::Float | Scalar::Double => json!(v),
    }
}

fn scalar_tag(s: Scalar) -> &'static str {
    match s {
        Scalar::Float => "f",
        Scalar::Double => "d",
        Scalar::Int => "i",
        Scalar::Long => "l",
        Scalar::Bool => "b",
    }
}

fn format_bucket(val: i64, scalar: Scalar) -> String {
    if scalar == Scalar::Bool {
        (val != 0).to_string()
    } else {
        val.to_string()
    }
}

fn format_domain(domain: Domain) -> String {
    match domain {
        Domain::Rows(n) => format!("Rows {n}"),
        Domain::Grid(w, h) => format!("Grid {w}x{h}"),
        Domain::Volume(w, h, d) => format!("Volume {w}x{h}x{d}"),
    }
}

fn format_stat_num(v: f64, scalar: Scalar) -> String {
    match scalar {
        Scalar::Int | Scalar::Long => format!("{}", v as i64),
        Scalar::Bool => (v != 0.0).to_string(),
        Scalar::Float | Scalar::Double => format_float(v),
    }
}

fn format_float(v: f64) -> String {
    if !v.is_finite() {
        return v.to_string();
    }
    if v == 0.0 {
        return "0".to_owned();
    }
    let abs = v.abs();
    if (1e-4..1e6).contains(&abs) {
        format!("{v:.6}")
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_owned()
    } else {
        format!("{v:.4e}")
    }
}

fn format_numbers(nums: &[Number]) -> String {
    nums.iter()
        .map(|n| match n {
            Number::Float(v) => format_float(f64::from(*v)),
            Number::Double(v) => format_float(*v),
            Number::Int(v) => v.to_string(),
            Number::Long(v) => v.to_string(),
            Number::Bool(v) => v.to_string(),
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn format_row(row: &[(String, String)]) -> String {
    row.iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn human_bytes(bytes: usize) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    if bytes < 1024 {
        format!("{bytes} B")
    } else if (bytes as f64) < MIB {
        format!("{:.1} KiB", bytes as f64 / KIB)
    } else {
        format!("{:.2} MiB", bytes as f64 / MIB)
    }
}
