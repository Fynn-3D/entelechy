//! File inputs: a Field file, an image, a sound or a data table, read again
//! when it changes.

use std::path::{Path, PathBuf};

use entelechy_kernel::{FieldData, Handle, Runtime};

use super::{
    Declared, Inputs, TableElement, head_within, kept_as, put_on_device, read_within, room,
};
use crate::store::{Stamp, Store};
use crate::{Diagnostic, Event};

/// A file an input is read from, and the element a table was read as and
/// the tables its rows named, as they were when it was read.
pub(super) struct Asset {
    pub(super) path: PathBuf,
    stamp: Option<Stamp>,
    table: Option<TableElement>,
    named: Vec<(PathBuf, Option<Stamp>)>,
}

/// Whether `path` sits inside a Host-projected virtual `__world__/` table
/// directory (allowing scenes to declare only the subset of columns they read).
fn is_virtual_world_table(path: &Path) -> bool {
    path.components()
        .any(|c| c.as_os_str() == std::ffi::OsStr::new("__world__"))
}

/// A data table's rows as the element the Kernel reading input `name`
/// lays out; refused when no Kernel reads it.
fn read_table(
    bytes: &[u8],
    extension: &str,
    path: &Path,
    name: &str,
    table: Option<&TableElement>,
    room: usize,
    tables: &dyn Fn(&str) -> Result<Vec<String>, String>,
) -> Result<(FieldData, String), String> {
    let table = table.ok_or_else(|| {
        format!("a data table is read as the Kernel reading it lays out its element, and no published Kernel reads `{name}`")
    })?;
    let element = entelechy_formats::table::Element {
        names: &table.names,
        schema: &table.schema,
    };
    let data = if is_virtual_world_table(path) {
        entelechy_formats::table::decode_subset(bytes, extension, &element, room, tables)?
    } else {
        entelechy_formats::table::decode(bytes, extension, &element, room, tables)?
    };
    let detail = format!("{} row(s) of {}", data.domain().count(), data.schema());
    Ok((data, detail))
}

/// The row names of the table `name` beside `dir` (`name.csv`, else
/// `name.json`), read as any input is, and the file and its stamp noted.
fn table_names(
    store: &dyn Store,
    readable: &dyn Fn(&Path) -> Result<(), String>,
    dir: &Path,
    name: &str,
    noted: &std::cell::RefCell<Vec<(PathBuf, Option<Stamp>)>>,
) -> Result<Vec<String>, String> {
    if name.is_empty() || name.contains(['/', '\\']) || name.starts_with('.') {
        return Err(format!(
            "`{name}` is no table's name: a table is named by its file's stem beside this one"
        ));
    }
    for extension in ["csv", "json"] {
        let path = dir.join(format!("{name}.{extension}"));
        if !store.exists(&path) {
            continue;
        }
        readable(&path)?;
        let bytes = store
            .read(&path)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        noted.borrow_mut().push((path.clone(), store.stamp(&path)));
        return entelechy_formats::table::row_names(&bytes, extension)
            .map_err(|why| format!("{}: {why}", path.display()));
    }
    Err(format!(
        "no table `{name}` beside it ({name}.csv or {name}.json)"
    ))
}

/// A Field file's Field and its line, its header read first and its
/// elements then as words (for uncompressed v1) or inflated from the
/// compressed body (for v2), budget-checked before reading the body.
fn read_field(store: &dyn Store, path: &Path, room: usize) -> Result<(FieldData, String), String> {
    let start = head_within(store, path, room)?;
    let (schema, domain, compression, from) =
        entelechy_formats::file::header_info(&start).map_err(|e| e.to_string())?;
    let data = match compression {
        entelechy_formats::file::Compression::None => {
            let (words, bytes) = store.read_words(path, from).map_err(|e| e.to_string())?;
            entelechy_formats::file::from_words(schema, domain, words, bytes)
                .map_err(|e| e.to_string())?
        }
        kind => {
            let bytes = store.read(path).map_err(|e| e.to_string())?;
            let body = bytes
                .get(from..)
                .ok_or_else(|| "not a Field file: body starts past end of file".to_owned())?;
            entelechy_formats::file::decode_body_for_runtime(schema, domain, kind, body)
                .map_err(|e| e.to_string())?
        }
    };
    let detail = if let Some(blocks) = data.blocks() {
        format!(
            "{} (dct -> {})",
            entelechy_formats::describe(&data),
            blocks.format().name()
        )
    } else if let Some(hint) = data.block_hint() {
        format!(
            "{} (dct -> gpu {})",
            entelechy_formats::describe(&data),
            hint.format.name()
        )
    } else {
        entelechy_formats::describe(&data)
    };
    Ok((data, detail))
}

/// Upper bound on estimated decoded bytes held concurrently by one parallel
/// asset-load wave before adopting and offloading to the device.
const WAVE_MAX_BYTES: u64 = 256 << 20;

/// Conservative estimate of decoded Host bytes for wave sizing so parallel
/// loads stay well inside the Host memory budget.
fn estimate_decoded_bytes(stamp: Option<Stamp>, extension: &str, ty: &str) -> u64 {
    let raw = stamp.and_then(|s| s.length()).unwrap_or(1 << 20);
    if extension == "png" {
        if ty.contains(" as unorm8") {
            raw.saturating_mul(3)
        } else {
            raw.saturating_mul(12)
        }
    } else {
        raw
    }
}

/// An independent non-table asset ready to be read and decoded on any worker.
struct ParallelJob {
    asset: entelechy_scene::Asset,
    stamp: Option<Stamp>,
    extension: String,
    est_bytes: u64,
    has_fallback: bool,
    fallback_element: Option<TableElement>,
}

/// Finalizes a decoded asset (narrowing, fallback layout check, and `Loaded`
/// detail string).
fn finish_decoded(
    data: FieldData,
    detail: String,
    name: &str,
    ty: &str,
    has_fallback: bool,
    fallback_element: Option<&TableElement>,
) -> Result<(FieldData, String), String> {
    let data = kept_as(data, ty)?;
    // A file that stands in for its fallback must be what the
    // fallback gives: one of another layout is refused here,
    // by its name, as a state of another layout restarts.
    if let Some(element) = fallback_element
        && has_fallback
        && !element.takes(data.schema())
    {
        return Err(format!(
            "holds a Field of {}, which is not what `{name}` is read as; reading its fallback, and the next write replaces the file",
            data.schema().describe()
        ));
    }
    let detail = match data.schema().uniform_encoding() {
        Some(encoding) if !data.schema().is_wide() => {
            format!("{detail}, kept as {encoding}")
        }
        _ => detail,
    };
    Ok((data, detail))
}

/// Reads and decodes one independent (non-table) asset against `store`.
fn load_parallel_job(
    store: &dyn Store,
    job: &ParallelJob,
    wave_room: usize,
) -> Result<(FieldData, String), String> {
    let read = match job.asset.bytes {
        false if job.extension == "field" => read_field(store, &job.asset.path, wave_room),
        _ => {
            read_within(store, &job.asset.path, wave_room).and_then(|found| match job.asset.bytes {
                true => entelechy_formats::decode_bytes(&found),
                false => entelechy_formats::decode(
                    &found,
                    &job.asset.path,
                    Some(&job.asset.ty),
                    wave_room,
                ),
            })
        }
    };
    read.and_then(|(data, detail)| {
        finish_decoded(
            data,
            detail,
            &job.asset.name,
            &job.asset.ty,
            job.has_fallback,
            job.fallback_element.as_ref(),
        )
    })
}

impl Inputs {
    /// Adopts one decoded asset (or records `Absent` / `Rejected`) in scene order.
    #[allow(clippy::too_many_arguments)]
    fn commit_asset(
        &mut self,
        store: &dyn Store,
        name: String,
        path: PathBuf,
        has_fallback: bool,
        read: Result<(FieldData, String), String>,
        runtime: &mut Runtime,
        events: &mut Vec<Event>,
        on_device: &mut Vec<Handle>,
    ) {
        let (data, detail) = match read {
            Ok(loaded) => loaded,
            // A missing file with a fallback is absent, not failed.
            Err(_) if !store.exists(&path) && has_fallback => {
                self.forget(runtime.host_mut(), &name);
                events.push(Event::Absent { name, path });
                return;
            }
            Err(error) => {
                events.push(Event::Rejected {
                    path,
                    error: Diagnostic::new(error),
                });
                return;
            }
        };
        match runtime.host_mut().adopt(data) {
            Ok(handle) => {
                self.hold(runtime.host_mut(), &name, handle);
                if put_on_device(runtime, handle) {
                    on_device.push(handle);
                }
                events.push(Event::Loaded { name, path, detail });
            }
            Err(error) => events.push(Event::Rejected {
                path,
                error: Diagnostic::new(error.to_string()),
            }),
        }
    }

    /// Executes a queued parallel wave across available cores and commits its
    /// results in exact scene order.
    fn flush_wave(
        &mut self,
        wave: &mut Vec<ParallelJob>,
        store: &dyn Store,
        runtime: &mut Runtime,
        events: &mut Vec<Event>,
        on_device: &mut Vec<Handle>,
    ) {
        if wave.is_empty() {
            return;
        }
        let wave_room = room(runtime.host());
        let results: Vec<Result<(FieldData, String), String>> = if wave.len() == 1 {
            vec![load_parallel_job(store, &wave[0], wave_room)]
        } else {
            // Schedule largest estimated files first so heavy PNG decodes start
            // immediately while smaller assets fill remaining cores; results are
            // still committed in exact scene order below.
            let mut order: Vec<usize> = (0..wave.len()).collect();
            order.sort_by(|&a, &b| wave[b].est_bytes.cmp(&wave[a].est_bytes));
            let mapped = crate::spread::map(&order, |&idx| {
                load_parallel_job(store, &wave[idx], wave_room)
            });
            let mut ordered: Vec<Option<Result<(FieldData, String), String>>> =
                (0..wave.len()).map(|_| None).collect();
            for (idx, result) in order.into_iter().zip(mapped) {
                ordered[idx] = Some(result);
            }
            ordered
                .into_iter()
                .map(|r| r.expect("every wave item is mapped"))
                .collect()
        };
        for (job, read) in wave.drain(..).zip(results) {
            self.assets.insert(
                job.asset.name.clone(),
                Asset {
                    path: job.asset.path.clone(),
                    stamp: job.stamp,
                    table: None,
                    named: Vec::new(),
                },
            );
            self.commit_asset(
                store,
                job.asset.name,
                job.asset.path,
                job.has_fallback,
                read,
                runtime,
                events,
                on_device,
            );
        }
    }

    /// Reads new or changed input files; forgets undeclared ones.
    pub(super) fn sync_assets(
        &mut self,
        store: &dyn Store,
        declared: &Declared,
        readable: &dyn Fn(&Path) -> Result<(), String>,
        runtime: &mut Runtime,
        events: &mut Vec<Event>,
        on_device: &mut Vec<Handle>,
    ) {
        let Declared {
            graph,
            files,
            tables,
            unread,
        } = *declared;
        let wanted: Vec<entelechy_scene::Asset> = files.assets.clone();
        let stale: Vec<String> = self
            .assets
            .keys()
            .filter(|name| !wanted.iter().any(|asset| &asset.name == *name))
            .cloned()
            .collect();
        for name in stale {
            self.assets.remove(&name);
            self.forget(runtime.host_mut(), &name);
        }

        let max_wave_items = (entelechy_rules::cores().saturating_mul(2)).clamp(2, 16);
        let mut wave: Vec<ParallelJob> = Vec::new();
        let mut wave_est_bytes = 0u64;

        for entelechy_scene::Asset {
            name,
            path,
            ty,
            bytes,
        } in wanted
        {
            let current = store.stamp(&path);
            let extension = entelechy_formats::extension(&path);
            let is_table = !bytes && entelechy_formats::table::is_table(&extension);
            let table = is_table.then(|| tables.get(&name).cloned()).flatten();
            if self.assets.get(&name).is_some_and(|asset| {
                asset.path == path
                    && asset.stamp == current
                    && asset.table == table
                    && asset
                        .named
                        .iter()
                        .all(|(named, stamp)| store.stamp(named) == *stamp)
            }) {
                continue;
            }

            let has_fallback = graph.is_some_and(|g| g.fallback(&name).is_some());
            // Checked at read time, so a refusal reports once per change.
            let access = readable(&path);
            let is_unread_fallback = unread.contains(&path) && has_fallback;

            // Independent non-table files with valid read access are batched
            // into bounded parallel waves; refusals, fallbacks, and tables
            // flush any prior wave first so events stay in exact scene order.
            if access.is_ok() && !is_unread_fallback && !is_table {
                let est = estimate_decoded_bytes(current, &extension, &ty);
                let wave_budget =
                    ((room(runtime.host()) as u64).saturating_mul(4) / 2).min(WAVE_MAX_BYTES);
                let duplicate = wave.iter().any(|job| job.asset.name == name);
                if !wave.is_empty()
                    && (duplicate
                        || wave.len() >= max_wave_items
                        || wave_est_bytes.saturating_add(est) > wave_budget)
                {
                    self.flush_wave(&mut wave, store, runtime, events, on_device);
                    wave_est_bytes = 0;
                }
                wave.push(ParallelJob {
                    asset: entelechy_scene::Asset {
                        name: name.clone(),
                        path,
                        ty,
                        bytes,
                    },
                    stamp: current,
                    extension,
                    est_bytes: est,
                    has_fallback,
                    fallback_element: declared.tables.get(&name).cloned(),
                });
                wave_est_bytes = wave_est_bytes.saturating_add(est);
                continue;
            }

            self.flush_wave(&mut wave, store, runtime, events, on_device);
            wave_est_bytes = 0;

            self.assets.insert(
                name.clone(),
                Asset {
                    path: path.clone(),
                    stamp: current,
                    table: table.clone(),
                    named: Vec::new(),
                },
            );
            if let Err(why) = access {
                self.forget(runtime.host_mut(), &name);
                events.push(Event::Rejected {
                    path,
                    error: Diagnostic::new(why),
                });
                continue;
            }
            // A save a replay does not start from reads as if never made.
            if is_unread_fallback {
                self.forget(runtime.host_mut(), &name);
                events.push(Event::Absent { name, path });
                continue;
            }
            let noted = std::cell::RefCell::new(Vec::new());
            let dir = path.parent().map(Path::to_path_buf).unwrap_or_default();
            let tables_fn = |table: &str| table_names(store, readable, &dir, table, &noted);
            let current_room = room(runtime.host());
            let read = read_within(store, &path, current_room).and_then(|found| {
                read_table(
                    &found,
                    &extension,
                    &path,
                    &name,
                    table.as_ref(),
                    current_room,
                    &tables_fn,
                )
            });
            if let Some(asset) = self.assets.get_mut(&name) {
                asset.named = noted.into_inner();
            }
            let read = read.and_then(|(data, detail)| {
                finish_decoded(
                    data,
                    detail,
                    &name,
                    &ty,
                    has_fallback,
                    declared.tables.get(&name),
                )
            });
            self.commit_asset(
                store,
                name,
                path,
                has_fallback,
                read,
                runtime,
                events,
                on_device,
            );
        }

        self.flush_wave(&mut wave, store, runtime, events, on_device);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::io;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use entelechy_ir::Validated;
    use entelechy_kernel::{
        Backend, Domain, ExecutionError, FieldData, Invocation, Prepared, Runtime, Scalar, Schema,
        Scope,
    };

    use super::*;
    use crate::store::{Kind, Memory};

    struct NoopBackend;
    impl Backend for NoopBackend {
        fn name(&self) -> &'static str {
            "noop"
        }
        fn prepare(&self, _: &Validated) -> Result<Box<dyn Prepared>, String> {
            Err("unused".into())
        }
        fn execute(
            &self,
            _: &dyn Prepared,
            _: &Validated,
            _: &Invocation,
            _: &mut Scope<'_>,
        ) -> Result<Vec<Handle>, ExecutionError> {
            unreachable!()
        }
    }

    struct CountingStore {
        inner: Memory,
        reads: AtomicUsize,
        head_reads: AtomicUsize,
    }

    impl CountingStore {
        fn new(inner: Memory) -> Self {
            Self {
                inner,
                reads: AtomicUsize::new(0),
                head_reads: AtomicUsize::new(0),
            }
        }
    }

    impl Store for CountingStore {
        fn read(&self, path: &Path) -> io::Result<Vec<u8>> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            self.inner.read(path)
        }
        fn read_start(&self, path: &Path, bytes: usize) -> io::Result<Vec<u8>> {
            self.head_reads.fetch_add(1, Ordering::Relaxed);
            self.inner.read_start(path, bytes)
        }
        fn read_words(&self, path: &Path, from: usize) -> io::Result<(Vec<u32>, usize)> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            self.inner.read_words(path, from)
        }
        fn write(&self, path: &Path, bytes: &[u8]) -> io::Result<()> {
            self.inner.write(path, bytes)
        }
        fn remove(&self, path: &Path) -> io::Result<()> {
            self.inner.remove(path)
        }
        fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
            self.inner.rename(from, to)
        }
        fn remove_empty(&self, dir: &Path) -> io::Result<()> {
            self.inner.remove_empty(dir)
        }
        fn kind(&self, path: &Path) -> Option<Kind> {
            self.inner.kind(path)
        }
        fn stamp(&self, path: &Path) -> Option<Stamp> {
            self.inner.stamp(path)
        }
        fn list(&self, dir: &Path) -> io::Result<Vec<PathBuf>> {
            self.inner.list(dir)
        }
        fn canonical(&self, path: &Path) -> io::Result<PathBuf> {
            self.inner.canonical(path)
        }
        fn whole(&self, path: &Path) -> PathBuf {
            self.inner.whole(path)
        }
    }

    #[test]
    fn parallel_asset_loads_preserve_scene_order_and_skip_redundant_png_head_reads() {
        let memory = Memory::default();
        let small_png = entelechy_formats::png::encode(4, 4, &vec![[0.25, 0.5, 0.75, 1.0]; 16]);
        let large_png =
            entelechy_formats::png::encode(32, 32, &vec![[0.8, 0.2, 0.1, 1.0]; 32 * 32]);
        let field_data = FieldData::from_storage(
            Schema::new(vec![Scalar::Float]),
            Domain::Rows(8),
            (0..8).map(|i| (i as f32).to_bits()).collect(),
        )
        .unwrap();
        let field_bytes = entelechy_formats::file::encode_data(&field_data);

        memory.put(Path::new("/a_small.png"), small_png);
        memory.put(Path::new("/b_large.png"), large_png);
        memory.put(
            Path::new("/c_packed.png"),
            entelechy_formats::png::encode(8, 8, &vec![[1.0, 0.0, 0.5, 1.0]; 64]),
        );
        memory.put(Path::new("/d_mesh.field"), field_bytes);
        memory.put(Path::new("/e_denied.png"), vec![0u8; 8]);
        memory.put(
            Path::new("/f_tail.png"),
            entelechy_formats::png::encode(6, 6, &vec![[0.1, 0.9, 0.2, 1.0]; 36]),
        );

        let counting = Arc::new(CountingStore::new(memory));
        let files = entelechy_scene::Files {
            assets: vec![
                entelechy_scene::Asset {
                    name: "a_small".into(),
                    path: PathBuf::from("/a_small.png"),
                    ty: "Image".into(),
                    bytes: false,
                },
                entelechy_scene::Asset {
                    name: "b_large".into(),
                    path: PathBuf::from("/b_large.png"),
                    ty: "Image".into(),
                    bytes: false,
                },
                entelechy_scene::Asset {
                    name: "c_packed".into(),
                    path: PathBuf::from("/c_packed.png"),
                    ty: "Grid<Vec4 as unorm8>".into(),
                    bytes: false,
                },
                entelechy_scene::Asset {
                    name: "d_mesh".into(),
                    path: PathBuf::from("/d_mesh.field"),
                    ty: "Rows<Float>".into(),
                    bytes: false,
                },
                entelechy_scene::Asset {
                    name: "e_denied".into(),
                    path: PathBuf::from("/e_denied.png"),
                    ty: "Image".into(),
                    bytes: false,
                },
                entelechy_scene::Asset {
                    name: "f_tail".into(),
                    path: PathBuf::from("/f_tail.png"),
                    ty: "Grid<Float as unorm8>".into(),
                    bytes: false,
                },
            ],
            ..Default::default()
        };

        let tables = BTreeMap::new();
        let declared = Declared {
            graph: None,
            files: &files,
            tables: &tables,
            unread: &[],
        };
        let readable = |path: &Path| {
            if path == Path::new("/e_denied.png") {
                Err("denied".into())
            } else {
                Ok(())
            }
        };

        let mut runtime = Runtime::with_backend(1 << 20, Box::new(NoopBackend));
        let mut inputs = Inputs::default();
        let mut events = Vec::new();
        let store: Arc<dyn Store> = counting.clone();
        inputs.sync(&store, &declared, &readable, &mut runtime, &mut events);

        let order: Vec<String> = events
            .iter()
            .map(|e| match e {
                Event::Loaded { name, .. } => format!("loaded:{name}"),
                Event::Rejected { path, .. } => format!("rejected:{}", path.display()),
                other => format!("other:{other:?}"),
            })
            .collect();
        assert_eq!(
            order,
            vec![
                "loaded:a_small",
                "loaded:b_large",
                "loaded:c_packed",
                "loaded:d_mesh",
                "rejected:/e_denied.png",
                "loaded:f_tail",
            ]
        );
        // Only the `.field` file needs a leading header read; the 4 PNGs open once.
        assert_eq!(counting.head_reads.load(Ordering::Relaxed), 1);
        assert_eq!(counting.reads.load(Ordering::Relaxed), 5);
        // Verify direct unorm8 schemas arrived packed.
        let packed = inputs.handles()["c_packed"];
        assert_eq!(
            runtime.host().schema(packed).unwrap().to_string(),
            "f:unorm8,f:unorm8,f:unorm8,f:unorm8"
        );
        let gray = inputs.handles()["f_tail"];
        assert_eq!(runtime.host().schema(gray).unwrap().to_string(), "f:unorm8");
    }
}
