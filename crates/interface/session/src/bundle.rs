//! Compiled scene bundles, re-exported from pure `entelechy-capsule`, with
//! host-side file trailer reading (`read_trailer`).

use std::fs::File;
use std::path::Path;

pub use entelechy_capsule::bundle::*;

/// Seeks to the end of `path` and reads an appended [`Standalone`] trailer when
/// present, without reading the runner image itself into memory.
pub fn read_trailer(path: &Path) -> Result<Option<Standalone>, String> {
    let label = path.display().to_string();
    let file = File::open(path).map_err(|e| format!("{label}: {e}"))?;
    read_trailer_from(file, &label)
}
