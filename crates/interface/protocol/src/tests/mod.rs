use super::*;
use crate::wire::diagnostic_json;
use entelechy_kernel::Value;

mod attention_and_multiverse;
mod core;
mod data_and_capsule;
mod grad_and_solve;
mod organ;
mod trial_and_compose;

/// A picture of 8 by 8 texels, the whole scene a request is put to.
const SCENE: &str = "node gradient: kernel { requires { field.write; } output result: Image; domain = vec2(8, 8); compute { return vec4(coord().x / 8.0, coord().y / 8.0, 0.5, 1.0); } }\noutput result <- gradient.result;\n";

/// A session over [`SCENE`], written into a directory of its own.
fn session(name: &str) -> (std::path::PathBuf, Session) {
    let dir =
        std::env::temp_dir().join(format!("entelechy-protocol-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("scene.esn"), SCENE).unwrap();
    let session = Session::open(
        &dir.join("scene.esn"),
        None,
        entelechy_session::DEFAULT_BUDGET_WORDS,
    );
    (dir, session)
}
