//! Verifies `Play::frame` delivers dynamic `font` node glyphs on the following frame.

use std::path::PathBuf;

use entelechy_session::Session;
use entelechy_stage::{Frame, Play, View};

const SCENE: &str = "
struct Letterform { code: Int; advance: Int; first: Int; count: Int; lo: Vec2; hi: Vec2; }
kernel t.codes@1 { requires { field.write; } param which: Int = 0; output result: Rows<Int>;
    compute { return if which == 0 { [111, 20013, 73][element()] } else { [73, 73, 0][element()] }; } }
kernel t.copy@1 { requires { field.read; field.write; } input glyphs: Rows<Letterform>; output result: Rows<Letterform>; compute { return sample(glyphs); } }
param which: Int = 0;
node codes: t.codes@1 { which = which; domain = 3; }
node g: font \"fonts/sample.ttf\" { codes <- codes.result; }
node copy: t.copy@1 { glyphs <- g.glyphs; }
output result <- copy.result;
";

#[test]
fn the_players_frames_give_the_glyphs_a_frame_later() {
    let dir: PathBuf =
        std::env::temp_dir().join(format!("entelechy-stage-font-play-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("fonts")).unwrap();
    std::fs::write(
        dir.join("fonts/sample.ttf"),
        entelechy_import::font::sample::latin(),
    )
    .unwrap();
    std::fs::write(dir.join("scene.esn"), SCENE).unwrap();

    let mut session = Session::open(&dir.join("scene.esn"), None, 1 << 22);
    let events = session.sync();
    assert!(session.graph().is_some(), "{events:?}");

    let mut play = Play::new(|| 0.0);
    let view = View {
        window: [8.0, 4.0],
        scale: 1.0,
        rate: 0.0,
        queued: 0,
    };
    for _ in 0..2 {
        assert!(
            matches!(play.frame(&mut session, view), Frame::Shown(_)),
            "{}",
            play.status()
        );
    }
    let handle = session.output(Some("result")).unwrap();
    let words = session.field(handle).unwrap().values().to_vec();
    let codes: Vec<i32> = words.chunks(8).map(|row| row[0] as i32).collect();
    assert_eq!(codes, vec![111, -1, 73]);
    let _ = std::fs::remove_dir_all(&dir);
}
