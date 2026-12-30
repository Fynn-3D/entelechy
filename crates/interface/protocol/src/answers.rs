//! Answers that wait for their change to land. A `compose` whose scene
//! waits for its Kernels, or a `publish` prepared off the frame, is
//! answered once it lands; frames and other connections go on meanwhile.
//! A connection's requests are answered in order, and one change runs at a
//! time: later requests on the waiting connection, and any other `compose`
//! or `publish`, queue behind it.

use std::collections::VecDeque;
use std::time::Instant;

use serde_json::Value as Json;

use entelechy_session::{Origin, Session};

use crate::create;
use crate::request::Request;
use crate::transport::Incoming;
use crate::wire::events_json;
use crate::{envelope, respond_from};

/// What serves a session to the protocol: the session, and the requests
/// it answers itself first (a window answers `evaluate` with its frame).
pub trait Served {
    /// The session served.
    fn session(&mut self) -> &mut Session;
    /// Its own answer to `incoming` and the quit flag; `None` leaves it to
    /// the protocol.
    fn own(&mut self, incoming: &Incoming) -> Option<(String, bool)> {
        let _ = incoming;
        None
    }
    /// Optional observation hook invoked whenever an incoming Creation Protocol
    /// request is answered (including deferred `compose` / `publish` landings).
    fn on_answered(
        &mut self,
        from: &str,
        op: &str,
        request_json: &str,
        response_json: &str,
        elapsed_ms: f32,
    ) {
        let _ = (from, op, request_json, response_json, elapsed_ms);
    }
}

impl Served for Session {
    fn session(&mut self) -> &mut Session {
        self
    }
}

/// A served session's owed answers: at most one waiting on its change,
/// and the requests queued behind it.
#[derive(Default)]
pub struct Answers {
    waiting: Option<Waiting>,
    queued: VecDeque<Incoming>,
}

/// An answer that waits: the request, its id, and what it waits on.
struct Waiting {
    incoming: Incoming,
    id: Json,
    started: Instant,
    on: On,
}

enum On {
    /// A `compose`, with what its own sync said.
    Scene(Json),
    /// A single or atomic batch `publish` being prepared.
    Kernel(create::PublishInFlight),
}

impl Answers {
    /// Nothing owed.
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether an answer waits for its change to land.
    pub fn waiting(&self) -> bool {
        self.waiting.is_some()
    }

    /// Answers `incoming` now, or after the answer it queues behind; true
    /// when the process should end (a `quit` on standard input).
    pub fn answer(&mut self, served: &mut dyn Served, incoming: Incoming) -> bool {
        let started = Instant::now();
        if let Ok((id, request)) = &incoming.parsed
            && let Err(error) = crate::ops::check(request)
        {
            let response = envelope(id, Err(error));
            notify_answered(served, &incoming, &response, started);
            return send(&incoming, response, false);
        }
        let changes = matches!(
            incoming.op(),
            Some("compose" | "publish" | "trial" | "universe")
        );
        if let Some(waiting) = &self.waiting
            && (changes || waiting.incoming.from == incoming.from)
        {
            self.queued.push_back(incoming);
            return false;
        }
        let targets_universe = incoming
            .parsed
            .as_ref()
            .ok()
            .and_then(|(_, req)| req.get("universe"))
            .and_then(Json::as_str)
            .is_some();
        match incoming.op() {
            Some("compose" | "publish") if !targets_universe => self.begin(served, incoming),
            _ => {
                let (response, quit) = served
                    .own(&incoming)
                    .unwrap_or_else(|| respond_from(served.session(), &incoming));
                notify_answered(served, &incoming, &response, started);
                send(&incoming, response, quit)
            }
        }
    }

    /// Whether an answer waits for its request to land.
    pub fn is_waiting(&self) -> bool {
        self.waiting.is_some()
    }

    /// Answers the waiting request once it lands, then the queue in turn;
    /// true when the process should end.
    pub fn poll(&mut self, served: &mut dyn Served) -> bool {
        let Some(waiting) = &mut self.waiting else {
            return false;
        };
        let session = served.session();
        let origin = Origin::Protocol(waiting.incoming.from.clone());
        let before = session.act_for(origin);
        let done = match &mut waiting.on {
            On::Scene(answer) => {
                // A served session without frames lands the scene here.
                session.sync();
                let landed = session.take_landing();
                (landed.is_some() || !session.scene_waiting()).then(|| {
                    let mut answer = answer.clone();
                    if let (Some(events), Some(landed)) = (answer["events"].as_array_mut(), landed)
                    {
                        events.extend(events_json(&landed));
                    }
                    Ok(answer)
                })
            }
            On::Kernel(publishing) => create::publish_poll(session, publishing),
        };
        session.act_for(before);
        let Some(result) = done else {
            return false;
        };
        let waiting = self.waiting.take().expect("an answer waited");
        let response = envelope(&waiting.id, result);
        notify_answered(served, &waiting.incoming, &response, waiting.started);
        let mut quit = send(&waiting.incoming, response, false);
        for incoming in std::mem::take(&mut self.queued) {
            quit |= self.answer(served, incoming);
        }
        quit
    }

    /// Begins a `compose` or `publish`: answered now when it lands at once,
    /// otherwise kept waiting.
    fn begin(&mut self, served: &mut dyn Served, incoming: Incoming) -> bool {
        let started = Instant::now();
        let (id, request) = match &incoming.parsed {
            Ok((id, request)) => (id.clone(), request),
            Err(error) => {
                let response = envelope(&Json::Null, Err(error.clone()));
                notify_answered(served, &incoming, &response, started);
                return send(&incoming, response, false);
            }
        };
        let session = served.session();
        let before = session.act_for(Origin::Protocol(incoming.from.clone()));
        let begun = match Request::new(request) {
            Err(error) => Begun::Answered(Err(error)),
            Ok(request) if request.op() == "compose" => {
                let head_to_isolate = session.multiverse_head().and_then(|(b, _, _, _, _)| {
                    b.filter(|name| *name != "main").map(str::to_owned)
                });
                let isolate_err = head_to_isolate.and_then(|head_branch| {
                    session
                        .ensure_branch_isolated(&head_branch)
                        .err()
                        .map(crate::wire::failure)
                });
                if let Some(err) = isolate_err {
                    Begun::Answered(Err(err))
                } else {
                    match create::compose_with(session, &request, false) {
                        Ok(answer) if session.scene_waiting() => Begun::Waits(On::Scene(answer)),
                        answered => Begun::Answered(answered),
                    }
                }
            }
            Ok(request) => {
                let isolates = request.get("persist").and_then(Json::as_bool) == Some(true);
                let head_to_isolate = isolates
                    .then(|| {
                        session.multiverse_head().and_then(|(b, _, _, _, _)| {
                            b.filter(|name| *name != "main").map(str::to_owned)
                        })
                    })
                    .flatten();
                let isolate_err = head_to_isolate.and_then(|head_branch| {
                    session
                        .ensure_branch_isolated(&head_branch)
                        .err()
                        .map(crate::wire::failure)
                });
                if let Some(err) = isolate_err {
                    Begun::Answered(Err(err))
                } else {
                    match create::publish_begin(session, &request) {
                        Err(error) => Begun::Answered(Err(error)),
                        Ok(mut publishing) => {
                            match create::publish_poll(session, &mut publishing) {
                                Some(answer) => Begun::Answered(answer),
                                None => Begun::Waits(On::Kernel(publishing)),
                            }
                        }
                    }
                }
            }
        };
        session.act_for(before);
        match begun {
            Begun::Answered(result) => {
                let response = envelope(&id, result);
                notify_answered(served, &incoming, &response, started);
                send(&incoming, response, false)
            }
            Begun::Waits(on) => {
                self.waiting = Some(Waiting {
                    incoming,
                    id,
                    started,
                    on,
                });
                false
            }
        }
    }
}

fn notify_answered(served: &mut dyn Served, incoming: &Incoming, response: &str, started: Instant) {
    let op = incoming.op().unwrap_or("raw");
    let req = match &incoming.parsed {
        Ok((_, request)) => serde_json::to_string(request).unwrap_or_default(),
        Err(err) => err.to_string(),
    };
    let elapsed_ms = started.elapsed().as_secs_f32() * 1000.0;
    served.on_answered(&incoming.from, op, &req, response, elapsed_ms);
}

/// What beginning a change came to.
enum Begun {
    Answered(Result<Json, Json>),
    Waits(On),
}

/// Sends an answer to its request's channel; the return is as
/// [`crate::answer`]'s.
fn send(incoming: &Incoming, response: String, quit: bool) -> bool {
    incoming.reply.send(response);
    if quit && !incoming.local {
        incoming.reply.send(String::new());
    }
    quit && incoming.local
}
