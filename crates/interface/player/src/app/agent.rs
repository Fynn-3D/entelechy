//! Optional local resident AI worker supervisor (`--agent` / `ENTELECHY_AGENT_CMD`).

use super::protocol_tap::truncate_chars;

/// Optional local resident AI worker hosted by `entelechy-player --agent <cmd>`.
/// Strictly opt-in via explicit CLI flag or `ENTELECHY_AGENT_CMD` — never
/// triggered by `.esn` scenes or `.entc` capsules.
pub(crate) struct AgentSupervisor {
    pub(crate) cmd: String,
    pub(crate) listen_addr: String,
    pub(crate) session_id: String,
    pub(crate) child: Option<std::process::Child>,
    pub(crate) last_exit: Option<String>,
}

impl AgentSupervisor {
    pub(crate) fn start(cmd: String, listen_addr: String) -> Result<Self, String> {
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let session_id = format!("player-{}-{now_ms}", std::process::id());
        let mut sup = Self {
            cmd,
            listen_addr,
            session_id,
            child: None,
            last_exit: None,
        };
        sup.spawn()?;
        Ok(sup)
    }

    pub(crate) fn spawn(&mut self) -> Result<u32, String> {
        self.stop();
        #[cfg(target_os = "windows")]
        let mut command = {
            let mut c = std::process::Command::new("cmd");
            c.arg("/C").arg(&self.cmd);
            c
        };
        #[cfg(not(target_os = "windows"))]
        let mut command = {
            let mut c = std::process::Command::new("sh");
            c.arg("-c").arg(&self.cmd);
            c
        };
        command
            .env("ENTELECHY_LISTEN", &self.listen_addr)
            .env("ENTELECHY_AGENT_SESSION", &self.session_id)
            .stdin(std::process::Stdio::null());
        let child = command
            .spawn()
            .map_err(|e| format!("failed to launch resident --agent `{}`: {e}", self.cmd))?;
        let pid = child.id();
        self.child = Some(child);
        self.last_exit = None;
        Ok(pid)
    }

    pub(crate) fn poll(&mut self) -> bool {
        if let Some(child) = &mut self.child {
            match child.try_wait() {
                Ok(Some(status)) => {
                    self.last_exit = Some(format!("exited ({status})"));
                    self.child = None;
                    return false;
                }
                Ok(None) => return true,
                Err(err) => {
                    self.last_exit = Some(format!("wait error: {err}"));
                    self.child = None;
                    return false;
                }
            }
        }
        false
    }

    pub(crate) fn status_line(&mut self) -> String {
        if self.poll()
            && let Some(child) = &self.child
        {
            return format!(
                "agent running (pid {}) · {} · {}",
                child.id(),
                self.listen_addr,
                truncate_chars(&self.cmd, 48)
            );
        }
        let why = self.last_exit.as_deref().unwrap_or("stopped");
        format!(
            "agent {why} · {} · run `:agent restart`",
            truncate_chars(&self.cmd, 48)
        )
    }

    pub(crate) fn stop(&mut self) {
        if let Some(mut child) = self.child.take() {
            #[cfg(target_os = "windows")]
            {
                // Terminate the entire `cmd -> node -> cli` process tree so
                // `:agent restart` / `:agent stop` / window close never leave
                // orphan resident workers attached to the same port.
                let pid = child.id().to_string();
                let _ = std::process::Command::new("taskkill")
                    .args(["/PID", &pid, "/T", "/F"])
                    .stdin(std::process::Stdio::null())
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .status();
            }
            let _ = child.kill();
            let _ = child.wait();
            self.last_exit = Some("stopped".to_owned());
        }
    }
}

impl Drop for AgentSupervisor {
    fn drop(&mut self) {
        self.stop();
    }
}
