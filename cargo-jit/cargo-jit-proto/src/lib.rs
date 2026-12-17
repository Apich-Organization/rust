//! C/S wire protocol between `cargo jit` (client) and `jit-daemon` (server).

use std::collections::BTreeMap;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

pub const PROTOCOL_VERSION: u32 = 1;
const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct CrateUnit {
    pub name: String,
    #[serde(default)]
    pub crate_name: String,
    #[serde(default)]
    pub crate_type: String,
    pub manifest_path: PathBuf,
    pub source_root: PathBuf,
    #[serde(default)]
    pub crate_root: PathBuf,
    pub is_hot: bool,
    pub edition: String,
    pub rmeta_path: Option<PathBuf>,
    pub dylib_path: Option<PathBuf>,
    #[serde(default)]
    pub rustc_args: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default)]
    pub hot_deps: Vec<String>,
    #[serde(default)]
    pub is_primary: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkspaceSnapshot {
    pub workspace_root: PathBuf,
    #[serde(default)]
    pub cwd: PathBuf,
    #[serde(default)]
    pub target_dir: PathBuf,
    #[serde(default)]
    pub rustc_path: PathBuf,
    pub target_triple: String,
    pub hot_crates: Vec<CrateUnit>,
    pub cold_crates: Vec<CrateUnit>,
    pub changed_files: Vec<PathBuf>,
    pub binary_or_test_target: Option<String>,
    #[serde(default)]
    pub target_kind: Option<String>,
    pub args: Vec<String>,
    #[serde(default)]
    pub test_args: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub test_filter: Option<String>,
    pub precision_depgraph: bool,
    #[serde(default)]
    pub use_cranelift: bool,
    #[serde(default)]
    pub features_key: String,
    #[serde(default)]
    pub jit_opt_level: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "type")]
pub enum ClientRequest {
    /// A boolean acknowledgement precedes the event stream. Only an
    /// explicit false permits the client to execute the command locally.
    Compile {
        rustc: PathBuf,
        cwd: PathBuf,
        args: Vec<String>,
        env: std::collections::BTreeMap<String, String>,
    },
    Run {
        snapshot: WorkspaceSnapshot,
    },
    Test {
        snapshot: WorkspaceSnapshot,
    },
    Status,
    InvalidateCache {
        workspace_root: Option<PathBuf>,
    },
    Shutdown,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct CompileMetrics {
    pub frontend_ms: u64,
    pub jit_ms: u64,
    pub exec_ms: u64,
    pub tier0_functions: usize,
    pub tier1_functions: usize,
    pub poly_functions: usize,
    pub mono_fallback_functions: usize,
    pub cache_hits: usize,
    pub hot_arena_bytes: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct TestSummary {
    pub passed: usize,
    pub failed: usize,
    pub skipped_clean: usize,
    pub isolation_mode: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct DaemonStatus {
    pub protocol_version: u32,
    pub pid: u32,
    pub uptime_secs: u64,
    pub cached_cold_crates: usize,
    pub cached_rmeta_entries: usize,
    pub cached_proc_macros: usize,
    pub code_arena_reserved_bytes: usize,
    pub code_arena_used_bytes: usize,
    pub hot_arena_bytes: usize,
    pub active_sessions: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "event")]
pub enum DaemonEvent {
    Stdout { data: String },
    Stderr { data: String },
    Diagnostic { message: String, is_error: bool },
    AsyncBorrowckWarning { diagnostics: Vec<String> },
    TestSummary(TestSummary),
    CompileMetrics(CompileMetrics),
    Status(DaemonStatus),
    ExitCode { code: i32, invalidated_by_borrowck: bool },
    Error { message: String },
}

/// Reuse storage across streaming events. Keep the header so the coordinator
/// can forward a worker's exact bytes without another JSON encoding pass.
#[derive(Default)]
pub struct Frame(Vec<u8>);

impl Frame {
    pub fn encode(&mut self, value: &impl Serialize) -> io::Result<()> {
        self.0.clear();
        self.0.extend_from_slice(&[0; 4]);
        serde_json::to_writer(&mut self.0, value)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let len = self.0.len() - 4;
        if len > MAX_FRAME_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "frame exceeds maximum allowed size",
            ));
        }
        self.0[..4].copy_from_slice(&(len as u32).to_le_bytes());
        Ok(())
    }

    pub fn send(&self, writer: &mut impl Write) -> io::Result<()> {
        writer.write_all(&self.0)?;
        writer.flush()
    }

    pub fn receive(&mut self, reader: &mut impl Read) -> io::Result<bool> {
        let mut header = [0; 4];
        let count = loop {
            match reader.read(&mut header) {
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                result => break result?,
            }
        };
        if count == 0 {
            return Ok(false);
        }
        reader.read_exact(&mut header[count..])?;
        let len = u32::from_le_bytes(header) as usize;
        if len > MAX_FRAME_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("incoming frame length {len} exceeds maximum"),
            ));
        }
        self.0.resize(4 + len, 0);
        self.0[..4].copy_from_slice(&header);
        reader.read_exact(&mut self.0[4..])?;
        Ok(true)
    }

    fn decode<T: for<'de> Deserialize<'de>>(&self) -> io::Result<T> {
        serde_json::from_slice(&self.0[4..])
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    /// The private worker uses our serializer. Data events need no inspection.
    /// Fall back to the full decoder for other encodings and control messages.
    pub fn control(&self) -> io::Result<Option<DaemonEvent>> {
        let body = &self.0[4..];
        if body.starts_with(br#"{"event":"Stdout","#) || body.starts_with(br#"{"event":"Stderr","#)
        {
            return Ok(None);
        }
        self.decode().map(Some)
    }
}

pub fn write_frame<W: Write, T: Serialize>(writer: &mut W, value: &T) -> io::Result<()> {
    let mut frame = Frame(Vec::with_capacity(256));
    frame.encode(value)?;
    frame.send(writer)
}

pub fn read_frame<R: Read, T: for<'de> Deserialize<'de>>(reader: &mut R) -> io::Result<Option<T>> {
    let mut frame = Frame::default();
    if frame.receive(reader)? { frame.decode().map(Some) } else { Ok(None) }
}

/// Deterministic workspace-scoped endpoint name (Unix socket path or Windows Named Pipe).
pub fn default_endpoint_for_workspace(workspace_root: &Path) -> String {
    let canonical =
        std::fs::canonicalize(workspace_root).unwrap_or_else(|_| workspace_root.to_path_buf());
    let hash = fnv1a_64(canonical.to_string_lossy().as_bytes());
    #[cfg(windows)]
    {
        format!(r"\\.\pipe\cargo-jit-{hash:016x}")
    }
    #[cfg(not(windows))]
    {
        let runtime_dir = std::env::var_os("XDG_RUNTIME_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let sock = runtime_dir.join(format!("cargo-jit-{hash:016x}.sock"));
        let sock_str = sock.to_string_lossy().into_owned();
        if sock_str.len() > 96 { format!("/tmp/cargo-jit-{hash:016x}.sock") } else { sock_str }
    }
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[test]
    fn relay_preserves_bytes_and_distinguishes_truncation_from_eof() {
        let mut frame = Frame::default();
        for (i, event) in [
            DaemonEvent::Stdout { data: "🦀".repeat(8192) },
            DaemonEvent::Stderr { data: r#"{"event":"ExitCode"}"#.into() },
            DaemonEvent::ExitCode { code: 7, invalidated_by_borrowck: false },
        ]
        .iter()
        .enumerate()
        {
            let mut input = Vec::new();
            write_frame(&mut input, event).unwrap();
            assert!(frame.receive(&mut &input[..]).unwrap());
            assert_eq!(frame.control().unwrap().as_ref(), (i == 2).then_some(event));
            let mut relayed = Vec::new();
            frame.send(&mut relayed).unwrap();
            assert_eq!(input, relayed);
            for end in [1, 2, 3, input.len() - 1] {
                assert_eq!(
                    frame.receive(&mut &input[..end]).unwrap_err().kind(),
                    io::ErrorKind::UnexpectedEof
                );
            }
        }
        assert!(!frame.receive(&mut &[][..]).unwrap());
        assert_eq!(
            frame.receive(&mut &u32::MAX.to_le_bytes()[..]).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn frame_round_trip() {
        let req = ClientRequest::Status;
        let mut buf = Vec::new();
        write_frame(&mut buf, &req).unwrap();
        let mut cursor = Cursor::new(buf);
        let decoded: Option<ClientRequest> = read_frame(&mut cursor).unwrap();
        assert_eq!(decoded, Some(req));
        let eof: Option<ClientRequest> = read_frame(&mut cursor).unwrap();
        assert_eq!(eof, None);
    }
}
