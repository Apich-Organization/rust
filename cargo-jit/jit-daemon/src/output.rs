//! Drain both child pipes concurrently. A bounded queue propagates IPC backpressure
//! and only the tail of libtest output is retained for summary parsing.
use std::io::{self, Read, Write};
use std::process::Child;
use std::sync::mpsc::{SyncSender, sync_channel};

use cargo_jit_proto::{DaemonEvent, Frame};

pub type Sender = SyncSender<DaemonEvent>;

/// Drain even after disconnect. Closing a resident pipe while the driver
/// writes could abort the daemon or poison the next request.
pub fn forward<W: Write + Send, T>(out: &mut W, run: impl FnOnce(Sender) -> T) -> io::Result<T> {
    std::thread::scope(|scope| {
        let (tx, rx) = sync_channel(8);
        let writer = scope.spawn(move || {
            let mut result = Ok(());
            let mut frame = Frame::default();
            for event in rx {
                if result.is_ok() {
                    result = frame.encode(&event).and_then(|_| frame.send(out));
                }
            }
            result
        });
        let value = run(tx);
        writer.join().map_err(|_| io::Error::other("output worker panicked"))??;
        Ok(value)
    })
}

pub fn reader(
    mut pipe: std::fs::File,
    stderr: bool,
    tx: Option<Sender>,
) -> std::thread::JoinHandle<String> {
    std::thread::spawn(move || {
        if let Some(tx) = tx {
            return pump(pipe, stderr, tx).unwrap_or_default();
        }
        // Dependency errors are returned as a single diagnostic.
        let mut buf = Vec::new();
        let _ = pipe.read_to_end(&mut buf);
        String::from_utf8_lossy(&buf).into_owned()
    })
}

fn pump(mut pipe: impl Read, stderr: bool, tx: Sender) -> io::Result<String> {
    let mut tail = String::new();
    let mut buf = [0; 16384];
    let mut pending = 0;
    loop {
        let n = match pipe.read(&mut buf[pending..]) {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            result => result?,
        };
        let end = pending + n;
        // Hold an incomplete UTF-8 suffix for the next chunk.
        let mut cut = end;
        if n != 0 {
            for i in end.saturating_sub(3)..end {
                if let Err(e) = std::str::from_utf8(&buf[i..end])
                    && e.error_len().is_none()
                {
                    cut = i + e.valid_up_to();
                    break;
                }
            }
        }
        if cut > 0 {
            let data = String::from_utf8_lossy(&buf[..cut]).into_owned();
            if !stderr {
                tail.push_str(&data);
                if tail.len() > 32768 {
                    tail.drain(..tail.ceil_char_boundary(tail.len() - 16384));
                }
            }
            let event =
                if stderr { DaemonEvent::Stderr { data } } else { DaemonEvent::Stdout { data } };
            if tx.send(event).is_err() {
                return Ok(tail);
            }
        }
        if n == 0 {
            return Ok(tail);
        }
        buf.copy_within(cut..end, 0);
        pending = end - cut;
    }
}

pub fn stream(mut child: Child, out: &mut impl Write, is_test: bool) -> io::Result<(i32, String)> {
    let stdout = child.stdout.take().unwrap();
    let stderr = child.stderr.take().unwrap();
    let result = std::thread::scope(|scope| {
        let (tx, rx) = sync_channel(8);
        let err_tx = tx.clone();
        let a = scope.spawn(move || pump(stdout, false, tx));
        let b = scope.spawn(move || pump(stderr, true, err_tx));
        let mut frame = Frame::default();
        for event in rx {
            if let Err(e) = frame.encode(&event).and_then(|_| frame.send(out)) {
                let _ = child.kill();
                return Err(e);
            }
        }
        let tail = a.join().map_err(|_| io::Error::other("stdout worker panicked"))??;
        b.join().map_err(|_| io::Error::other("stderr worker panicked"))??;
        Ok(if is_test { tail } else { String::new() })
    });
    let status = child.wait()?;
    Ok((status.code().unwrap_or(1), result?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_utf8_and_truncated_final_codepoint() {
        let mut bytes = vec![b'a'; 16383];
        bytes.extend("🦀".as_bytes());
        bytes.push(0xf0);
        let (tx, rx) = sync_channel(8);
        pump(bytes.as_slice(), false, tx).unwrap();
        let data: String = rx
            .into_iter()
            .map(|event| match event {
                DaemonEvent::Stdout { data } => data,
                _ => panic!("wrong pipe"),
            })
            .collect();
        assert_eq!(data, String::from_utf8_lossy(&bytes));
    }

    #[test]
    fn disconnected_client_does_not_block_resident_writer() {
        let mut closed = &mut [][..];
        let mut sent = 0;
        let result = forward(&mut closed, |tx| {
            for _ in 0..100 {
                tx.send(DaemonEvent::Stdout { data: "progress".into() }).unwrap();
                sent += 1;
            }
        });
        assert!(result.is_err());
        assert_eq!(sent, 100);
    }

    #[cfg(unix)]
    #[test]
    fn delivers_output_before_child_exits() {
        use std::process::{Command, Stdio};
        let mut child = Command::new("sh")
            .args(["-c", "printf ready; read -r reply && printf '%s' \"$reply\" >&2"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        struct Reply {
            stdin: Option<std::process::ChildStdin>,
            frames: Vec<u8>,
        }
        impl Write for Reply {
            fn write(&mut self, data: &[u8]) -> io::Result<usize> {
                self.frames.extend(data);
                Ok(data.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                if let Some(mut stdin) = self.stdin.take() {
                    stdin.write_all(b"received\n")?;
                }
                Ok(())
            }
        }
        let mut out = Reply { stdin: child.stdin.take(), frames: Vec::new() };
        assert_eq!(stream(child, &mut out, false).unwrap().0, 0);
        let mut frames = out.frames.as_slice();
        assert!(matches!(cargo_jit_proto::read_frame(&mut frames).unwrap(),
            Some(DaemonEvent::Stdout { data }) if data == "ready"));
        assert!(matches!(cargo_jit_proto::read_frame(&mut frames).unwrap(),
            Some(DaemonEvent::Stderr { data }) if data == "received"));
    }
}
