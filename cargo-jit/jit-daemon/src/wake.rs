//! Linux workers sleep on the request pipe and inotify together. Notifications
//! are only hints. Recheck the read set after bursts, overflow and lost watches.
use std::collections::BTreeSet;
use std::fs::File;
use std::io::{self, BufReader};
use std::path::PathBuf;
use std::time::Duration;

use rustix::event::{PollFd, PollFlags, poll};
use rustix::fd::OwnedFd;
use rustix::fs::inotify::{self, CreateFlags, WatchFlags};
use rustix::io::Errno;

#[derive(Default)]
pub struct Wake {
    dirs: BTreeSet<PathBuf>,
    notify: Option<OwnedFd>,
}

impl Wake {
    pub fn arm(&mut self, paths: &[PathBuf]) {
        // Editors commonly replace files by rename. Watch directories, including
        // the nearest existing ancestor of a missing alternative module.
        let mut dirs = BTreeSet::new();
        for path in paths {
            for dir in path.ancestors().skip(1) {
                if dirs.contains(dir) {
                    break;
                }
                if dir.is_dir() {
                    dirs.insert(dir.to_owned());
                    break;
                }
            }
        }
        if self.notify.is_some() && self.dirs == dirs {
            return;
        }
        self.dirs = dirs;
        self.notify = self.subscribe().ok();
    }

    fn subscribe(&self) -> io::Result<OwnedFd> {
        let fd = inotify::init(CreateFlags::NONBLOCK | CreateFlags::CLOEXEC)?;
        let mask = WatchFlags::CLOSE_WRITE
            | WatchFlags::ATTRIB
            | WatchFlags::MOVE
            | WatchFlags::CREATE
            | WatchFlags::DELETE
            | WatchFlags::DELETE_SELF
            | WatchFlags::MOVE_SELF;
        for dir in &self.dirs {
            inotify::add_watch(&fd, dir, mask)?;
        }
        Ok(fd)
    }

    pub fn request(input: &BufReader<File>) -> bool {
        !input.buffer().is_empty()
            || poll(&mut [PollFd::new(input.get_ref(), PollFlags::IN)], 0) != Ok(0)
    }

    pub fn wait(
        &mut self,
        input: &BufReader<File>,
        delay: Option<Duration>,
        paths: &[PathBuf],
    ) -> io::Result<bool> {
        if !input.buffer().is_empty() {
            return Ok(true);
        }
        let timeout = delay.unwrap_or_else(|| {
            if self.notify.is_some() { Duration::from_secs(5) } else { Duration::from_millis(250) }
        });
        let mut fds: [_; 2] = std::array::from_fn(|_| PollFd::new(input.get_ref(), PollFlags::IN));
        let count = if let Some(fd) = &self.notify {
            fds[1] = PollFd::new(fd, PollFlags::IN);
            2
        } else {
            1
        };
        match poll(&mut fds[..count], timeout.as_nanos().div_ceil(1_000_000) as i32) {
            Err(Errno::INTR) => return Ok(false),
            Err(e) => return Err(e.into()),
            Ok(0) => return Ok(false),
            _ => {}
        }
        // Handle a request (including EOF) before any simultaneous file events.
        if !fds[0].revents().is_empty() {
            return Ok(true);
        }
        if let Some(fd) = &self.notify {
            let mut buf = [std::mem::MaybeUninit::uninit(); 8192];
            let mut events = inotify::Reader::new(fd, &mut buf);
            // Bound work under continuous writes. The pipe gets priority on
            // the next poll even if there are still notifications to drain.
            for _ in 0..1024 {
                use inotify::ReadFlags as F;
                match events.next() {
                    Ok(e)
                        if e.events().intersects(
                            F::ISDIR
                                | F::IGNORED
                                | F::QUEUE_OVERFLOW
                                | F::MOVE_SELF
                                | F::DELETE_SELF,
                        ) =>
                    {
                        // A missing parent may now exist, or a watched
                        // directory may have been replaced at the same path.
                        self.notify = None;
                        self.arm(paths);
                        break;
                    }
                    Ok(_) => {}
                    Err(Errno::WOULDBLOCK) => break,
                    Err(_) => {
                        self.notify = None;
                        break;
                    }
                }
            }
        }
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::Write;
    use std::os::unix::net::UnixStream;

    use super::*;

    #[test]
    fn follows_new_parent_and_prioritizes_requests_over_atomic_saves() {
        let root = std::env::temp_dir().join(format!("jit-wake-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let dir = root.join("nested");
        let paths = [dir.join("mod.rs")];
        let (mut client, socket) = UnixStream::pair().unwrap();
        let input = BufReader::new(File::from(OwnedFd::from(socket)));
        let mut wake = Wake::default();
        wake.arm(&paths);
        let delay = Some(Duration::from_secs(2));
        fs::create_dir(&dir).unwrap();
        assert!(!wake.wait(&input, delay, &paths).unwrap());
        assert!(wake.dirs.contains(&dir));
        let tmp = dir.join("tmp");
        fs::write(&tmp, "edit").unwrap();
        fs::rename(tmp, &paths[0]).unwrap();
        let ready = |w: &Wake| {
            poll(&mut [PollFd::new(w.notify.as_ref().unwrap(), PollFlags::IN)], 0).unwrap()
        };
        assert_eq!(ready(&wake), 1);
        client.write_all(b"x").unwrap();
        assert!(Wake::request(&input));
        assert!(wake.wait(&input, delay, &paths).unwrap());
        assert_eq!(ready(&wake), 1);
        use std::io::Read;
        let mut input = input;
        input.read_exact(&mut [0]).unwrap();
        assert!(!wake.wait(&input, delay, &paths).unwrap());
        assert_eq!(ready(&wake), 0);
        drop(client);
        assert!(wake.wait(&input, delay, &paths).unwrap());
        fs::remove_dir_all(root).unwrap();
    }
}
