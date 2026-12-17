//! Monitor both files (in-place saves) and directories (atomic replacement).
//! kqueue is polled alongside the worker pipe so foreground requests win.
use std::collections::BTreeSet;
use std::fs::File;
use std::io::{self, BufReader};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::path::PathBuf;
use std::time::Duration;

use rustix::event::{PollFd, PollFlags, poll};

#[derive(Default)]
pub struct Wake {
    queue: Option<OwnedFd>,
    files: Vec<File>,
    paths: BTreeSet<PathBuf>,
}

impl Wake {
    pub fn arm(&mut self, paths: &[PathBuf]) {
        let mut targets = BTreeSet::new();
        for path in paths {
            if path.is_file() {
                targets.insert(path.clone());
            }
            if let Some(dir) = path.ancestors().skip(1).find(|p| p.is_dir()) {
                targets.insert(dir.to_owned());
            }
        }
        if self.queue.is_some() && self.paths == targets {
            return;
        }
        *self = Self::default();
        *self = Self::subscribe(targets).unwrap_or_default();
    }

    fn subscribe(paths: BTreeSet<PathBuf>) -> io::Result<Self> {
        // Leave headroom for the compiler and linker on small fd limits.
        let mut limit = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
        // SAFETY: limit is a writable rlimit record.
        if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) } != 0
            || paths.len() > 1024.min(limit.rlim_cur as usize / 2)
        {
            return Err(io::ErrorKind::Unsupported.into());
        }
        let fd = unsafe { libc::kqueue() };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: kqueue returned a fresh descriptor.
        let queue = unsafe { OwnedFd::from_raw_fd(fd) };
        rustix::io::fcntl_setfd(&queue, rustix::io::FdFlags::CLOEXEC)?;
        let mut files = Vec::with_capacity(paths.len());
        let mut changes = Vec::with_capacity(paths.len());
        for path in &paths {
            let file = File::open(path)?;
            changes.push(libc::kevent {
                ident: file.as_raw_fd() as usize,
                filter: libc::EVFILT_VNODE,
                flags: libc::EV_ADD | libc::EV_CLEAR,
                fflags: libc::NOTE_WRITE
                    | libc::NOTE_ATTRIB
                    | libc::NOTE_RENAME
                    | libc::NOTE_DELETE
                    | libc::NOTE_REVOKE
                    | libc::NOTE_EXTEND,
                data: 0,
                udata: std::ptr::null_mut(),
            });
            files.push(file);
        }
        // SAFETY: changes and descriptors stay alive through registration.
        if unsafe {
            libc::kevent(
                fd,
                changes.as_ptr(),
                changes.len() as i32,
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
            )
        } < 0
        {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { queue: Some(queue), files, paths })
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
        let mut fds = vec![PollFd::new(input.get_ref(), PollFlags::IN)];
        if let Some(queue) = &self.queue {
            fds.push(PollFd::new(queue, PollFlags::IN));
        }
        let timeout =
            delay.unwrap_or(Duration::from_millis(if self.files.is_empty() { 250 } else { 5000 }));
        match poll(&mut fds, timeout.as_nanos().div_ceil(1_000_000) as i32) {
            Err(rustix::io::Errno::INTR) | Ok(0) => Ok(false),
            Err(e) => Err(e.into()),
            Ok(_) if !fds[0].revents().is_empty() => Ok(true),
            Ok(_) => {
                // A rename detaches the vnode. Reopen after coalescing a burst.
                self.queue = None;
                self.files.clear();
                self.arm(paths);
                Ok(false)
            }
        }
    }
}
