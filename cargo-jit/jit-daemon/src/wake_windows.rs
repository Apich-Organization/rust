//! Wait on the foreground mailbox and directory notifications together.
//! Keep the request event first, including during simultaneous editor saves.
use std::collections::BTreeSet;
use std::io;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::path::PathBuf;
use std::time::Duration;

use windows_sys::Win32::Foundation::*;
use windows_sys::Win32::Storage::FileSystem::*;
use windows_sys::Win32::System::Threading::*;

pub struct Mailbox(OwnedHandle);
impl Mailbox {
    pub fn new() -> io::Result<Self> {
        // SAFETY: unnamed auto-reset event, no inherited handles.
        let h = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        if h.is_null() {
            return Err(io::Error::last_os_error());
        }
        Ok(Self(unsafe { OwnedHandle::from_raw_handle(h) }))
    }
    pub fn notify(&self) {
        unsafe {
            SetEvent(self.0.as_raw_handle());
        }
    }
}

struct Change(usize);
impl Drop for Change {
    fn drop(&mut self) {
        // These are search handles, not CloseHandle-compatible objects.
        unsafe {
            FindCloseChangeNotification(self.0 as HANDLE);
        }
    }
}

#[derive(Default)]
pub struct Wake {
    dirs: BTreeSet<PathBuf>,
    changes: Vec<Change>,
}

impl Wake {
    pub fn arm(&mut self, paths: &[PathBuf]) {
        let dirs: BTreeSet<_> = paths
            .iter()
            .filter_map(|path| path.ancestors().skip(1).find(|p| p.is_dir()).map(PathBuf::from))
            .collect();
        if self.dirs == dirs {
            return;
        }
        *self = Self::default();
        // WaitForMultipleObjects supports at most 64 handles. For larger sets
        // use the timed validation path instead of silently missing directories.
        if dirs.len() > 63 {
            return;
        }
        let mut changes = Vec::new();
        for dir in &dirs {
            let path: Vec<u16> = dir.as_os_str().encode_wide().chain([0]).collect();
            // SAFETY: path is a NUL-terminated UTF-16 string.
            let h = unsafe {
                FindFirstChangeNotificationW(
                    path.as_ptr(),
                    0,
                    FILE_NOTIFY_CHANGE_FILE_NAME
                        | FILE_NOTIFY_CHANGE_DIR_NAME
                        | FILE_NOTIFY_CHANGE_LAST_WRITE
                        | FILE_NOTIFY_CHANGE_SIZE
                        | FILE_NOTIFY_CHANGE_ATTRIBUTES,
                )
            };
            if h == INVALID_HANDLE_VALUE {
                return;
            }
            changes.push(Change(h as usize));
        }
        self.dirs = dirs;
        self.changes = changes;
    }

    pub fn wait(&mut self, mailbox: &Mailbox, delay: Option<Duration>) -> io::Result<bool> {
        let mut handles = vec![mailbox.0.as_raw_handle()];
        handles.extend(self.changes.iter().map(|h| h.0 as HANDLE));
        let timeout = delay.unwrap_or(Duration::from_millis(if self.changes.is_empty() {
            250
        } else {
            5000
        }));
        // SAFETY: the owned event and all search handles outlive the wait.
        let index = unsafe {
            WaitForMultipleObjects(
                handles.len() as u32,
                handles.as_ptr(),
                0,
                timeout.as_nanos().div_ceil(1_000_000) as u32,
            )
        };
        match index {
            WAIT_OBJECT_0 => Ok(true),
            WAIT_TIMEOUT => Ok(false),
            WAIT_FAILED => Err(io::Error::last_os_error()),
            n if (n as usize) < handles.len() => {
                if unsafe { FindNextChangeNotification(handles[n as usize]) } == 0 {
                    *self = Self::default();
                }
                Ok(false)
            }
            _ => Err(io::ErrorKind::InvalidData.into()),
        }
    }
}
