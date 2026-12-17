//! Host process and pipe operations. Scheduling and the frame protocol are shared.
use std::io;
use std::process::ChildStdout;
#[cfg(unix)]
pub type Client = std::os::unix::net::UnixStream;
#[cfg(windows)]
pub type Client = std::fs::File;

pub fn daemon_image() -> io::Result<std::path::PathBuf> {
    if cfg!(target_os = "linux") { Ok("/proc/self/exe".into()) } else { std::env::current_exe() }
}

pub fn native_binary(header: [u8; 4]) -> bool {
    if cfg!(windows) {
        header.starts_with(b"MZ")
    } else if cfg!(target_os = "macos") {
        // Thin 64-bit Mach-O and universal binaries.
        matches!(u32::from_be_bytes(header), 0xcffaedfe | 0xfeedfacf | 0xcafebabe | 0xcafebabf)
    } else {
        header == *b"\x7fELF"
    }
}

#[cfg(unix)]
pub fn wait_output(pipe: &ChildStdout, client: &Client) -> io::Result<()> {
    use rustix::event::{PollFd, PollFlags, poll};
    let mut fds = [PollFd::new(pipe, PollFlags::IN), PollFd::new(client, PollFlags::IN)];
    loop {
        match poll(&mut fds, -1) {
            Err(rustix::io::Errno::INTR) => continue,
            result => {
                result?;
                break;
            }
        }
    }
    if !fds[1].revents().is_empty() {
        return Err(io::ErrorKind::ConnectionAborted.into());
    }
    Ok(())
}

#[cfg(windows)]
pub fn wait_output(pipe: &ChildStdout, client: &Client) -> io::Result<()> {
    use std::os::windows::io::AsRawHandle;

    use windows_sys::Win32::System::Pipes::PeekNamedPipe;
    let available = |handle| {
        let mut bytes = 0;
        // SAFETY: handles are borrowed, and no buffer is supplied for this size query.
        if unsafe {
            PeekNamedPipe(
                handle,
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
                &mut bytes,
                std::ptr::null_mut(),
            )
        } == 0
        {
            return Err(io::Error::last_os_error());
        }
        Ok(bytes)
    };
    let mut delay = 1;
    while available(pipe.as_raw_handle())? == 0 {
        if available(client.as_raw_handle())? != 0 {
            return Err(io::ErrorKind::ConnectionAborted.into());
        }
        std::thread::sleep(std::time::Duration::from_millis(delay));
        delay = (delay * 2).min(8);
    }
    Ok(())
}

#[cfg(windows)]
pub fn rss(pid: u32) -> Option<usize> {
    use windows_sys::Win32::System::ProcessStatus::*;
    use windows_sys::Win32::System::Threading::*;
    // SAFETY: the process handle is closed after the synchronous query.
    unsafe {
        let h = OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, 0, pid);
        if h.is_null() {
            return None;
        }
        let mut counters: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
        let ok =
            GetProcessMemoryInfo(h, &mut counters, size_of::<PROCESS_MEMORY_COUNTERS>() as u32);
        windows_sys::Win32::Foundation::CloseHandle(h);
        (ok != 0).then_some(counters.WorkingSetSize)
    }
}

#[cfg(target_os = "macos")]
pub fn rss(pid: u32) -> Option<usize> {
    // SAFETY: libproc writes at most the supplied structure size.
    unsafe {
        let mut info: libc::proc_taskinfo = std::mem::zeroed();
        let size = size_of_val(&info) as i32;
        let n =
            libc::proc_pidinfo(pid as i32, libc::PROC_PIDTASKINFO, 0, (&raw mut info).cast(), size);
        (n == size).then_some(info.pti_resident_size as usize)
    }
}

#[cfg(not(any(windows, target_os = "macos")))]
pub fn rss(pid: u32) -> Option<usize> {
    let status = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    status
        .lines()
        .find(|line| line.starts_with("VmRSS:"))?
        .split_whitespace()
        .nth(1)?
        .parse::<usize>()
        .ok()?
        .checked_mul(1024)
}

#[cfg(windows)]
pub fn file_id(file: &std::fs::File) -> io::Result<(u32, u64, i64)> {
    use std::os::windows::io::AsRawHandle;

    use windows_sys::Win32::Storage::FileSystem::*;
    // SAFETY: both calls write a fixed-size record to the matching buffer.
    unsafe {
        let mut basic: FILE_BASIC_INFO = std::mem::zeroed();
        let mut info: BY_HANDLE_FILE_INFORMATION = std::mem::zeroed();
        if GetFileInformationByHandle(file.as_raw_handle(), &mut info) == 0
            || GetFileInformationByHandleEx(
                file.as_raw_handle(),
                FileBasicInfo,
                (&raw mut basic).cast(),
                size_of_val(&basic) as u32,
            ) == 0
        {
            return Err(io::Error::last_os_error());
        }
        Ok((
            info.dwVolumeSerialNumber,
            (u64::from(info.nFileIndexHigh) << 32) | u64::from(info.nFileIndexLow),
            basic.ChangeTime,
        ))
    }
}

#[cfg(windows)]
pub fn attributes(path: &std::path::Path) -> io::Result<std::fs::File> {
    use std::os::windows::fs::OpenOptionsExt;

    use windows_sys::Win32::Storage::FileSystem::{
        FILE_FLAG_BACKUP_SEMANTICS, FILE_READ_ATTRIBUTES,
    };
    std::fs::File::options()
        .access_mode(FILE_READ_ATTRIBUTES)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(path)
}

#[cfg(windows)]
pub fn exited(pid: u32) -> bool {
    use windows_sys::Win32::Foundation::*;
    use windows_sys::Win32::System::Threading::*;
    // Access denied or a recycled PID means we must keep the owner's files.
    unsafe {
        let handle = OpenProcess(PROCESS_SYNCHRONIZE, 0, pid);
        if handle.is_null() {
            return GetLastError() == ERROR_INVALID_PARAMETER;
        }
        let exited = WaitForSingleObject(handle, 0) == WAIT_OBJECT_0;
        CloseHandle(handle);
        exited
    }
}

#[cfg(target_os = "macos")]
pub fn exited(pid: u32) -> bool {
    // Signal 0 only queries existence. Never pass a process group.
    i32::try_from(pid).is_ok_and(|pid| {
        pid > 0
            && unsafe { libc::kill(pid, 0) } < 0
            && io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
    })
}

#[cfg(not(any(windows, target_os = "macos")))]
pub fn exited(pid: u32) -> bool {
    std::path::Path::new("/proc/self").exists()
        && matches!(std::path::Path::new("/proc").join(pid.to_string()).try_exists(), Ok(false))
}
