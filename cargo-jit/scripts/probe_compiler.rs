//! Fail a single producer only after the primary reports analysis.
use std::{env, fs, process, thread, time::Duration};

fn main() {
    let exe = env::current_exe().unwrap();
    let root = exe.parent().unwrap().parent().unwrap();
    let args: Vec<_> = env::args_os().skip(1).collect();
    let cold = env!("PROBE_FAILURE") == "cold link";
    let intercept = if cold {
        args.iter().any(|arg| {
            let arg = arg.to_string_lossy();
            arg.starts_with('@') && arg.contains("cold_bundle_")
        })
    } else {
        args.iter().any(|arg| arg == "--json=artifacts")
            && args.iter().any(|arg| arg == "--crate-type=rlib")
    };
    let failed = root.join("failed");
    if intercept && !failed.exists() {
        // Forward rustc's artifact notifications before failing the archive.
        if !cold {
            let status = process::Command::new(env!("PROBE_RUSTC")).args(&args).status().unwrap();
            if !status.success() {
                process::exit(status.code().unwrap_or(1));
            }
        }
        for _ in 0..1500 {
            if fs::read_to_string(root.join("trace"))
                .is_ok_and(|s| s.contains("phase=dep_info_analysis"))
            {
                fs::write(failed, []).unwrap();
                eprintln!("intentional {} failure", env!("PROBE_FAILURE"));
                process::exit(1);
            }
            thread::sleep(Duration::from_millis(20));
        }
        panic!("primary blocked on {}", env!("PROBE_FAILURE"));
    }
    let status = process::Command::new(env!("PROBE_RUSTC")).args(args).status().unwrap();
    process::exit(status.code().unwrap_or(1));
}
