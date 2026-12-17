//! Cost estimates are hints only. Source validation and archive ownership
//! remain with the resident driver and the DAG, respectively.
use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::{OnceLock, mpsc};
use std::time::Duration;

use super::{WorkspaceSnapshot, background, default_frontend_threads_from_env, fingerprint};

// Milliseconds per miss and hit probability in thousandths. Both decay
// towards new observations so a burst of edits can outweigh older warm runs.
pub type Samples = BTreeMap<String, [u64; 2]>;

#[derive(Default)]
pub struct Scheduler {
    pub graph: bool,
    path: PathBuf,
    samples: Samples,
    dirty: bool,
    miss: bool,
    warm: usize,
}

fn estimate(sample: [u64; 2]) -> u64 {
    let [ms, hits] = sample;
    // Include one cold load for every four subsequent requests.
    ms.clamp(1, 600_000) * (1000 - hits.min(1000) * 4 / 5) / 1000
}

fn choose(mode: &str, threads: usize, total: u64, span: u64) -> bool {
    match mode {
        "0" => false,
        "1" => true,
        // Discount the potential overlap for metadata and process startup.
        // On heavy chains, isolated incremental archives also avoid rebuilding
        // every live JIT module after a worker restart.
        _ => threads > 1 && (total.saturating_sub(span) > 500 || total >= 3000),
    }
}

impl Scheduler {
    fn path(snap: &WorkspaceSnapshot, index: usize) -> PathBuf {
        let base = super::worker_dir(super::output_root(snap), index);
        let key = fingerprint((
            &snap.features_key,
            &snap.target_triple,
            &snap.jit_opt_level,
            snap.hot_crates.iter().map(|u| (&u.crate_root, &u.hot_deps)).collect::<Vec<_>>(),
        ));
        base.join(format!("schedule-{key:016x}.json"))
    }

    pub fn plan(snap: &WorkspaceSnapshot, index: usize) -> (bool, Samples) {
        let units =
            || snap.hot_crates.iter().filter(|u| !u.is_primary && u.crate_type != "proc-macro");
        if !snap.hot_crates.iter().any(|u| u.is_primary)
            || snap.hot_crates.iter().any(|u| u.rustc_args.is_empty())
            || units().next().is_none()
        {
            return (false, Samples::new());
        }
        let mut samples: Samples = fs::File::open(Self::path(snap, index))
            .ok()
            .and_then(|f| serde_json::from_reader(f.take(256 * 1024)).ok())
            .unwrap_or_default();
        let mut hints = Samples::new();
        let mut spans = BTreeMap::new();
        let mut total = 0;
        for unit in units() {
            let name = &unit.crate_name;
            let sample = samples.remove(name).unwrap_or_else(|| {
                // A bounded, nonrecursive size prior until the first compile.
                let bytes = unit
                    .crate_root
                    .parent()
                    .and_then(|p| fs::read_dir(p).ok())
                    .into_iter()
                    .flatten()
                    .flatten()
                    .take(128)
                    .filter(|f| f.path().extension().is_some_and(|x| x == "rs"))
                    .filter_map(|f| f.metadata().ok())
                    .map(|m| m.len().min(512_000))
                    .sum::<u64>();
                [150 + bytes / 96, 0]
            });
            let cost = estimate(sample);
            hints.insert(name.clone(), sample);
            total += cost;
            let parent = unit
                .hot_deps
                .iter()
                .filter_map(|p| spans.get(p.as_str()))
                .max()
                .copied()
                .unwrap_or(0);
            spans.insert(name.as_str(), parent + cost);
        }
        let span = spans.values().max().copied().unwrap_or(0);
        let mode = std::env::var("CARGO_JIT_DAG").unwrap_or_else(|_| "auto".into());
        let graph = choose(&mode, default_frontend_threads_from_env(&snap.env), total, span);
        background::trace(
            snap,
            format_args!("dag_schedule mode={mode} graph={graph} total_ms={total} span_ms={span}"),
        );
        (graph, hints)
    }

    pub fn install(
        &mut self,
        snap: &WorkspaceSnapshot,
        index: usize,
        graph: bool,
        samples: Samples,
    ) {
        *self = Self {
            graph,
            path: Self::path(snap, index),
            samples,
            dirty: false,
            miss: false,
            warm: 0,
        };
    }

    pub fn cost(&self, name: &str) -> u64 {
        self.samples.get(name).map_or(150, |s| s[0].clamp(1, 600_000))
    }

    pub fn observe(&mut self, name: &str, elapsed: Option<Duration>) {
        let Some([ms, hits]) = self.samples.get_mut(name) else { return };
        *hits = ((*hits).min(1000) * 7 + if elapsed.is_none() { 1000 } else { 0 }) / 8;
        if let Some(duration) = elapsed {
            *ms = ((*ms).clamp(1, 600_000) * 3 + duration.as_millis().min(600_000) as u64) / 4;
            self.miss = true;
        }
        self.dirty = true;
    }

    pub fn save(&mut self) {
        if !self.dirty || !self.path.is_absolute() {
            return;
        }
        self.warm += 1;
        if !self.miss && self.warm < 16 {
            self.dirty = false;
            return;
        }
        // Never block a metadata notification or the archive barrier on
        // advisory history. One writer preserves order across target changes.
        static WRITER: OnceLock<mpsc::SyncSender<(PathBuf, Samples)>> = OnceLock::new();
        let writer = WRITER.get_or_init(|| {
            let (tx, rx) = mpsc::sync_channel::<(PathBuf, Samples)>(2);
            let _ = std::thread::Builder::new().name("jit-history".into()).spawn(move || {
                for (path, samples) in rx {
                    let temp = path.with_extension(format!("{}.tmp", std::process::id()));
                    if let Ok(bytes) = serde_json::to_vec(&samples)
                        && bytes.len() < 256 * 1024
                        && let Ok(mut f) = fs::File::create_new(&temp)
                        && f.write_all(&bytes).and_then(|_| fs::rename(&temp, &path)).is_err()
                    {
                        let _ = fs::remove_file(temp);
                    }
                }
            });
            tx
        });
        if writer.try_send((self.path.clone(), self.samples.clone())).is_ok() {
            self.dirty = false;
            self.miss = false;
            self.warm = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn topology_history_and_overrides() {
        assert!(choose("auto", 4, 1200, 600));
        assert!(!choose("auto", 4, 1200, 1200));
        assert!(!choose("auto", 1, 5000, 100));
        assert!(choose("1", 1, 10, 10));
        assert!(!choose("0", 8, 5000, 100));
        let mut s = Scheduler::default();
        s.samples.insert("x".into(), [4000, 0]);
        assert!(choose("auto", 4, estimate(s.samples["x"]), 4000));
        for _ in 0..16 {
            s.observe("x", None);
        }
        assert!(!choose("auto", 4, estimate(s.samples["x"]), 4000));
        s.observe("x", Some(Duration::from_millis(100)));
        assert!(s.cost("x") < 4000);
    }
}
