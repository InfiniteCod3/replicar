//! Converting many replays: one file per replay, several in parallel, and a Parquet index.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use replicar_format::{Columns, WriteOptions};
use sha2::{Digest, Sha256};

use crate::{Config, Conversion, Converter, Error, Meshes};

macro_rules! pstructs {
    ($($(#[$d:meta])+ struct $s:ident $(<$lt:lifetime>)? { $($f:ident: $t:ty),+ $(,)? })+) => {$(
        $(#[$d])+ pub struct $s $(<$lt>)? { $(pub $f: $t),+ }
    )+};
}
pstructs! {
    /// One replay to convert: its input and output, and the names the index gives them.
    #[derive(Debug, Clone)]
    struct Job { input: PathBuf, output: PathBuf, replay: String, file: String }
    /// One row of the index.
    #[derive(Debug, Default, Clone, PartialEq)]
    struct IndexRow {
        replay: String, file: String, sha256: Option<String>, error: Option<String>,
        rows: Option<u32>, duration_seconds: Option<f32>, map: Option<String>, players: Option<u8>,
        blue_players: Option<u8>, orange_players: Option<u8>, blue_score: Option<i32>,
        orange_score: Option<i32>, segments: Option<u32>,
    }
    /// What `convert_jobs` tells its caller as it goes.
    struct Report<'a> {
        progress: &'a (dyn Fn(usize, usize, &IndexRow) + Sync),
        checkpoint: &'a (dyn Fn(&[IndexRow]) + Sync),
    }
}

/// How many finished replays apart `convert_jobs` hands its rows to the checkpoint.
pub const CHECKPOINT_EVERY: usize = 100;

/// Converts the replay at `input` and writes it to `output`, creating its folder.
pub fn convert_file(
    converter: &Converter,
    input: &Path,
    output: &Path,
    options: &WriteOptions,
) -> Result<Conversion, Error> {
    let bytes = std::fs::read(input).map_err(|e| Error::Io(format!("{}: {e}", input.display())))?;
    let conv = converter.convert(&bytes)?;
    if let Some(p) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(p).map_err(|e| Error::Io(e.to_string()))?;
    }
    conv.write(output, options)?;
    Ok(conv)
}

fn replays(dir: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let p = entry?.path();
        if p.is_dir() {
            replays(&p, out)?;
        } else if p.extension().is_some_and(|e| e == "replay") {
            out.push(p);
        }
    }
    Ok(())
}

/// Every `.replay` under `input`, each to the same relative path under `output` with `.parquet`.
pub fn folder_jobs(input: &Path, output: &Path) -> Result<Vec<Job>, Error> {
    let mut paths = Vec::new();
    replays(input, &mut paths).map_err(|e| Error::Io(format!("{}: {e}", input.display())))?;
    paths.sort();
    Ok(paths
        .into_iter()
        .map(|path| {
            let rel = path.strip_prefix(input).unwrap_or(&path).to_path_buf();
            Job {
                replay: rel.to_string_lossy().replace('\\', "/"),
                file: rel
                    .with_extension("parquet")
                    .to_string_lossy()
                    .replace('\\', "/"),
                output: output.join(&rel).with_extension("parquet"),
                input: path,
            }
        })
        .collect())
}

fn row_of_file(job: &Job) -> IndexRow {
    let mut r = IndexRow {
        replay: job.replay.clone(),
        file: job.file.clone(),
        ..IndexRow::default()
    };
    match replicar_format::read(&job.output, Some(&["replay_time"])) {
        Ok((hdr, batch)) => {
            let times: &[f32] = batch
                .column(0)
                .as_any()
                .downcast_ref::<replicar_format::arrow::Float32Array>()
                .map_or(&[], |t| t.values());
            let tm = |t: u8| u8::try_from(hdr.players.iter().filter(|p| p.team == t).count()).ok();
            r.sha256 = Some(hdr.replay_sha256.clone());
            r.rows = u32::try_from(batch.num_rows()).ok();
            r.duration_seconds = times.first().zip(times.last()).map(|(a, b)| b - a);
            r.map = hdr.diagnostics["decode"]["map_name"]
                .as_str()
                .map(str::to_owned);
            r.players = u8::try_from(hdr.players.len()).ok();
            (r.blue_players, r.orange_players) = (tm(0), tm(1));
            [r.blue_score, r.orange_score] = hdr.final_scores;
            r.segments = u32::try_from(hdr.segments.len()).ok();
        }
        Err(e) => r.error = Some(format!("reading the written file: {e}")),
    }
    r
}

/// Converts `jobs`, `threads` at a time, calling `progress` and `checkpoint`; rows in job order.
pub fn convert_jobs(
    meshes: &Meshes,
    config: &Config,
    jobs: &[Job],
    options: &WriteOptions,
    threads: usize,
    skip_existing: bool,
    report: &Report,
) -> Vec<IndexRow> {
    let Report {
        progress,
        checkpoint,
    } = report;
    let (next, done, cp) = (AtomicUsize::new(0), AtomicUsize::new(0), Mutex::new(()));
    let rows = Mutex::new(vec![IndexRow::default(); jobs.len()]);
    std::thread::scope(|s| {
        for _ in 0..threads.max(1) {
            s.spawn(|| {
                let conv = Converter::new(meshes, config.clone())
                    .with_rows(options.rows)
                    .serial();
                while let Some(i) =
                    Some(next.fetch_add(1, Ordering::Relaxed)).filter(|&i| i < jobs.len())
                {
                    let job = &jobs[i];
                    let row = if skip_existing && job.output.exists() {
                        row_of_file(job)
                    } else {
                        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            convert_file(&conv, &job.input, &job.output, options)
                        }))
                        .unwrap_or_else(|p| {
                            let msg = p
                                .downcast_ref::<&str>()
                                .map(|s| (*s).to_owned())
                                .or_else(|| p.downcast_ref::<String>().cloned())
                                .unwrap_or_else(|| "unknown".to_owned());
                            Err(Error::Io(format!("the conversion panicked: {msg}")))
                        });
                        match res {
                            Ok(_) => row_of_file(job),
                            Err(e) => IndexRow {
                                replay: job.replay.clone(),
                                sha256: std::fs::read(&job.input)
                                    .ok()
                                    .map(|b| format!("{:x}", Sha256::digest(b))),
                                error: Some(e.to_string()),
                                ..IndexRow::default()
                            },
                        }
                    };
                    let fin = done.fetch_add(1, Ordering::Relaxed) + 1;
                    progress(fin, jobs.len(), &row);
                    if let Ok(mut guard) = rows.lock() {
                        guard[i] = row;
                    }
                    if fin.is_multiple_of(CHECKPOINT_EVERY)
                        && fin < jobs.len()
                        && cp.try_lock().is_ok()
                    {
                        let snap: Vec<IndexRow> = rows
                            .lock()
                            .map(|r| r.iter().filter(|x| !x.replay.is_empty()).cloned().collect())
                            .unwrap_or_default();
                        checkpoint(&snap);
                    }
                }
            });
        }
    });
    rows.into_inner().unwrap_or_default()
}

/// Writes `index.parquet`: its rows and metadata.
pub fn write_index(path: &Path, rows: &[IndexRow], options: &WriteOptions) -> Result<(), Error> {
    const G: &str = "index";
    let mut cols = Columns::default();
    macro_rules! c {
        (s $n:literal => $e:expr) => {
            cols.strings($n, G, rows.iter().map($e).collect::<Vec<_>>());
        };
        (u $m:ident $n:literal, $u:expr => $e:expr) => {
            cols.$m($n, G, $u, rows.iter().map($e));
        };
        (r $m:ident $n:literal => $e:expr) => {
            cols.$m($n, G, rows.iter().map($e));
        };
    }
    c!(s "replay" => |r| Some(r.replay.clone()));
    c!(s "file" => |r| (!r.file.is_empty()).then(|| r.file.clone()));
    c!(s "sha256" => |r| r.sha256.clone());
    c!(s "error" => |r| r.error.clone());
    c!(u u32 "rows", None => |r| r.rows);
    c!(u f32 "duration_seconds", Some("s") => |r| r.duration_seconds);
    c!(s "map" => |r| r.map.clone());
    c!(u u8 "players", None => |r| r.players);
    c!(u u8 "blue_players", None => |r| r.blue_players);
    c!(u u8 "orange_players", None => |r| r.orange_players);
    c!(r i32 "blue_score" => |r| r.blue_score);
    c!(r i32 "orange_score" => |r| r.orange_score);
    c!(u u32 "segments", None => |r| r.segments);
    let batch = cols
        .finish()
        .map_err(|e| Error::Write(replicar_format::WriteError::Arrow(e)))?;
    let groups: Vec<&str> = options.groups.iter().map(|g| g.name()).collect();
    let (rk, ts) = match options.rows {
        replicar_format::RowRate::Ticks(s) => ("ticks", s),
        replicar_format::RowRate::Frames => ("frames", 1),
    };
    let meta = serde_json::json!({
        "groups": groups, "precision": options.precision.name(),
        "all_frames": options.all_frames, "rows": rk, "tick_step": ts
    })
    .to_string();
    replicar_format::write_table(path, &batch, &[("replicar_index", meta)])?;
    Ok(())
}
