# replicar

*Convert Rocket League replays into 120 Hz [RocketSim](https://github.com/ZealanL/RocketSim) states.*

`replicar` reads a `.replay` file and writes one Parquet file per match. Each row holds one 120 Hz simulation tick in play: ball and car physics, applied controls and their sources, boost and pad states, scoreboard data, match events, ball contacts, and metadata showing how each value was obtained.

This repository is a fork of [Rolv-Arild/replicar](https://github.com/Rolv-Arild/replicar) (branched from `ba868c0`, v2.3.0). It keeps the Parquet schema, CLI, Python reader, and native module compatible with upstream. The goal of this fork is to keep cars and the ball accurate when you roll a converted replay forward in RocketSim using only the recorded controls, while converting full 120 Hz replays faster.

## Quick start

You need two things before building:

- Rust 1.97 or newer on Linux, Windows, or macOS (Linux and Windows are tested).
- RocketSim soccar collision meshes (`collision_meshes/soccar/*.cmf`, extracted from the game). Pass the folder with `--meshes DIR`, set `REPLICAR_MESHES`, or run inside a directory that contains `collision_meshes/`.

Build the CLI and convert a replay or folder:

```sh
cargo build --release -p replicar-cli

./target/release/replicar convert my_match.replay -o my_match.parquet
./target/release/replicar convert replays/ -o out/ --jobs 16
./target/release/replicar inspect my_match.parquet
```

When you convert a folder, `replicar` writes one Parquet file per replay plus `out/index.parquet`. Pass `--players` to `inspect` to print player metadata and statistics as CSV.

Common CLI flags:

| Flag | What it does |
| --- | --- |
| `--rows frames` | Write one row per replay frame (about 30 per second) instead of 120 Hz ticks. |
| `--tick-step N` | Keep every N-th tick (`sim_tick` a multiple of N). Use `8` for 15 rows per second. |
| `--precision quantized` | Store bodies as integers (0.01 UU, 0.01 UU/s, 1e-4 rad/s) to cut file size by about 25%. |
| `--with resimulation,network,diagnostics` | Include optional column groups in the output file. |
| `--groups game,updates,future,resimulation` | Omit state rows. Rebuild them later with `replicar resimulate`. |
| `--all-frames` | Include frames outside active play (countdowns, goal pauses, and goal replays). |

Typical output size per replay is about 8 MB at 120 Hz, 3 MB with `--rows frames`, and 1.7 MB with `--tick-step 8`.

## Reading output files

Any Parquet reader can open the output (pyarrow, polars, DuckDB).

### Python

Install the pure-Python reader (`pyarrow` and `numpy` only):

```sh
pip install ./python/v2
```

Load arrays, headers, and tables:

```python
import replicar

f = replicar.read("my_match.parquet")
f.header["players"]              # index, name, team, hitbox, final statistics
a = f.arrays()
a["car_position"]                # (rows, players, 3) float32, NaN when unknown
a["car_controls_throttle"]       # (rows, players) control applied at each tick
a["clock_phase"], a["future_segment_end"]
f.records("stat_events")         # one row per save, shot, goal, or clear
f.players_table(), f.long("car") # long tables for pandas and SQL
```

To call `replicar.convert`, `replicar.convert_many`, or `replicar.resimulate` from Python, build the native extra in `crates/replicar-python` with `maturin`. Use `replicar.rocketsim` to load a row into mtheall's RocketSim bindings, or `replicar.rlgym` to build an RLGym `GameState`.

### Rust

```rust
let meshes = replicar::Meshes::load("collision_meshes")?;
let converter = replicar::Converter::new(&meshes, replicar::Config::default());
let conversion = converter.convert(&std::fs::read("my_match.replay")?)?;
conversion.write("my_match.parquet".as_ref(), &replicar_format::WriteOptions::default())?;
```

Use `Converter::with_rows` to lower memory use for frame or tick-step files, `Converter::convert_network_with` to stream each `ArenaState` to a callback, `replicar::restore::arena_states` to rebuild RocketSim states from Parquet, and `Converter::resimulate` to reproduce states from a replay and its `resimulation` group.

### Parquet column groups

Per-player columns include the player index (for example `car_0_position_x`). The JSON header in Parquet metadata stores players, final stats, pad layout, play segments, score, row count, platform, and conversion settings.

| Group | Default | Contents |
| --- | --- | --- |
| *(always)* | yes | `frame`, `frame_row`, `segment`, `replay_time`, `replay_tick`, `sim_tick`. |
| `state` | yes | Ball and car physics, controls and their sources, boost, car internals, pads, and status. |
| `game` | yes | Period, clock phase, fractional clock, scores, goals, stat events, ball contacts, and boost pickups. |
| `updates` | yes | Updated body flags, update ticks, ticks and seconds since last update, and ping. |
| `future` | yes | Segment end reason and time remaining (future-derived, never feed to a causal model). |
| `resimulation` | no | Inference choices needed to rebuild `state` bit-identically from the replay. |
| `network` | no | Decoded replay values and the frame where each last changed. |
| `diagnostics` | no | Prediction errors before each correction, RocketSim events, and simulated touches. |

For full documentation of the schema and workflow, read the [file format reference](docs/v2-file-format.md), the [glossary](docs/glossary.md), and the [v2 user guide](docs/v2-guide.md).

## Benchmarks

Open-loop rollout tests start RocketSim from converted 120 Hz rows every 40 ticks and step forward for 120 ticks using only the recorded controls, with no state resets. Each predicted state is then compared against real server packets from the replay.

Terms used in the tables below:

- **UU**: Unreal Units (a car is roughly 118 UU long, the ball radius is 93 UU).
- **p50 / p90**: Median and 90th-percentile error (lower is better).
- **`H_pos`**: Geometric mean of car position `p50` and `p90` across the 16-30, 31-60, and 61-120 tick horizons (lower is better).
- **`H_all`**: Same geometric mean combining car position, velocity, rotation, and ball position (lower is better).

### 120 Hz trajectory fitting

On 24 validation replays (14 duels and 10 doubles matches), the new fit reduced combined error by **22.4%** compared with `e2df3cf`. Both builds used RocketSim 0.4.0 on Linux and scored 20,154 one-second rollouts.

| Error | `e2df3cf` | Six-update fit | Reduction |
| --- | ---: | ---: | ---: |
| Combined (`H_all`) | 0.8570 | 0.6653 | 22.4% |
| Car position (`H_pos`, UU) | 0.9887 | 0.7532 | 23.8% |
| Car velocity (UU/s) | 5.0546 | 3.8820 | 23.2% |
| Car rotation (degrees) | 0.3898 | 0.2630 | 32.5% |
| Ball position (UU) | 0.2769 | 0.2549 | 7.9% |

Each row combines the median and 90th percentile across the three horizons above. At ticks 61–120, median car position error fell from 1.032 to 0.613 UU and the 90th percentile fell from 17.85 to 15.66 UU. The solver allows a small increase in error at the next packet when that improves the longer trajectory. The table excludes ticks 1–15.

### Run a local comparison

With the Soccar meshes in `collision_meshes/`, run the example from the repository root using the same replay paths and order on both builds.

```sh
cargo +stable run --locked --release -p replicar --example rollout -- replays/train/2v2/*.replay
```

The example prints the state SHA-256 and conversion time per replay, then pools the errors across replays. It times `Converter::convert` separately from file I/O and scoring. Starts require a complete roster and 120 consecutive simulation ticks in one play segment. Each control row drives the next step. Only fresh packet values are scored at their reconstructed update ticks. Percentiles are taken directly from the sorted samples, so they can differ slightly from historical histogram estimates. Repeat each run to check determinism within a build. For folder throughput, time `replicar convert` with the same `--jobs` setting and fresh output directories.

### RocketSim 0.4.0 holdout results (`debc705` vs `cf964bc`)

These numbers compare `debc705` against this fork's initial RocketSim 0.4.0 commit (`cf964bc`) on two unseen holdout sets evaluated once on Windows (`--jobs 8` pinned to 8 physical P-cores, 0 failed replays).

| Holdout set | Replays (starts) | `H_pos` delta | `H_all` delta | CPU time sum (`--jobs 8`) | Paired speedup |
| --- | --- | --- | --- | --- | --- |
| SSL (`ssl_hard_held`) | 60: 30 1v1, 30 2v2 (55,627) | `0.9999` to `0.9578` (**-4.2%**) | `1.6405` to `1.5246` (**-7.1%**) | `1,262.3 s` to `835.2 s` (**1.51x**) | Not run on 60-set |
| Mixed (`localheld`) | 26: 9 1v1, 15 2v2, 1 5p, 1 3v3 (15,281) | `0.5786` to `0.5466` (**-5.5%**) | `1.0159` to `0.9482` (**-6.7%**) | `255.2 s` to `156.2 s` (**1.63x**) | **1.57x** (`B/A = 0.638`) |

The paired speedup test runs both builds at the same time on swapped 3-core physical P-core sets across 2 rounds (`167.2 s` vs `267.9 s` in round 1, `166.0 s` vs `254.5 s` in round 2). Every replay (`26/26`) matched bit-for-bit across rounds.

Per-horizon error breakdown on the two unseen holdout sets:

| Metric | Horizon (ticks) | 60 SSL `cf964bc` | 60 SSL `debc705` | 26 mixed `cf964bc` | 26 mixed `debc705` |
| --- | --- | --- | --- | --- | --- |
| Car position p50 / p90 (UU) | 16-30 | 0.044 / 1.28 | 0.0404 / 1.28 | 0.0202 / 0.698 | 0.0186 / 0.698 |
| Car position p50 / p90 (UU) | 31-60 | 0.191 / 5.08 | 0.175 / 5.08 | 0.104 / 3.30 | 0.0958 / 3.03 |
| Car position p50 / p90 (UU) | 61-120 | 1.07 / 17.0 | 0.986 / 17.0 | 0.587 / 13.1 | 0.539 / 13.1 |
| Car velocity p50 / p90 (UU/s) | 16-30 | 0.416 / 9.31 | 0.350 / 8.54 | 0.161 / 6.04 | 0.147 / 6.04 |
| Car velocity p50 / p90 (UU/s) | 31-60 | 1.07 / 20.2 | 0.986 / 18.6 | 0.640 / 13.1 | 0.539 / 13.1 |
| Car velocity p50 / p90 (UU/s) | 61-120 | 3.60 / 44.0 | 3.30 / 44.0 | 1.80 / 31.2 | 1.65 / 31.2 |
| Car rotation p50 / p90 (deg) | 31-60 | 0.114 / 1.39 | 0.0958 / 1.39 | 0.0678 / 1.17 | 0.0570 / 1.07 |
| Car rotation p50 / p90 (deg) | 61-120 | 0.294 / 3.60 | 0.248 / 3.60 | 0.191 / 2.78 | 0.161 / 2.78 |
| Car angular velocity p50 / p90 (rad/s) | 16-30 | 0.0043 / 0.0739 | 0.0030 / 0.0622 | 0.0020 / 0.0523 | 0.0017 / 0.0440 |
| Flat-ground car pos p50 / p90 (UU) | 31-60 | 0.161 / 2.14 | 0.135 / 1.97 | 0.0678 / 1.39 | 0.0570 / 1.17 |
| Wall car pos p50 / p90 (UU) | 31-60 | 0.416 / 7.83 | 0.416 / 7.18 | 0.248 / 6.59 | 0.208 / 6.59 |
| Ball position, all p90 (UU) | 16-30 / 31-60 / 61-120 | 0.248 / 8.54 / 34.0 | 0.208 / 7.83 / 34.0 | 0.147 / 6.04 / 24.1 | 0.124 / 4.66 / 24.1 |
| Ball position, free flight p90 (UU) | 31-60 / 61-120 | 0.034 / 0.0622 | 0.034 / 0.0622 | 0.0312 / 0.0678 | 0.0312 / 0.0570 |
| Ball position, touch p90 (UU) | 16-30 / 31-60 / 61-120 | 28.6 / 52.3 / 124 | 31.2 / 57.0 / 124 | 22.1 / 40.4 / 95.8 | 24.1 / 44.0 / 104 |

Discrete event reproduction is flat across both sets (`jump` 99.9%, `double_jump` 99.2%, `flip` 99.9%, `takeoff` 99.8-99.9%, `landing` 99.7-99.8%, `flip_end` 99.9%). The only drop is `flip_reset`: `97.3%` to `97.1%` on 60 SSL replays (`n = 1,058`) and `97.7%` to `97.1%` on 26 mixed replays (`n = 173`). Ball-touch `p90` increased by one histogram bin (+9.0%) while overall ball `p90` improved at 16-30 and 31-60 ticks.

On the two development splits used during tuning (same `cf964bc` baseline, 0 failed replays):

- **`localdev` (27 mixed replays, 26,526 starts)**: `H_pos` dropped 16.0% (`0.5236` to `0.4399`) and `H_all` dropped 15.5% (`0.5367` to `0.4534`). On host-saved 30 FPS replays, the clock consensus solver reduced free-flight ball `p90` at 31-60 ticks by 99.1% (to `0.034` UU). Paired 2-round speedup was `1.52x` (`B/A = 0.656`, `27/27` bit-identical).
- **`ssl_hard_dev` (40 SSL replays, 36,050 starts)**: `H_pos` dropped 6.9% (`1.0592` to `0.9856`) and `H_all` dropped 7.5% (`1.6982` to `1.5713`). On the 10-replay `ssl_hard_smoke` subset, paired 2-round speedup was `1.57x` (`B/A = 0.635`, `10/10` bit-identical).

### Comparison with upstream `replicar` (`ba868c0`)

Measured when this fork launched on 40 unseen mixed replays (20 1v1, 10 2v2, 10 SSL) using RocketSim 0.3.7 (`upstream` = `Rolv-Arild/replicar@ba868c0`, `fork` = `49fc3e0`):

| Metric | Horizon (ticks) | Upstream p50 / p90 | Fork `49fc3e0` p50 / p90 |
| --- | --- | --- | --- |
| Car position (UU) | 16-30 | 1.07 / 15.6 | 0.07 / 1.52 |
| Car position (UU) | 31-60 | 5.08 / 34.0 | 0.25 / 5.54 |
| Car position (UU) | 61-120 | 18.6 / 104.4 | 1.28 / 18.6 |
| Car velocity (UU/s) | 16-30 | 9.31 / 80.6 | 0.83 / 10.1 |
| Car velocity (UU/s) | 31-60 | 22.1 / 147.5 | 1.52 / 22.1 |
| Car velocity (UU/s) | 61-120 | 52.3 / 294.3 | 4.28 / 52.3 |
| Car rotation (deg) | 16-30 | 0.59 / 6.04 | 0.05 / 0.70 |
| Car rotation (deg) | 31-60 | 1.65 / 11.1 | 0.12 / 1.80 |
| Car rotation (deg) | 61-120 | 3.60 / 22.1 | 0.32 / 4.66 |
| Car boost (0-100) | 16-30 / 31-60 / 61-120 p90 | 0.42 / 1.07 / 2.14 | 0.23 / 0.49 / 0.83 |
| Ball position, all (UU) | 16-30 / 31-60 / 61-120 p90 | 7.18 / 20.2 / 113.8 | 0.54 / 11.1 / 34.0 |
| Ball position, free flight (UU) | 16-30 / 31-60 / 61-120 p90 | 0.03 / 1.17 / 9.31 | 0.02 / 0.04 / 0.90 |

Discrete events reproduced using only recorded controls on those 40 replays:

| Event | Upstream | Fork `49fc3e0` |
| --- | --- | --- |
| `jump` | 97.8% | 99.95% |
| `double_jump` | 85.4% | 99.0% |
| `flip` | 98.6% | 99.9% |
| `flip_reset` | 89.2% | 97.8% |
| `takeoff` | 98.8% | 99.6% |
| `landing` | 98.8% | 99.8% |
| `flip_end` | 99.6% | 99.9% |

On a separate 40-replay 1v1 set, `49fc3e0` had car position errors of `0.07 / 1.52` UU (16-30), `0.25 / 5.54` UU (31-60), and `1.39 / 17.0` UU (61-120), compared to `1.07 / 14.3`, `4.66 / 31.2`, and `18.6 / 95.8` UU upstream.

<details>
<summary>Earlier RocketSim 0.3.7 milestone (<code>717c587</code> vs initial fork <code>6eaf94d</code>)</summary>

Measured on Windows at `--jobs 8` with RocketSim 0.3.7 before upgrading to RocketSim 0.4.0 (`6eaf94d` produces bit-identical output to `49fc3e0`):

- **70 unseen SSL replays** (35 1v1, 35 2v2, 58,469 starts): wall time dropped from `391.09 s` to `297.99 s` (`1.31x` faster, `-23.8%`), CPU sum dropped from `2,899.14 s` to `2,185.18 s`, `H_pos` dropped 1.4% (`0.9857` to `0.9715`), and `H_all` dropped 2.6% (`1.6195` to `1.5780`).
- **20 unseen non-SSL replays** (14,090 starts): wall time dropped from `91.98 s` to `68.75 s` (`1.34x` faster, `-25.3%`), CPU sum dropped from `483.72 s` to `347.42 s`, `H_pos` dropped 5.6% (`0.5383` to `0.5081`), and `H_all` dropped 3.8% (`0.5675` to `0.5459`).

| Metric | Horizon (ticks) | 70 SSL `6eaf94d` | 70 SSL `717c587` | 20 non-SSL `6eaf94d` | 20 non-SSL `717c587` |
| --- | --- | --- | --- | --- | --- |
| Car position p50 / p90 (UU) | 16-30 | 0.048 / 1.28 | 0.044 / 1.28 | 0.013 / 0.70 | 0.013 / 0.70 |
| Car position p50 / p90 (UU) | 31-60 | 0.191 / 4.66 | 0.191 / 4.66 | 0.081 / 3.92 | 0.074 / 3.60 |
| Car position p50 / p90 (UU) | 61-120 | 1.07 / 15.6 | 1.07 / 15.6 | 0.587 / 14.3 | 0.539 / 13.1 |
| Car rotation p90 (deg) | 31-60 / 61-120 | 1.52 / 3.92 | 1.39 / 3.60 | 1.07 / 2.78 | 1.07 / 2.55 |
| Wall car pos p50 / p90 (UU) | 31-60 | 0.494 / 7.83 | 0.416 / 7.18 | 0.175 / 6.59 | 0.147 / 6.59 |
| Ball position, all p90 (UU) | 16-30 / 31-60 / 61-120 | 0.35 / 11.1 / 34.0 | 0.27 / 8.54 / 34.0 | 0.59 / 12.1 / 24.1 | 0.35 / 10.1 / 22.1 |
| Ball position, free flight p90 (UU) | 31-60 / 61-120 | 0.040 / 2.55 | 0.034 / 0.068 | 1.28 / 10.1 | 0.044 / 8.54 |
| Ball position, touch p90 (UU) | 16-30 / 31-60 / 61-120 | 37.1 / 62.2 / 135.3 | 31.2 / 57.1 / 135.3 | 24.1 / 40.4 / 95.8 | 20.2 / 34.0 / 80.6 |

On the 70 SSL replays, discrete event reproduction stayed between 99.5% and 99.9%, with `flip_reset` at 97.4% (vs 98.0%). On the 20 non-SSL replays, `flip_reset` rose from 95.7% to 97.9%, while other events stayed between 98.3% and 100.0%.

</details>

## What this fork changes

Upstream `replicar` fits controls mainly across single packet gaps. Small errors in velocity, heading, boost, handbrake, or contact timing add up quickly after about 16 ticks of open-loop rollout. This fork addresses that across five stages:

1. **Cleaner packet decoding and clock alignment.** It drops duplicate state packets emitted on Unreal keyframes and infers missing or mismatched car hitboxes from flat-floor suspension height. It also aligns car and ball update timestamps across network jitter, contact events, low-speed vertical reversals, and half-tick rounding slips in host-saved replays.
2. **Faster single-car physics steppers and control fits.** Instead of calling Bullet for every candidate rollout, single-car searches use bit-exact pure-Rust steppers for free air, flat surfaces, and full soccar triangle meshes, plus a compact boost-pad tracker. Candidate screening and gradient probes use an unquantized fast stepper, and every accepted control change is verified with exact RocketSim ticks.
3. **Interval and contact refinement.** After simulation, up to three refinement rounds adjust car update ticks within legal network-frame windows, slide button press and release edges, and tune ground and air controls. Multi-car and ball contacts are refined inside reduced active-car arenas.
4. **Multi-interval trajectory refinement.** For isolated cars, the solver works backward through each play. It adjusts only the controls before the next update and checks the result against up to six packets. Within that interval, it carries forward rounding errors so that small changes survive RocketSim’s 8-bit control quantization. The contact solver also checks nearby cars and the ball. The original packet values remain available in the `network` group.
5. **Vendored RocketSim 0.4.0 (`crates/rocketsim`).** The fork includes a local path copy of `rocketsim 0.4.0` that keeps `Arena::step_tick()` bit-identical to upstream and writes `"0.4.0"` to Parquet headers. It adds snapshot save and restore for prefix caching, hardware FMA tick runners, broadphase fast skips, and an unquantized probe stepper for gradient search.

<details>
<summary>Module-level implementation details</summary>

- `decode`, `hitbox`, `update_ticks`, `bridge`, `align`: duplicate keyframe filtering, equilibrium hitbox inference, half-tick early-arrival jitter, ballistic apex chaining, guarded 1D Viterbi DP for `lag_free` host replays (prevents lag dumps on confirmed modal frames), ball-only bridging across bounces, cached align arenas with exact unshifted early exits, observed ball spin residuals, and two-sided secondary car shift voting.
- `air`, `fast_air`, `fast_plane`, `fast_mesh`, `fast_pads`, `infer`, `simulate`, `resets`: RocketSim 0.4.0 angular-velocity clamp and flip-torque parity with an `f64` 6x6 Woodbury solve; `FreeAirCar`, `FastPlaneCar`, `FastMeshCar` (uniform grid, 13-axis SAT clearance, quad wheel raycasts), `FastBoostPads` (34 pads on the stack), Z-layered 12-gon interior prisms, lazy non-ball-only exact ball cache (`R = 200 UU`), masked Broyden-LM, fast-stepper sub-threshold polish, persistent per-player control shifts, lookahead ground jump planning, kickoff release alignment, and flip-reset backdating.
- `restore`, `refine`, `contact_refine`: `REFINE_ROUNDS = 3`, zero-rollout `dx == dy` rigid super-edges in `place_updates`, `ProbeBackend`-isolated finite-difference probing, `ArenaSnapshot` prefix caches, `set_arena_state` sticky-wheel gate refresh, `last_extra_hit_tick` rebasing to `sim_tick`, and `Balanced` broadphase active-car arenas.
- `traj_refine`, `scene_traj`: `ArenaSnapshot` window caching, `HbPulseSignals` handbrake-pulse gating, Stage 1 probe screening, shared masked Broyden rank-1 updates, dead-channel skipping, fast-stepper median polish tier, early interval-0 abort, relaxed ball spin vetoes on high-error touches, and single-interval Pareto guards.
- `crates/rocketsim`: excluded from the root Cargo workspace (`version = "0.4.0"` pinned via path). Adds `ArenaSnapshot`, runtime-dispatched `#[target_feature(enable = "fma")]` exact tick runners, branchless SSE2 floor quantization, sleeping-ball fixed-point skip, `AxisSweep3` and `GridBroadphase` fast skips, bit-exact zero-steer fast path, `Arena::step_tick_probe()`, and `Arena::step_ball_only_fast()`.

</details>

## Speed and refinement toggles

Refinement runs only for full 120 Hz output (`RowRate::Ticks(1)`). For one replay the converter can refine completed plays while simulation continues, using up to six threads in total. Work is divided only during long stoppages. The speedup depends on how many plays the match contains and how long they last. Folder conversions use `--jobs` to parallelize across files and keep each file on one worker. Both paths use the same play boundaries and restore rows in replay order.

On Windows at `--jobs 8` pinned to 8 physical P-cores, mean per-replay CPU time on `debc705` is `13.9 s` on the 60-replay SSL holdout set (down from `21.0 s` on `cf964bc`, `1.51x` faster) and `6.0 s` on the 26-replay mixed holdout set (down from `9.8 s`, `1.63x` faster). On `localheld` in paired simultaneous 3-vs-3 P-core runs, conversion is `1.57x` faster (`B/A = 0.638`).

To trade accuracy for faster conversion without rebuilding, set any of these environment variables:

| Variable | Effect |
| --- | --- |
| `REPLICAR_NO_TRAJ_REFINE=1` | Skip multi-interval trajectory refinement (`traj_refine` and `scene_traj`). |
| `REPLICAR_NO_SCENE_TRAJ=1` | Keep single-car trajectory refinement, skip multi-car scene trajectory refinement. |
| `REPLICAR_NO_CONTACT_REFINE=1` | Skip single-interval multi-car contact refinement (`contact_refine`). |
| `REPLICAR_NO_REFINE=1` | Disable all post-conversion refinement passes. |
| `REPLICAR_REFINE_LOG=1` | Print per-replay refinement summary counters to stderr. |

## Limitations

- **Air controls are fitted, not recorded.** Replays do not store air pitch, yaw, or roll inputs. `replicar` fits inputs that match car motion between packets, not the player's actual stick position. Check `car_<i>_air_controls_source` to see which solver produced a tick.
- **Offline reconstruction.** Fits and refinement passes read future packets within legal network-frame windows. Do not treat inferred controls as a causal online predictor.
- **Soccar only.** Only standard soccar arenas are supported.
- **Indirect online latency validation.** Exact timing ground truth comes from two LAN games recorded with RLBot. Online replays with network latency are checked through open-loop rollouts against server packets.
- **Some states are inferred.** Demolished cars held out of play and spawn poses before a car's first packet are marked with `car_status_inferred`.
- **Platform-specific rounding.** RocketSim uses the host platform's math library, so the last float bit can differ across OS or architecture. Resimulate files on the same platform that converted them.

## Repository layout and development

| Path | Role |
| --- | --- |
| `crates/replicar` | Core library: decoding, update-tick alignment, simulation, inference, refinement, Parquet rows. |
| `crates/rocketsim` | Vendored RocketSim 0.4.0 (excluded from the root workspace). |
| `crates/replicar-format` | Parquet row types, header metadata, reader, and writer (no parser or simulator). |
| `crates/replicar-cli` | The `replicar` command. |
| `crates/replicar-python`, `python/v2` | Python reader package, native extension, and RocketSim / RLGym bridges. |
| `data/` | Car-body to hitbox catalog (`scripts/build_body_hitboxes.py`). |

Run the test suites:

```sh
cargo test --workspace --all-targets
cargo test --manifest-path crates/rocketsim/Cargo.toml --lib --features serde
cd python/v2 && PYTHONPATH=src python -m pytest tests
```

Building `crates/replicar-python` needs Python 3.12 or newer (`PYO3_PYTHON`). CI (`.github/workflows/ci.yml`) checks formatting, clippy, and v2 tests on Linux and Windows. Tests that require collision meshes or replay files skip when those folders are absent. The local folders `replays/`, `collision_meshes/`, `external/`, and `target/` are ignored by Git.

Evaluation tools refuse paths containing a `test` component unless you pass `--final-assessment`.

### Additional docs

- [docs/v2-file-format.md](docs/v2-file-format.md): Parquet schema and column groups.
- [docs/v2-guide.md](docs/v2-guide.md): CLI, Python, and Rust usage guide.
- [docs/glossary.md](docs/glossary.md): Terms and column semantics.
- [AGENTS.md](AGENTS.md): Notes for contributors and coding agents.
- [data/README.md](data/README.md): Car-body to hitbox mapping.

## License

MIT. See [LICENSE](LICENSE). Originally created by [Rolv-Arild/replicar](https://github.com/Rolv-Arild/replicar). RocketSim and boxcars are MIT-licensed.
