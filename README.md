# What Does a Shorter GUI Trajectory Save?

This repository accompanies the paper *Measuring Actions, Cache Reads, and Screen Traffic in Visual Agents*. It contains measurement code, lossless screen codecs, tests and de-identified records from 120 browser runs, 720 primary desktop attempts, 360 additional desktop attempts and 44 selected retests. A separate live experiment covers 32 browser selection trials. Statistical replication runs offline. It requires no model endpoint, credentials, benchmark server or GPU.

## Reproduce the paper

Run these commands in this directory with Python 3.10 or newer.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -v
python reproduce.py
```

The script writes tables, CSV reports and seven PDF figures into `results/`. It performs 10,000 stratified paired bootstrap draws with NumPy seed 20261215. Resampling never separates systems from the same task or individual frames from their episode. The analysis was run with Python 3.10, NumPy 1.23.5, pandas 1.5.3, SciPy 1.10.0, Matplotlib 3.7, Pillow 9.4 and zlib 1.2.13. Check `environment.txt` for exact versions. Compression libraries and rendering software may vary across installations.

## Where to find each result

| Paper result | Files under results |
|---|---|
| Paired workload, exact tests and resources per success | outcomes.csv, efficiency.csv, subsets.tex |
| Client conventions and sensitivity | usage.csv, discordance.csv, breakpoints.csv, meter_grid.csv |
| Completed runs within budget | budgets.csv, action_grid.tex, token_grid.tex |
| Desktop domain mix | desktop_domains.csv, desktop_matched.csv, domains.tex |
| Lossless replay and control conditions | codec.csv, controls.csv, sizes.csv, systems.tex, size_grid.tex |
| Task-level ranking changes | inversions.csv, contrasts.csv |
| Progress under spatial thresholds | spatial.csv, screen_thresholds.csv, screen_intervals.csv, screen_strata.csv, rubrics.csv, areas.tex |
| Generation counter checks and component weights | counter_audit.csv, components.csv, component_pairs.csv |
| Paired disagreement and changes under coding | rank_audit.csv, transition.csv, ranks.tex, flow.tex |
| Application and version sensitivity, third system and reruns | strata.csv, strata.tex, replication.csv |
| Standard lossless AVC | x264_summary.csv, x264_rankings.csv, x264_timing.csv |
| Screen evidence and blinded prefixes | event_types.csv, support.csv, matched.csv, blind_counts.csv |
| Live selection | live_summary.csv, live_paired.csv, live.tex |
| Figures 1–7 | masks.pdf, meters.pdf, pixels.pdf, pairs.pdf, shifts.pdf, ratios.pdf, budgets.pdf |

Use `data/README.md` for field definitions. The paired comparisons use 56 native, reconciled web tasks and 235 completed desktop pairs. The image experiments include all 60 web pairs. Gaps in one measurement do not remove that run from other eligible analyses.

## Replaying local screenshots

Pass PNG paths in chronological order. Frames are converted to 8-bit RGB. The reference frame is reset for each sequence. The encoder verifies each decoded array. An independent first frame and a 13-byte header per record are included.

```sh
python codec.py first.png second.png third.png
```

Use `codec.summarize_episode(paths)` for independent rasters, adjacent repeats, bytewise XOR, changed tiles, shortest packets and refresh schedules. The following functions expose the controls. The task argument sets the permutation seed and is ignored by the layout and size functions.

- `order_control.summarize_permutation(task, paths)` preserves the initial image and permutes the tail.
- `layout_control.summarize_layout(task, paths)` serializes all tiles with every mask bit set.
- `size_control.summarize_sizes(task, paths)` verifies six fixed tile widths.
- `history_control.summarize_history(paths)` indexes all earlier exact RGB images.
- `vision.features(a, b)` computes changed area at native resolution.

Use trusted PNG inputs. These routines are research encoders for measuring bytes. They neither open a network connection nor measure transmission time.

## Data and scope

The released files allow replication from the observed resource counters, criterion states and replay measurements. Original screenshots, instructions, login state, conversations and private session records are omitted. Re-encoding the historical source images requires access to those originals. The tests include small synthetic images for independent verification of the packet formats. The original agent policies are not re-executed by the analysis.

The study builds on [VisualWebArena](https://github.com/web-arena-x/visualwebarena) and [OSWorld](https://github.com/xlang-ai/OSWorld). The research and review workflow used [ARIS](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep) at commit `676f77f0b4bb0d6e76a9188517f550d60fe4b1e6` with Codex. ARIS is unnecessary for statistical replication.

## Experiments and checks

The ARIS paper-improvement workflow used Codex for independent reviews, experimental execution and claim checks. See [the trial protocol](live/README.md) for the 32-job ARIS manifest, browser adapter, decision policy and verification. The paired desktop extension replays existing trajectories. It includes 333 completed C/D pairs and 43 comparable retest pairs. C trajectories are reused across comparisons. These results measure the archived systems in their original collection windows.

The spatial and temporal controls, AVC, blinded prefix judgments and live selections are different experiments. [X264.md](X264.md) describes the optional lossless video encoder. The archived streams yielded 6,855 verified frames for all primary encoders, including AVC. Additional desktop replay verified 6,759 further frames with the packet encoders. The 82 views from the selection trials are kept separate.

For paired disagreement, rows in `rank_audit.csv` omit ties on either resource. In `transition.csv` every row retains action-untied pairs. Columns DD through AA form a three by three matrix in row-major order. D means the shorter run costs more, A means it costs less, and T includes ties and values within the specified margin. The test at margin 0.1 requires the larger value to exceed 1.1 times the smaller. The net change is (created − resolved) divided by n. Repeated web reads at common weight one and temporal coding are evaluated on fixed pairs.

Results involving human-readable evidence can be reaggregated from the released judgments. The content used by the reviewers, original sessions and private benchmark screens are excluded. The code reconstructs the optimal control matching, verifies the labels against the archived checkpoint masks and recomputes the counts for each evidence condition.
