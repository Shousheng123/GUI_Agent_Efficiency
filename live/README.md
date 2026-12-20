# VisualWebArena listing selection

This optional live study isolates the choice of a listing after a prepared search. To reproduce the paper tables from the published trial records, run `python reproduce.py` in the parent directory. The instructions below start new interactive trials.

## Setup

Use a local VisualWebArena Classifieds replica and its generated test_classifieds.json configuration with loopback start URLs. The experiment used Playwright 1.55.0 with Chromium. The adapter restricts site requests to same-origin reads and keeps raw observations in a local directory. Install the packages from the parent requirements file for aggregation.

```sh
python -m pip install playwright==1.55.0
python -m playwright install chromium
export VWA_CONFIG=/path/to/test_classifieds.json
export VWA_EPISODES="$PWD/episodes"
```

The grid is fixed before evaluation. The eight task IDs are the first eligible Classifieds requests in ID order with no reference image and an exact item URL as their sole evaluation. The FACETS mapping in browser.py fixes keyword, category, price range and sort order. Pilot checks confirmed that all eight queries rendered a page of listings. The ARIS manifest can be regenerated using checkout 676f77f0b4bb0d6e76a9188517f550d60fe4b1e6 of [ARIS](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep).

```sh
python "$ARIS/tools/experiment_queue/build_manifest.py" --config grid.json --output manifest.json
```

## Execution

The manifest enumerates each initial call. Each job is interactive. Run it in a new Codex session, with at most three jobs in parallel. The experiment used the native Codex agent interface. The session interface does not pin an exact model build. Give the policy only the job ID and the instructions in POLICY.txt. Route its commands through an adapter that runs `python browser.py JOB DECISION`. Keep the evaluator, configuration, other trials, files and any result records outside its inputs. Give it access to the offered PNG when requested by the adapter. The two conditions have independent sessions and no feedback. Never run all start commands as unattended completion jobs.

The first decision is `start`. Other decisions are `next` when available or the global integer rank of a previously returned listing. All decisions use the same job ID and episode store. Each call opens a clean browser and follows the stored link. A completed episode has one terminal choice and no retry. The adapter prints no correctness signal. Use a fresh episode directory for a new campaign.

## Verification

After all 32 jobs finish, run `python aggregate.py` in this directory. It checks the decision sequence, source digests, paired result lists, decoded RGB equality, page sizes and first-screen consistency. It writes live.csv in this directory by default, preserving the archived data in the parent directory. Set VWA_EXPORT to choose another destination. The output contains only numeric measurements, task identifiers and arm labels. Never commit the episode directory, screenshots, raw site links or evaluator configuration.
