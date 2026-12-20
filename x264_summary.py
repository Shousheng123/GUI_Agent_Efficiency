"""Compare the released lossless AVC measurements with existing codec records."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def draw(strata):
    """Resample tasks within strata. Keep the two systems in each draw."""
    rng = np.random.default_rng(20261215)
    return np.concatenate([
        rng.choice(np.flatnonzero(strata == s), (10000, sum(strata == s)), replace=True)
        for s in sorted(set(strata))
    ], axis=1)


def load(data, episodes, corpus):
    keys = ["task", "system"]
    def index(rows):
        return rows.set_index(keys, verify_integrity=True).sort_index()
    codecs = index(pd.read_csv(data / (corpus + "_codec.csv")))
    avc = index(pd.read_csv(episodes / (corpus + "_x264.csv")))
    if not all(avc[k].equals(codecs[k]) for k in ["frames", "png_bytes", "verified_frames"]):
        raise ValueError("Inconsistent episode sets or counts")
    if not avc.frames.equals(avc.verified_frames) or not (avc.x264_bytes > 0).all():
        raise ValueError("Incomplete lossless verification")
    tasks = index(pd.read_csv(data / (corpus + ".csv"))).loc[codecs.index]
    if corpus == "desktop":
        tasks = tasks.rename(columns={"domain": "site", "actions": "act"})
        tasks["success"] = (tasks.score == 1).astype(int)
    df = tasks[["site", "act", "success"]].join(codecs)
    df = df.join(avc[["x264_bytes", "encode_s", "decode_s"]]).reset_index()
    if corpus == "web":
        eligible = (tasks.native == 1) & tasks.reported.notna()
        df["eligible"] = eligible.to_numpy()
    else:
        df["eligible"] = (tasks.completed == 1).to_numpy()
    if not ((df.groupby("task").size() == 2).all() and (df.groupby("task").site.nunique() == 1).all()):
        raise ValueError("Invalid task pairing")
    return df


def summary(corpus, df):
    for system, q in [("pooled", df), *list(df.groupby("system"))]:
        g = q.groupby("task")
        ix = draw(g.site.first().to_numpy())
        for target, denominator in [("x264", "full"), ("x264", "png"),
                                    ("adaptive", "x264"), ("tile", "x264")]:
            t, d = target + "_bytes", denominator + "_bytes"
            num, den = g[t].sum().to_numpy(), g[d].sum().to_numpy()
            lo, hi = np.percentile(1 - num[ix].sum(1) / den[ix].sum(1), [2.5, 97.5])
            yield dict(corpus=corpus, system=system, episodes=len(q), frames=q.frames.sum(),
                       target=target, denominator=denominator, target_bytes=num.sum(),
                       denominator_bytes=den.sum(), saving=1 - num.sum() / den.sum(),
                       lo=lo, hi=hi, smaller_episodes=sum(q[t] < q[d]),
                       tied_episodes=sum(q[t] == q[d]))


def ranking(corpus, df):
    # Match the action-ranking samples in the original analysis.
    eligible = df.loc[df.eligible.groupby(df.task).transform("all")]
    for sample, subset in [("all", eligible), ("success", eligible.loc[
            (eligible.success == 1).groupby(eligible.task).transform("all")])]:
        g = subset.groupby("task")
        ix = draw(g.site.first().to_numpy())
        def diff(k):
            return (g[k].first() - g[k].last()).to_numpy()
        y = diff("x264_bytes")
        for base in ("act", "frames", "full_bytes", "adaptive_bytes"):
            x = diff(base)
            valid = (x != 0) & (y != 0)
            opposite = np.sign(x) * np.sign(y) < 0
            den = valid[ix].sum(1)
            keep = den > 0
            lo, hi = np.percentile(opposite[ix].sum(1)[keep] / den[keep], [2.5, 97.5])
            yield dict(corpus=corpus, sample=sample, pairs=len(y), baseline=base,
                       valid=valid.sum(), inverted=opposite.sum(),
                       rate=opposite.sum() / valid.sum(), lo=lo, hi=hi)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--episodes", type=Path, help="Optional separate location of *_x264.csv")
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    tables = {"summary": [], "rankings": [], "timing": []}
    for name in ("web", "desktop"):
        df = load(args.data, args.episodes or args.data, name)
        tables["summary"].extend(summary(name, df))
        tables["rankings"].extend(ranking(name, df))
        for k in ("encode_s", "decode_s"):
            tables["timing"].append(dict(
                corpus=name, phase=k, episodes=len(df), frames=df.frames.sum(),
                sum_episode_seconds=df[k].sum(), ms_per_frame=1000 * df[k].sum()/df.frames.sum(),
                median_episode_ms_per_frame=1000 * (df[k]/df.frames).median(),
            ))
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(args.results / ("x264_" + name + ".csv"),
                                  index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
