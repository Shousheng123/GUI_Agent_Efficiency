"""Recompute the article from de-identified logs. Run with Python 3.10+."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
DATA = ROOT / "data"
OUT.mkdir(exist_ok=True)
SEED, B = 20261215, 10000


def read(name):
    return pd.read_csv(DATA / (name + ".csv"))


def save(name, rows):
    pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False, float_format="%.10g")


def pair(x, condition):
    return x.loc[condition.groupby(x.task).transform("all")].copy()


def draw(strata):
    # A row is one clustered draw of tasks, preserving both systems.
    rng = np.random.default_rng(SEED)
    return np.concatenate(
        [
            rng.choice(np.where(strata == s)[0], (B, sum(strata == s)), replace=True)
            for s in sorted(set(strata))
        ],
        axis=1,
    )


def ci(x):
    return np.nanpercentile(x, [2.5, 97.5])


def sides(x):
    a, b = (
        x[x.system == s].sort_values("task").reset_index(drop=True)
        for s in sorted(x.system.unique())
    )
    assert len(a) == a.task.nunique() and a.task.equals(b.task)
    return a, b


def resources(group, x, cols):
    a, b = sides(x)
    i = draw(a.site.to_numpy())
    ya, yb = a.success.to_numpy(), b.success.to_numpy()
    u, v = int(sum(ya > yb)), int(sum(yb > ya))
    paired = dict(
        sample=group,
        n=len(a),
        both=int(ya @ yb),
        only_C=u,
        only_G=v,
        neither=int((1 - ya) @ (1 - yb)),
        p=binomtest(u, u + v).pvalue if u + v else 1,
        delta=(ya - yb).mean(),
    )
    paired["lo"], paired["hi"] = ci((ya - yb)[i].mean(1))
    stats = []
    sy, sz = ya[i].sum(1), yb[i].sum(1)
    for k in cols:
        A, C = a[k].to_numpy(), b[k].to_numpy()
        assert np.isfinite(A).all() and np.isfinite(C).all()
        ca, cb = A.sum() / ya.sum(), C.sum() / yb.sum()
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (A[i].sum(1) / sy) / (C[i].sum(1) / sz)
        lo, hi = ci(np.where(np.isfinite(r), r, np.nan))
        stats.append(
            dict(
                sample=group,
                n=len(a),
                unit=k,
                C_sum=A.sum(),
                G_sum=C.sum(),
                C_success=ya.sum(),
                G_success=yb.sum(),
                C_unit=ca,
                G_unit=cb,
                ratio=ca / cb,
                lo=lo,
                hi=hi,
                C_less=sum(A < C),
                ties=sum(A == C),
                G_less=sum(A > C),
            )
        )
    return paired, stats


def thresholds(name, x, grids):
    rows = []
    for k, grid in grids.items():
        for cap in grid:
            a, b = sides(x)
            ca = (a[k] <= cap) & (a.success == 1)
            cb = (b[k] <= cap) & (b.success == 1)
            rows.append(
                dict(
                    group=name,
                    n=len(a),
                    metric=k,
                    cap=cap,
                    C=ca.sum(),
                    G=cb.sum(),
                    only_C=(ca & ~cb).sum(),
                    only_G=(cb & ~ca).sum(),
                )
            )
    return rows


def meter(w):
    a, g = sides(w)
    i = draw(a.site.to_numpy())

    def ratio(x, y):
        return x.sum() / y.sum(), x[i].sum(1) / y[i].sum(1)

    R, K = [], []
    for q in [a, g]:
        R.append(ratio(q.reported.to_numpy(), q.success.to_numpy()))
        K.append(ratio(q.cache.to_numpy(), q.success.to_numpy()))
    rows = []
    for t in range(2):
        diff = R[0][t] - R[1][t]
        cross = [diff / K[0][t], diff / K[1][t], (K[0][t] - diff) / (K[0][t] - K[1][t])]
        if t == 0:
            for key, val in zip(
                ["C_discount", "G_surcharge", "common_weight_root"], cross
            ):
                rows.append(dict(parameter=key, estimate=val))
        else:
            for row, val in zip(rows, cross):
                row["lo"], row["hi"] = ci(val)
    save("breakpoints", rows)
    grid = []
    for d in np.linspace(0, 1, 21):
        for e in np.linspace(0, 1, 21):
            vals = [R[0][j] - d * K[0][j] - R[1][j] - e * K[1][j] for j in (0, 1)]
            lo, hi = ci(vals[1])
            grid.append(dict(discount=d, addition=e, delta=vals[0], lo=lo, hi=hi))
    save("meter_grid", grid)
    counts = []
    for col in ["reported", "fresh", "inclusive"]:
        for costs in ["act", "calls"]:
            for x in (-1, 0, 1):
                for y in (-1, 0, 1):
                    counts.append(
                        dict(
                            baseline=costs,
                            token=col,
                            base_diff=x,
                            token_diff=y,
                            n=sum(
                                (np.sign(a[costs] - g[costs]) == x)
                                & (np.sign(a[col] - g[col]) == y)
                            ),
                        )
                    )
    save("discordance", counts)


def screens(s):
    clean = s[
        (s.method == "act")
        & (s.gap == 0)
        & (s.fail == 0)
        & (s.audit == 1)
        & (s.uniform == 0)
        & (s.groupby(["task", "system"]).uniform.shift() == 0)
    ].copy()
    assert len(clean) == 953
    groups = {"strict": clean, "all_pairs": s[(s.method == "act") & s.visible.notna()]}
    for key in ["system", "kind"]:
        groups.update({k: v for k, v in clean.groupby(key)})
    freq = []
    for name, q in groups.items():
        for cap in [0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 1]:
            y = q[q.visible <= cap]
            freq.append(
                dict(
                    group=name,
                    cap=cap,
                    n=len(y),
                    events=len(q),
                    tasks=y.task.nunique(),
                    positive_tasks=y[y["first"] == 1].task.nunique(),
                    **y[
                        ["first", "gain", "retained", "rise", "ax_change", "url_change"]
                    ]
                    .sum()
                    .to_dict(),
                    all_first=q["first"].sum(),
                    **y[["dirty16", "dirty32", "dirty64", "visible", "changed"]]
                    .mean()
                    .to_dict(),
                )
            )
    save("screen_thresholds", freq)
    # Event-weighted rate with stratified, paired-task bootstrap.
    counts = clean.assign(
        low=(clean.visible <= 0.01).astype(int),
        p=clean["first"] * (clean.visible <= 0.01),
        n=1,
    )
    x = counts.groupby("task")[["low", "p", "n", "first"]].sum()
    i = draw(counts.groupby("task").site.first().to_numpy())
    low, p, n, f = (x[k].to_numpy()[i].sum(1) for k in x)
    save(
        "screen_intervals",
        [
            dict(metric=k, lo=ci(z)[0], hi=ci(z)[1])
            for k, z in [
                ("rate_low", p / low),
                ("rate_high", (f - p) / (n - low)),
                ("share", p / f),
                ("difference", (f - p) / (n - low) - p / low),
            ]
        ],
    )
    # Raw-change and tile thresholds express different units.
    rows = []
    for k in ["changed", "visible", "dirty16", "dirty32", "dirty64"]:
        for cap in [0, 0.001, 0.01, 0.05, 0.10, 0.25, 0.50, 1]:
            y = clean[clean[k] <= cap]
            rows.append(
                dict(
                    unit=k,
                    cap=cap,
                    n=len(y),
                    positive=y["first"].sum(),
                    positive_tasks=y[y["first"] == 1].task.nunique(),
                )
            )
    save("spatial", rows)
    return clean


def codecs(x, name):
    assert (x.frames == x.verified_frames).all()
    out = []
    for tag, q in [("pooled", x), *list(x.groupby("system"))]:
        agg = q.groupby("task").sum(numeric_only=True)
        ix = draw(q.groupby("task").site.first().to_numpy())
        f = agg.full_bytes.to_numpy()
        for mode in [
            "png",
            "full",
            "repeat",
            "xor",
            "tile",
            "adaptive",
            "layout",
            "adaptive_k5",
            "adaptive_k10",
            "shuffled",
            "history",
        ]:
            b = agg[mode + "_bytes"].to_numpy()
            lo, hi = ci(1 - b[ix].sum(1) / f[ix].sum(1))
            out.append(
                dict(
                    platform=name,
                    system=tag,
                    episodes=len(q),
                    frames=q.frames.sum(),
                    mode=mode,
                    bytes=b.sum(),
                    saving=1 - b.sum() / f.sum(),
                    lo=lo,
                    hi=hi,
                )
            )
    return out


def generations(web):
    g = read("generations").sort_values(["task", "system", "step"])
    valid = web.dropna(subset=["reported"])
    assert len(g) == len(g.drop_duplicates(["task", "system", "step"]))
    per = g.groupby(["task", "system"])[["input", "output", "cache"]].sum()
    assert (
        per.loc[valid.set_index(["task", "system"]).index].values
        == valid[["input", "output", "cache"]].values
    ).all()
    g["expanded"] = g.input + g.cache
    grecs = []
    for name, df in [
        ("all", g),
        ("matched", g[g.task.isin(pair(web, web.reported.notna()).task)]),
        (
            "primary",
            g[g.task.isin(pair(web, web.reported.notna() & (web.native == 1)).task)],
        ),
    ]:
        for tag, q in df.groupby("system"):
            prev = q.groupby("task").shift()
            first = (q.cache > 0) & (prev.cache == 0)
            grecs.append(
                dict(
                    group=name,
                    system=tag,
                    calls=len(q),
                    positive=(q.cache > 0).sum(),
                    exceeds=(q.cache > q.input + q.output).sum(),
                    input_falls=(q.input < prev.input).sum(),
                    expanded_falls=(q.expanded < prev.expanded).sum(),
                    pairs=prev.cache.notna().sum(),
                    starts=first.sum(),
                    joint=sum(
                        first & (q.input < prev.input) & (q.expanded > prev.expanded)
                    ),
                )
            )
    save("usage", grecs)


def checked_codec(tag):
    data = read(tag + "_codec").set_index(["task", "system"]).sort_index()
    perm = read(tag + "_permuted").set_index(["task", "system"]).sort_index()
    layout = read(tag + "_layout").set_index(["task", "system"]).sort_index()
    hist = read(tag + "_history").set_index(["task", "system"]).sort_index()
    for q in [perm, layout, hist]:
        assert q.frames.equals(data.frames) and q.verified_frames.equals(data.frames)
    assert data.full_bytes.equals(perm.full_bytes)
    assert data.first_bytes.equals(perm.first_bytes)
    assert (
        data.adaptive_bytes
        <= data[["tile_bytes", "xor_bytes", "full_bytes", "repeat_bytes"]].min(axis=1)
    ).all()
    data["shuffled_bytes"] = perm.adaptive_bytes
    data["layout_bytes"] = layout.layout_bytes
    data["history_bytes"] = hist.history_bytes
    return data.reset_index()


def additional(w, p, s, clean):
    rows = []
    for tag, df in [("web", w), ("desktop", p)]:
        agg = df.groupby("task").sum(numeric_only=True)
        ix = draw(df.groupby("task").site.first().to_numpy())
        for den, num in [
            ("layout", "tile"),
            ("shuffled", "adaptive"),
            ("tile", "adaptive"),
            ("png", "adaptive"),
        ]:
            x, y = [agg[k + "_bytes"].to_numpy() for k in (den, num)]
            lo, hi = ci(1 - y[ix].sum(1) / x[ix].sum(1))
            rows.append(
                dict(
                    group=tag,
                    base=den,
                    mode=num,
                    reduction=1 - y.sum() / x.sum(),
                    lo=lo,
                    hi=hi,
                )
            )
    save("controls", rows)
    q = w.copy()
    q["moved"] = ((q.lower - q.old_lower).abs() > 1e-9).astype(int)
    save(
        "rubrics",
        q.groupby(["system", "edited"])
        .agg(
            n=("task", "size"),
            moved=("moved", "sum"),
            old=("old_lower", "mean"),
            lower=("lower", "mean"),
            upper=("upper", "mean"),
        )
        .reset_index(),
    )
    rows = []
    for k, d in [
        ("all", clean),
        ("low", clean[clean.visible <= 0.01]),
        ("high", clean[clean.visible > 0.01]),
    ]:
        m = d.merge(
            q[["task", "system", "success", "native", "edited"]], on=["task", "system"]
        )
        for key in ["edited", "success", "native"]:
            for flag, sub in m.groupby(key):
                rows.append(
                    dict(
                        group=k,
                        stratum=key,
                        value=flag,
                        n=len(sub),
                        tasks=sub.task.nunique(),
                        first=sub["first"].sum(),
                        tasks_credited=sub[sub["first"] == 1].task.nunique(),
                    )
                )
    save("screen_strata", rows)


def inversions(web, desk):
    rows = []
    for label, df in [("web", web), ("desktop", desk)]:
        for sample, q in [("all", df), ("success", pair(df, df.success == 1))]:
            a, b = sides(q)
            ix = draw(a.site.to_numpy())
            for base in ["act", "frames", "full_bytes"]:
                x = (a[base] - b[base]).to_numpy()
                y = (a.adaptive_bytes - b.adaptive_bytes).to_numpy()
                for margin in [0, 0.05, 0.10]:
                    large = (
                        abs(y) > margin * np.minimum(a.adaptive_bytes, b.adaptive_bytes)
                    ).to_numpy()
                    opposite = (x * y < 0) & large
                    valid = x * y != 0
                    lo, hi = ci(opposite[ix].sum(1) / valid[ix].sum(1))
                    rows.append(
                        dict(
                            group=label,
                            sample=sample,
                            baseline=base,
                            margin=margin,
                            pairs=len(q) // 2,
                            valid=valid.sum(),
                            inverted=opposite.sum(),
                            C_short=sum(opposite & (x < 0)),
                            G_short=sum(opposite & (x > 0)),
                            rate=opposite.sum() / valid.sum(),
                            lo=lo,
                            hi=hi,
                        )
                    )
    save("inversions", rows)


def more_tests(web, z, p, d):
    cli = read("desktop_cli")
    cli.system = cli.system.map({"Codex": "C", "Antigravity": "G"})
    raw = p.merge(cli, on=["task", "system"], validate="one_to_one")
    assert (
        len(raw) == 470
        and (raw.input_tokens == raw.cli_input + raw.cache * (raw.system == "G")).all()
    )
    assert (raw.output_tokens == raw.cli_output).all()
    a = raw[raw.system == "G"]
    assert (a.cache > 0).sum() == 128
    save(
        "desktop_domains",
        d.assign(hit=d.success * d.completed)
        .groupby(["site", "system"])
        .agg(
            n=("task", "size"),
            finished=("completed", "sum"),
            scored=("score", "count"),
            wins=("success", "sum"),
            actions=("act", "sum"),
            frames=("observations", "sum"),
        )
        .reset_index(),
    )
    save(
        "desktop_matched",
        p.groupby(["site", "system"])
        .agg(
            pairs=("task", "size"),
            wins=("success", "sum"),
            actions=("act", "sum"),
            frames=("observations", "sum"),
            adaptive=("adaptive_bytes", "sum"),
        )
        .reset_index(),
    )
    rows = []
    for tag, q in [("web", web), ("desktop", p)]:
        sizes = read(tag + "_sizes")
        sizes.system = sizes.system.replace({"Codex": "C", "Antigravity": "G"})
        data = q.merge(
            sizes,
            on=["task", "system", "frames", "verified_frames"],
            validate="one_to_one",
        )
        assert len(q) == len(data) and (data.tile_bytes == data.tile_32_bytes).all()
        agg = data.groupby("task").sum(numeric_only=True)
        ix = draw(data.groupby("task").site.first().to_numpy())
        f = agg.full_bytes.to_numpy()
        for side in [8, 16, 32, 64, 128, 256]:
            b = agg[f"tile_{side}_bytes"].to_numpy()
            lo, hi = ci(1 - b[ix].sum(1) / f[ix].sum(1))
            rows.append(
                dict(
                    group=tag,
                    side=side,
                    total=b.sum(),
                    saving=1 - b.sum() / f.sum(),
                    lo=lo,
                    hi=hi,
                )
            )
    save("sizes", rows)
    diffs = []
    for name, x in [("web", z), ("desktop", p)]:
        l, r = sides(x)
        ix = draw(l.site.to_numpy())

        def ratio(unit):
            a, b = l[unit].to_numpy(), r[unit].to_numpy()
            u, v = l.success.to_numpy(), r.success.to_numpy()
            return (
                a.sum() * v.sum() / (b.sum() * u.sum()),
                (a[ix].sum(1) / u[ix].sum(1)) / (b[ix].sum(1) / v[ix].sum(1)),
            )

        f, boot = ratio("adaptive_bytes")
        for base in ["frames", "full_bytes"]:
            y, k = ratio(base)
            lo, hi = ci(boot - k)
            diffs.append(dict(group=name, base=base, delta=f - y, lo=lo, hi=hi))
    save("contrasts", diffs)


def assemble(with_codec=True):
    w = read("web")
    d = read("desktop").rename(
        columns=dict(
            domain="site",
            actor_seconds="seconds",
            total_tokens="inclusive",
            actions="act",
            cached_tokens="cache",
        )
    )
    d.system = d.system.map({"Codex": "C", "Antigravity": "G"})
    d["success"] = (d.score == 1).astype(int)
    d["fresh"] = d.inclusive - d.cache
    s = read("screens").merge(
        w[["task", "system", "site"]], on=["task", "system"], validate="many_to_one"
    )
    w["fresh"] = w.reported - w.cache * (w.system == "C")
    w["inclusive"] = w.reported + w.cache * (w.system == "G")
    assert (
        len(w) == 120
        and len(d) == 720
        and len(s) == 1440
        and (w.fresh.dropna() > 0).all()
    )
    compare = s.groupby(["task", "system"]).agg(
        calls=("call", "size"), act=("method", lambda t: (t == "act").sum())
    )
    assert compare.equals(w.set_index(["task", "system"])[["calls", "act"]])
    for _, q in s.groupby(["task", "system"]):
        seen = prev = 0
        for ev in q.itertuples():
            assert bool(ev.established & ~seen) == bool(ev.first)
            assert bool(ev.established & ~prev) == bool(ev.gain)
            seen |= ev.established
            prev = ev.established
    clean = screens(s)
    bytecols = []
    if with_codec:
        generations(w)
        wc = checked_codec("web")
        dc = checked_codec("desktop")
        dc.system = dc.system.replace({"Codex": "C", "Antigravity": "G"})
        w = w.merge(wc, on=["task", "system"], validate="one_to_one")
        d = d.merge(dc, on=["task", "system"], how="left", validate="one_to_one")
        bytecols = [
            "frames",
            "png_bytes",
            "full_bytes",
            "repeat_bytes",
            "xor_bytes",
            "tile_bytes",
            "adaptive_bytes",
        ]
    z = pair(w, (w.native == 1) & w.reported.notna())
    p = pair(d, d.completed == 1)
    assert (len(z), len(p)) == (112, 470)
    if with_codec:
        assert (
            p.frames.sum() == 5694
            and w.frames.sum() == 1161
            and (p.frames == p.observations).all()
        )
        additional(w, p, s, clean)
        from paired import run

        run(w, z, p, d, clean)
        inversions(z, p)
        more_tests(w, z, p, d)
        save("codec", codecs(w, "Web") + codecs(p, "Desktop"))
    webcols = [
        "act",
        "calls",
        "seconds",
        "reported",
        "fresh",
        "inclusive",
        "cache",
        "input",
        "output",
    ] + bytecols
    deskcols = [
        "act",
        "seconds",
        "observations",
        "fresh",
        "inclusive",
        "cache",
    ] + bytecols
    samples = {
        "web": (z, webcols),
        "native": (w[w.native == 1], ["act", "calls", "seconds"] + bytecols),
        "all_web": (w, ["act", "calls", "seconds"] + bytecols),
        "metered": (pair(w, w.reported.notna()), webcols),
        "finish_web": (pair(z, z.finish == 1), webcols),
        "both_web": (pair(z, z.success == 1), webcols),
        "desktop": (p, deskcols),
        "both_desktop": (pair(p, p.success == 1), deskcols),
        "scored_desktop": (
            pair(d, d.score.notna()),
            ["act", "seconds", "observations"],
        ),
    }
    for k in ["initial", "site", "reference"]:
        for v, q in z.groupby(k):
            samples[k + "_" + str(v)] = (q, webcols)
    stats, tests = [], []
    for name, (x, cols) in samples.items():
        test, rows = resources(name, x, cols)
        stats += rows
        tests.append(test)
    save("efficiency", stats)
    save("outcomes", tests)
    save(
        "budgets",
        thresholds(
            "web",
            z,
            dict(
                act=[2, 4, 6, 8, 10, 12, 15, 20, 30, 60],
                calls=[4, 6, 8, 10, 12, 15, 20, 30, 60],
                **{
                    k: np.array(
                        [25, 50, 100, 150, 200, 300, 500, 750, 1000, 2000, 5000]
                    )
                    * 1000
                    for k in ["reported", "fresh", "inclusive"]
                },
            ),
        )
        + thresholds(
            "desktop",
            p,
            dict(
                act=[2, 4, 6, 8, 10, 12, 14, 15],
                inclusive=np.array([25, 50, 100, 150, 200, 300, 500, 750, 1000]) * 1000,
            ),
        ),
    )
    meter(z)
    return w, z, p, clean


if __name__ == "__main__":
    web, z, p, clean = assemble()
    import subprocess, sys

    subprocess.run(
        [sys.executable, str(ROOT / "x264_summary.py")], cwd=ROOT, check=True
    )
    from tables import create_tables

    create_tables(OUT)
    from extra import create

    create(OUT, clean)
    from plots import draw_figures

    draw_figures(web, z, p, clean, OUT)
    print("Rebuilt tables and plots in", OUT)
