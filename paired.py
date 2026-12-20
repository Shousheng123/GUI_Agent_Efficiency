"""Paired resource rankings and stratified sensitivity checks."""
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from reproduce import read, save, draw, ci, pair, sides, OUT


def at(a, b):
    return a.to_numpy(), b.to_numpy()


def ratio(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return np.divide(
        x,
        y,
        out=np.full(np.broadcast(x, y).shape, np.nan),
        where=(y != 0) & np.isfinite(y),
    )


def row(label, successes, a, b, unit, ix):
    x, y = at(a[unit], b[unit])
    h, k = at(a.act, b.act)
    flips = (h - k) * (x - y) < 0
    valid = (h != k) & (x != y)
    rate = ratio(flips[ix].sum(1), valid[ix].sum(1))
    lo, hi = ci(rate) if valid.any() else (np.nan, np.nan)
    return dict(
        sample=label,
        joint=successes,
        unit=unit,
        n=len(h),
        unequal=valid.sum(),
        action_ties=(h == k).sum(),
        cost_ties=((h != k) & (x == y)).sum(),
        inverse=flips.sum(),
        C_shorter=sum(h < k),
        C_inverse=sum(flips & (h < k)),
        G_inverse=sum(flips & (h > k)),
        share=ratio(flips.sum(), valid.sum()).item(),
        lo=lo,
        hi=hi,
    )


def transitions(label, joint, a, b, ix, source, target, margin):
    # Retain all action-untied pairs. A byte tie or a change below the
    # margin goes into the middle category in each representation.
    x, y = at(a.act, b.act)
    use = x != y

    def status(k):
        l, r = at(a[k], b[k])
        return np.where(
            np.abs(l - r) > margin * np.minimum(l, r), np.sign((l - r) * (x - y)), 0
        )

    old, new = status(source), status(target)
    cells = {}
    for (i, u), (j, v) in product([(-1, "D"), (0, "T"), (1, "A")], repeat=2):
        cells[u + v] = int(((old == i) & (new == j) & use).sum())
    assert sum(cells.values()) == use.sum()
    change = (new < 0).astype(int) - (old < 0).astype(int)
    lo, hi = ci(ratio(change[ix].sum(1), use[ix].sum(1)))
    return dict(
        sample=label,
        joint=joint,
        source=source,
        target=target,
        margin=margin,
        n=use.sum(),
        before=(old < 0).sum(),
        after=(new < 0).sum(),
        created=(change > 0).sum(),
        resolved=(change < 0).sum(),
        net=change.sum() / use.sum(),
        lo=lo,
        hi=hi,
        **cells
    )


def estimate(a, b, k, weight=None):
    w = np.ones(len(a)) if weight is None else weight
    u, v = at(a.success, b.success)
    x, y = at(a[k], b[k])
    return float(ratio(w @ x, w @ u)), float(ratio(w @ y, w @ v))


def stratified(p, d):
    a, b = sides(p)
    a = a.copy()
    b = b.copy()
    sizes = d[d.system == "C"].groupby("site").size()
    observed = b.groupby("site").size()
    weights = sizes / observed
    groups = {"Complete": np.ones(len(b), bool)}
    groups.update({n: (b.version == n).to_numpy() for n in ["3.5", "3.6", "3.5+3.6"]})
    groups.update({n: (b.site == n).to_numpy() for n in sorted(b.site.unique())})
    groups["Restored"] = groups["Complete"]
    groups["Uniform"] = groups["Complete"]
    out = []
    for group, subset in groups.items():
        c, g = a[subset], b[subset]
        w = np.ones(len(c))
        if group == "Restored":
            w = g.site.map(weights).to_numpy()
        if group == "Uniform":
            w = 1 / g.site.map(observed).to_numpy()
        ix = draw(c.site.to_numpy())
        action = c.act.to_numpy() - g.act.to_numpy()
        traffic = c.adaptive_bytes.to_numpy() - g.adaptive_bytes.to_numpy()
        valid = (action * traffic) != 0
        flips = action * traffic < 0
        rec = dict(
            sample=group,
            n=len(c),
            C_wins=c.success.sum(),
            G_wins=g.success.sum(),
            C_rate=w @ c.success / w.sum(),
            G_rate=w @ g.success / w.sum(),
            inv=flips.sum(),
            untied=valid.sum(),
            weighted_flip=ratio(w @ flips, w @ valid).item(),
        )
        for k in ["act", "seconds", "fresh", "inclusive", "adaptive_bytes"]:
            X, Y = estimate(c, g, k, w)
            rec[k] = float(ratio(X, Y))
            # Recompute ratio and both success denominators within the same draw.
            def value(t):
                return ratio(
                    (w * t[k].to_numpy())[ix].sum(1),
                    (w * t.success.to_numpy())[ix].sum(1),
                )

            rep = ratio(value(c), value(g))
            rec[k + "_lo"], rec[k + "_hi"] = ci(rep)
            rec[k + "_finite"] = np.isfinite(rep).sum()
        out.append(rec)
    save("strata", out)


def components(web):
    a, b = sides(web)
    ix = draw(a.site.to_numpy())
    rows = []
    constraints = []
    for name, key in [
        ("fresh_input", "input"),
        ("cache", "cache"),
        ("output", "output"),
    ]:
        c = a[key].to_numpy()
        if key == "input":
            c = c - a.cache.to_numpy()
        g = b[key].to_numpy()
        C, G = c.sum() / a.success.sum(), g.sum() / b.success.sum()
        x = c[ix].sum(1) / a.success.to_numpy()[ix].sum(1)
        y = g[ix].sum(1) / b.success.to_numpy()[ix].sum(1)
        lo, hi = ci(x / y)
        constraints.append(c < g)
        rows.append(
            dict(
                component=name,
                C=C,
                G=G,
                ratio=C / G,
                lo=lo,
                hi=hi,
                C_less=sum(c < g),
                G_less=sum(c > g),
            )
        )
    save("components", rows)
    save(
        "component_pairs",
        dict(
            task=a.task,
            C_strict=np.all(constraints, axis=0).astype(int),
            C_short=(a.act < b.act).astype(int),
        ),
    )


def type_analysis(clean):
    result = []
    for name, sub in [("both", clean), *list(clean.groupby("system"))]:
        for kind in ["type", "click", "other", "all"]:
            v = (
                sub
                if kind == "all"
                else (
                    sub[sub.kind == kind]
                    if kind != "other"
                    else sub[~sub.kind.isin(["type", "click"])]
                )
            )
            q = v.assign(
                small=(v.visible <= 0.01).astype(int),
                pos_small=v["first"] * (v.visible <= 0.01),
                den=1,
            )
            agg = q.groupby("task")[["den", "small", "pos_small", "first"]].sum()
            ix = draw(q.groupby("task").site.first().to_numpy())
            n, h, y, m = agg.sum().to_numpy()
            N, H, Y, M = (agg[k].to_numpy()[ix].sum(1) for k in agg)
            delta = ratio(M - Y, N - H) - ratio(Y, H)
            lo, hi = ci(delta)
            result.append(
                dict(
                    system=name,
                    kind=kind,
                    small=h,
                    pos_small=y,
                    large=n - h,
                    pos_large=m - y,
                    delta=ratio(m - y, n - h).item() - ratio(y, h).item(),
                    lo=lo,
                    hi=hi,
                )
            )
    save("event_types", result)


def extension(d):
    # Independently recorded desktop episodes. Reuse the exact prior C
    # measurements on the intersection with the primary desktop cohort.
    more = read("extension")
    more["success"] = (more.score == 1).astype(int)
    more["site"] = more.domain
    full = d[(d.system == "C") & (d.completed == 1)]
    assert (full.act == full.receipts).all()
    assert (more.query("ok==1").act == more.query("ok==1").receipts).all()
    c = full.drop(columns="frames").rename(columns={"observations": "frames"})[
        ["task", "site", "system", "success", "act", "score", "frames"]
    ]
    merged = pd.concat([c, more[more.ok == 1][c.columns]], ignore_index=True)
    other = read("extension_codec")
    old = read("desktop_codec")
    old = old[old.system == "Codex"].assign(system="C")
    replay = pd.concat([old, other], ignore_index=True)
    assert (replay.frames == replay.verified_frames).all()
    v = merged.merge(replay, on=["task", "system", "frames"], validate="one_to_one")
    assert len(merged) == len(v)
    assert (v.groupby("task").site.nunique() == 1).all()
    ret = {}
    estimates = []
    for label in ["D", "R"]:
        s = v[v.system.isin(["C", label])]
        s = s[s.groupby("task").system.transform("size") == 2]
        ret[label] = s
        a, b = sides(s)
        for key in ["act", "frames", "full_bytes", "adaptive_bytes"]:
            x, y = estimate(a, b, key)
            estimates.append(
                dict(
                    system=label,
                    metric=key,
                    n=len(a),
                    C_wins=a.success.sum(),
                    other_wins=b.success.sum(),
                    C_sum=a[key].sum(),
                    other_sum=b[key].sum(),
                    C_per=x,
                    other_per=y,
                    ratio=x / y,
                    both=sum((a.success + b.success) == 2),
                )
            )
    save("replication", estimates)
    return ret


def run(web, z, p, d, clean):
    cli = read("desktop_cli")
    cli.system = cli.system.map({"Codex": "C", "Antigravity": "G"})
    p = p.merge(cli, on=["task", "system"], validate="one_to_one")
    p["reported"] = p.cli_input + p.cli_output
    stratified(p, d)
    components(z)
    type_analysis(clean)

    def avc(tag, q):
        h = read(tag + "_x264")
        h.system = h.system.replace({"Codex": "C", "Antigravity": "G"})
        assert h.verified_frames.equals(h.frames)
        y = q.merge(
            h,
            on=["task", "system", "frames", "verified_frames", "png_bytes"],
            validate="one_to_one",
        )
        assert len(y) == len(q)
        return y

    samples = {"web": avc("web", z), "desktop": avc("desktop", p)}
    samples.update(extension(d))
    common = set(p.task) & set(samples["D"].task)
    samples["C-G shared"] = p[p.task.isin(common)]
    samples["C-D shared"] = samples["D"][samples["D"].task.isin(common)]
    clean_tag = read("extension").query("system=='D' and tag=='DeepSeek-Flash'").task
    samples["D single tag"] = samples["D"][samples["D"].task.isin(clean_tag)]
    from witness_audit import summarize

    save("support", summarize(OUT.parent / "data"))
    ranks = []
    trans = []
    for group, x in samples.items():
        for joint, t in [(0, x), (1, pair(x, x.success == 1))]:
            if len(t) < 4:
                continue
            a, b = sides(t)
            ix = draw(a.site.to_numpy())
            for metric in [
                "seconds",
                "reported",
                "fresh",
                "inclusive",
                "frames",
                "png_bytes",
                "full_bytes",
                "tile_bytes",
                "adaptive_bytes",
                "x264_bytes",
            ]:
                if metric in a:
                    ranks.append(row(group, joint, a, b, metric, ix))
            if group == "web":
                trans.append(
                    transitions(group, joint, a, b, ix, "reported", "inclusive", 0)
                )
            for base in ["full_bytes", "png_bytes"]:
                for target in ["adaptive_bytes", "x264_bytes"]:
                    if target in a:
                        for margin in [0, 0.1]:
                            trans.append(
                                transitions(
                                    group, joint, a, b, ix, base, target, margin
                                )
                            )
    save("rank_audit", ranks)
    save("transition", trans)
