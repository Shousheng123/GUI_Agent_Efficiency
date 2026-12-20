"""Reconcile independently recovered counters and generate the paired analysis tables."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent


def data(name):
    return pd.read_csv(ROOT / "data" / f"{name}.csv")


def check_matched(verdicts, clean):
    # Reconstruct the optimal match without the text or the private answer key.
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    low = clean[clean.visible <= 0.01].copy()
    keys = ["task", "system", "call", "first"]
    control = verdicts.merge(low, on=keys, validate="one_to_one")
    assert len(control) == 40 and control["first"].sum() == 20
    pairs = []
    for _, h in low.groupby(["site", "system", "kind"]):
        pos = h[h["first"] == 1]
        if pos.empty:
            continue
        neg = h[h["first"] == 0]

        def distance(name):
            return np.abs(pos[name].to_numpy()[:, None] - neg[name].to_numpy()[None, :])

        cost = distance("visible") / 0.01 + distance("call") / 20
        src, dst = linear_sum_assignment(cost)
        for a, b in zip(src, dst):
            x, y = pos.iloc[a], neg.iloc[b]
            pairs.append(
                dict(
                    task=x.task,
                    system=x.system,
                    call=x.call,
                    control_task=y.task,
                    control_call=y.call,
                    kind=x.kind,
                    distance=cost[a, b],
                )
            )
    table = pd.DataFrame(pairs)
    expected = set(map(tuple, control[control["first"] == 0][keys[:3]].values))
    assert len(table) == 20
    assert expected == set(
        map(tuple, table[["control_task", "system", "control_call"]].values)
    )
    table.to_csv(ROOT / "results/matched.csv", index=False)


def audit(clean):
    keys = ["task", "system", "step"]
    fields = ["input", "output", "cache", "thinking"]
    g = data("generations").set_index(keys)
    c = data("counter_checks").set_index(keys)
    assert g.index.is_unique and c.index.is_unique
    assert (c[fields] == g.loc[c.index, fields]).all().all()
    gc = c.xs("G", level="system")
    assert (gc.other_output + gc.thinking == gc.output).all()
    f = data("counter_finals").set_index(keys[:2]).sort_index()
    totals = g.groupby(level=keys[:2])[fields].sum()
    errors = (totals != f[fields]).any(axis=1)
    assert errors[errors].index.tolist() == [(45, "G")]
    report = []
    for s in ["C", "G"]:
        recovered = c.xs(s, level="system")
        report.append(
            dict(
                system=s,
                matched=len(recovered),
                above_input=int((recovered.cache > recovered.input).sum()),
                runs=recovered.index.get_level_values("task").nunique(),
                reconciled=int((~errors.xs(s, level="system")).sum()),
            )
        )
    pd.DataFrame(report).to_csv(ROOT / "results/counter_audit.csv", index=False)
    r = data("blind")
    assert len(r) == 40 and not r.duplicated(["task", "system", "call"]).any()
    assert r.groupby(["batch", "task"]).size().max() == 1
    assert r.groupby("batch").size().tolist() == [10] * 4
    check_matched(r, clean)
    assert r[["tx", "vi"]].isin(["no", "yes", "uncertain"]).all().all()
    r.groupby(["first", "tx", "vi"]).size().rename("n").to_csv(
        ROOT / "results/blind_counts.csv"
    )


def create(out, clean):
    audit(clean)

    def read(n):
        return pd.read_csv(out / f"{n}.csv")

    def write(name, rows):
        (out / (name + ".tex")).write_text(
            "".join(" & ".join(map(str, row)) + r"\\" + "\n" for row in rows)
        )

    rank = read("rank_audit").set_index(["sample", "joint", "unit"])
    rows = []
    for key, label in [
        ("seconds", "Time"),
        ("frames", "Frames"),
        ("reported", "Client tokens"),
        ("fresh", r"Tokens $w{=}0$"),
        ("inclusive", r"Tokens $w{=}1$"),
        ("png_bytes", "PNG"),
        ("full_bytes", "Full RGB"),
        ("adaptive_bytes", "Adaptive"),
        ("x264_bytes", "AVC"),
    ]:
        cells = [label]
        for site in ["web", "desktop"]:
            for joint in [0, 1]:
                s = rank.loc[site, joint, key]
                cells.append(f"{s.inverse:.0f}/{s.unequal:.0f}")
        rows.append(cells)
    write("ranks", rows)
    t = (
        read("transition")
        .query("source=='full_bytes'")
        .set_index(["sample", "joint", "target", "margin"])
    )
    rows = []
    for sample, tag in [("desktop", "G"), ("D", "D")]:
        for j in [0, 1]:
            for target, m, mode in [
                ("adaptive_bytes", 0, "Ada."),
                ("adaptive_bytes", 0.1, r"$>10\%$"),
                ("x264_bytes", 0, "AVC"),
            ]:
                if sample == "D" and mode == "AVC":
                    continue
                s = t.loc[sample, j, target, m]
                rows.append(
                    [
                        tag + ("+" if j else ""),
                        mode,
                        int(s.n),
                        int(s.before),
                        int(s.created),
                        int(s.resolved),
                        int(s.after),
                        f"{100*s.net:.1f} [{100*s.lo:.1f}, {100*s.hi:.1f}]",
                    ]
                )
    write("flow", rows)
    rows = []
    for s in read("strata").itertuples():
        label = {
            "libreoffice_calc": "Calc",
            "libreoffice_impress": "Impress",
            "libreoffice_writer": "Writer",
            "multi_apps": "Multi-app",
            "vs_code": "VS Code",
            "gimp": "GIMP",
            "vlc": "VLC",
            "3.5+3.6": "Mixed",
            "os": "OS",
        }.get(s.sample, s.sample.capitalize())
        rows.append(
            [
                label,
                s.n,
                f"{s.C_rate*100:.1f}",
                f"{s.G_rate*100:.1f}",
                f"{s.weighted_flip*100:.1f}",
                f"{s.act:.2f}",
                f"{s.inclusive:.2f}",
                f"{s.adaptive_bytes:.2f}",
            ]
        )
    write("strata", rows)
    q = data("live")
    assert len(q) == 32 and not q.duplicated(["task", "view", "rep"]).any()
    assert (q.frames == q.verified_frames).all() and (q.frames == q.pages + 1).all()
    assert q.first_screen_variants.eq(1).all()
    labels = {
        0: "Kayak",
        1: "Toyota",
        2: "Jewelry",
        3: "Photo gear",
        17: "Bicycle",
        18: "iPhone",
        19: "Painting",
        20: "Xbox",
    }
    assert set(q.task) == set(labels)
    pairs = q.pivot(index=["task", "rep"], columns="view", values="success")
    pairs.groupby(["text", "image"]).size().rename("n").to_csv(out / "live_paired.csv")
    q.groupby("view")[
        ["success", "pages", "frames", "offered_png_bytes", "adaptive_bytes"]
    ].sum().to_csv(out / "live_summary.csv")
    rows = []
    for i, d in q.groupby("task"):
        assert len(d) == 4

        def cell(arm, unit):
            t = d[d.view.eq(arm)].sort_values("rep")
            assert t.rep.tolist() == [1, 2]
            return "/".join(map(str, t[unit])) if unit == "choice" else t[unit].sum()

        rows.append(
            [labels[i] + (r"$^\dagger$" if d.reachable.sum() == 0 else "")]
            + [
                cell(view, field)
                for view in ["text", "image"]
                for field in ["choice", "pages", "success"]
            ]
        )
    write("live", rows)
    short_names = {
        "current screenshot": "Current screen",
        "all screenshots": "All screens",
        "current AX": "Current page text",
        "current URL": "Current URL",
        "current action": "Current action",
        "all prior": "Earlier evidence",
    }
    write(
        "support",
        [
            [
                short_names[r.mask],
                r.cited_credits,
                r.cited_events,
                r.lost_credits,
                r.any_loss,
                r.all_lost,
            ]
            for r in read("support").itertuples()
            if r.mask in short_names
        ],
    )
