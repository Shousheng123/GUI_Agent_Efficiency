"""Build numerical appendix fragments from the same machine-readable results."""
import pandas as pd


def create_tables(out):
    def read(name):
        return pd.read_csv(out / (name + ".csv"))

    def write(name, rows):
        with (out / (name + ".tex")).open("w", encoding="utf-8") as f:
            for row in rows:
                print(" & ".join(map(str, row)) + r"\\", file=f)

    costs = read("efficiency")
    rows = []
    for key, title in [
        ("web", "Primary"),
        ("both_web", "Both succeed"),
        ("finish_web", "Both finish"),
        ("initial_1", "Initial"),
        ("initial_0", "Expansion"),
        ("site_classifieds", "Classifieds"),
        ("site_reddit", "Reddit"),
        ("site_shopping", "Shopping"),
        ("reference_1", "With image"),
        ("reference_0", "No image"),
        ("metered", "Reconciled"),
        ("native", "Native"),
        ("all_web", "All labels"),
    ]:
        x = costs[costs["sample"] == key].set_index("unit")
        v = x.loc["act"]
        rows.append(
            [title, int(v.n), f"{int(v.C_success)}/{int(v.G_success)}"]
            + [
                f'{x.loc[k,"ratio"]:.2f}' if k in x.index else "--"
                for k in ["act", "reported", "fresh", "inclusive", "adaptive_bytes"]
            ]
        )
    write("subsets", rows)
    b = read("budgets")
    for name, keys in [
        (
            "token_grid",
            [("web", k) for k in ["reported", "fresh", "inclusive"]]
            + [("desktop", "inclusive")],
        ),
        ("action_grid", [("web", "act"), ("web", "calls"), ("desktop", "act")]),
    ]:
        sets = [b[(b.group == g) & (b.metric == k)].set_index("cap") for g, k in keys]
        rows = []
        for lim in sorted(set().union(*(set(q.index) for q in sets))):
            values = [
                f'{int(q.loc[lim,"C"])}/{int(q.loc[lim,"G"])}'
                if lim in q.index
                else "--"
                for q in sets
            ]
            rows.append([int(lim // 1000 if name == "token_grid" else lim), *values])
        write(name, rows)
    sizes = read("sizes")
    rows = []
    for side, z in sizes.groupby("side"):
        items = []
        for n in ["web", "desktop"]:
            u = z[z.group == n].iloc[0]
            items.extend(
                [
                    f"{u.total/1e6:.1f}",
                    f"{100*u.saving:.1f} [{100*u.lo:.1f}, {100*u.hi:.1f}]",
                ]
            )
        rows.append([side, *items])
    write("size_grid", rows)
    dm = read("desktop_matched")
    domains = read("desktop_domains")
    names = [
        "Chrome",
        "GIMP",
        "Calc",
        "Impress",
        "Writer",
        "Multi-app",
        "OS",
        "Thunderbird",
        "VLC",
        "VS Code",
    ]
    rows = []
    for label, (key, x) in zip(names, dm.groupby("site", sort=True)):
        n = domains[(domains.site == key) & (domains.system == "C")].n.iloc[0]
        y = x.set_index("system")

        def both(k):
            return f"{y.loc['C',k]}/{y.loc['G',k]}"

        rows.append(
            [
                label,
                f"{y.loc['C','pairs']}/{n}",
                both("wins"),
                both("actions"),
                both("frames"),
                f"{y.loc['C','adaptive']/1e6:.2f}/{y.loc['G','adaptive']/1e6:.2f}",
            ]
        )
    write("domains", rows)
    area = read("spatial")
    rows = []
    for lim in [0, 0.001, 0.01, 0.05, 0.1, 0.25, 0.50, 1]:
        q = area[area.cap == lim].set_index("unit")
        rows.append(
            [f"{100*lim:g}" + r"\%"]
            + [
                f"{int(q.loc[k,'positive'])}/{int(q.loc[k,'n'])}"
                for k in ["changed", "visible", "dirty16", "dirty32", "dirty64"]
            ]
        )
    write("areas", rows)
    c = read("codec")
    rows = []
    for key, label in [
        ("repeat", "Repeat"),
        ("history", "History"),
        ("xor", "XOR"),
        ("tile", "Tile"),
        ("adaptive", "Adaptive"),
        ("shuffled", "Shuffled"),
        ("adaptive_k5", "Every 5"),
        ("adaptive_k10", "Every 10"),
    ]:
        row = [label]
        for tag in ["Web", "Desktop"]:
            q = c[(c.platform == tag) & (c["mode"] == key)].set_index("system")
            for sys in ["C", "G"]:
                row.append(f"{100*q.loc[sys,'saving']:.1f}")
        rows.append(row)
    write("systems", rows)
