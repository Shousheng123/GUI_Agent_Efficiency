"""Vector artwork derived from the released tables and binary tile masks."""
import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.ticker import PercentFormatter
from pathlib import Path
from matplotlib.patches import Rectangle

D = Path(__file__).resolve().parent / "data"
blue, red, ink, gray, green = "#1666a1", "#c45125", "#182f43", "#748899", "#127365"
mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#aebfca",
        "axes.titlesize": 8.5,
        "legend.frameon": False,
        "axes.titleweight": "bold",
        "xtick.color": ink,
        "ytick.color": ink,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "axes.axisbelow": True,
    }
)


def draw_figures(web, z, p, clean, out):
    def export(fig, name):
        fig.savefig(
            out / (name + ".pdf"),
            bbox_inches="tight",
            pad_inches=0.035,
            metadata={"CreationDate": None},
        )
        plt.close(fig)

    def grid(a):
        a.grid(axis="y", color="#e3ebf0", lw=0.6)

    # Selected browser action outputs in one browser episode.
    masks = pd.read_csv(D / "maps.csv")
    fig, ax = plt.subplots(1, 4, figsize=(3.32, 1.28))
    fig.subplots_adjust(wspace=0.14, left=0.015, right=0.99, bottom=0.15, top=0.96)
    for a, call in zip(ax, [3, 7, 8, 9]):
        m = masks[(masks.task == 1) & (masks.call == call)].iloc[0]
        q = clean[
            (clean.task == 1) & (clean.call == call) & (clean.system == "C")
        ].iloc[0]
        im = np.unpackbits(np.frombuffer(bytes.fromhex(m["mask"]), np.uint8)).reshape(
            64, 40
        )
        assert np.isclose(im.mean(), q.dirty32)
        tone = green if q["first"] else gray
        a.imshow(im, cmap=ListedColormap(["#edf1f5", tone]), interpolation="nearest")
        a.set_xticks([])
        a.set_yticks([])
        for spine in a.spines.values():
            spine.set_visible(False)
        a.set_title(f"{call}  {q.kind}", pad=3, fontsize=7.2, color=ink)
        a.set_xlabel(
            f"{q.visible:.2%}\n" + ("Credit" if q["first"] else "No credit"),
            fontsize=7.3,
            labelpad=3,
            color=tone,
            fontweight="bold",
        )
    export(fig, "masks")
    fig, axs = plt.subplots(1, 3, figsize=(6.95, 1.72))
    fig.subplots_adjust(wspace=0.27)
    for j, (a, col, title, cap) in enumerate(
        zip(
            axs,
            ["act", "reported", "inclusive"],
            ["(a) Browser actions", "(b) CLI tokens", "(c) Including cache reads"],
            [30, 1500, 3000],
        )
    ):
        for tag, c, ls in [("C", blue, "-"), ("G", red, "--")]:
            sub = z[z.system == tag]
            x = np.sort(sub.loc[sub.success == 1, col]) / (1 if j == 0 else 1000)
            a.step(
                [0, *x, max(cap, x[-1])],
                np.r_[0, np.arange(1, len(x) + 1), len(x)] / len(sub),
                color=c,
                lw=1.55,
                ls=ls,
                label=tag,
                where="post",
            )
        a.set_title(title, loc="left")
        a.set_ylim(-0.02, 1)
        a.set_xlim(0, cap)
        a.set_xlabel("Action limit" if j == 0 else "Token limit (thousands)")
        a.set_yticks([0, 0.25, 0.5, 0.75, 1])
        a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        if j == 0:
            a.set_ylabel("Completed tasks")
        if j == 1:
            a.legend(loc="lower right", fontsize=8, handlelength=1.6)
        grid(a)
    export(fig, "budgets")
    fig, ax = plt.subplots(1, 2, figsize=(6.75, 1.86))
    fig.subplots_adjust(wspace=0.35)
    g = pd.read_csv(D / "generations.csv")
    y = g[(g.task == 1) & (g.system == "G")]
    a = ax[0]
    a.set_title("(a) A cache read on web task 01", loc="left")
    a.plot(
        y.step, (y.input + y.cache) / 1000, color=green, lw=1.6, label="Input + read"
    )
    a.plot(y.step, y.input / 1000, color=red, lw=1.5, ls="--", label="Input")
    a.axvline(7, c=gray, lw=0.8, ls=":")
    a.set_ylabel("Tokens (thousands)")
    a.set_xlabel("Generation index")
    grid(a)
    a.legend(loc="upper left", fontsize=7.3)
    m = pd.read_csv(out / "efficiency.csv")
    m = m[m["sample"] == "web"].set_index("unit")
    a = ax[1]
    a.set_title("(b) Cost per web success", loc="left")
    d = np.linspace(0, 1, 401)
    limit = (
        m.loc["reported", "C_unit"]
        - m.loc["reported", "G_unit"]
        - d * m.loc["cache", "C_unit"]
    ) / m.loc["cache", "G_unit"]
    a.fill_between(d, 0, 0.32, color="#e4f1f8")
    a.fill_between(d, 0, limit.clip(0), color="#fbe3d5")
    a.plot(d[limit >= 0], limit[limit >= 0], color=ink, lw=1.3)
    a.scatter([0, 0.568759], [0.174561, 0], color=ink, s=12, clip_on=False, zorder=5)
    a.text(0.04, 0.039, "G lower", color=red, fontweight="bold")
    a.text(0.59, 0.217, "C lower", color=blue, fontweight="bold")
    a.set(
        xlim=(0, 1),
        ylim=(0, 0.32),
        xlabel="Discount on C reads",
        ylabel="Weight added to G reads",
    )
    a.set_yticks([0, 0.1, 0.2, 0.3])
    export(fig, "meters")
    fig, ax = plt.subplots(figsize=(3.32, 1.82))
    f = pd.read_csv(out / "efficiency.csv")
    keys = [
        "act",
        "frames",
        "full_bytes",
        "adaptive_bytes",
        "reported",
        "fresh",
        "inclusive",
    ]
    names = [
        "Actions",
        "Frames",
        "Full RGB",
        "Adaptive",
        "CLI total",
        "Zero weight",
        "Full weight",
    ]
    q = f[f["sample"] == "web"].set_index("unit").loc[keys]
    for i, (_, r) in enumerate(q.iterrows()):
        c = blue if r.ratio < 1 else red
        ax.plot([r.lo, r.hi], [i] * 2, c=c, lw=1.8)
        ax.scatter(r.ratio, i, c=c, s=16, zorder=3)
        ax.text(
            1.045,
            i,
            f"{r.ratio:.2f}",
            ha="left",
            transform=ax.get_yaxis_transform(),
            clip_on=False,
            va="center",
            fontsize=7.5,
            color=c,
            fontweight="bold",
        )
    ax.axvline(1, c=gray, lw=0.8, ls="--")
    ax.set_yticks(range(len(keys)), names)
    ax.set_xscale("log", base=2)
    ax.set_xticks([0.25, 0.5, 1, 2], ["0.25", "0.5", "1", "2"])
    ax.minorticks_off()
    ax.set_xlim(0.15, 3.1)
    ax.set_ylim(6.55, -0.6)
    ax.set_xlabel("C / G per success (log scale)")
    ax.spines.left.set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e8eff3")
    export(fig, "ratios")
    fig, ax = plt.subplots(1, 2, figsize=(6.8, 2))
    fig.subplots_adjust(wspace=0.37)
    m = pd.read_csv(out / "codec.csv")
    keys = ["repeat", "xor", "layout", "tile", "adaptive", "shuffled"]
    names = ["Repeat", "XOR", "All tiles", "Delta tiles", "Adaptive", "Shuffled"]
    y = np.arange(len(keys))
    for tag, co, delta in [("Web", blue, -0.17), ("Desktop", red, 0.17)]:
        r = m[(m.system == "pooled") & (m.platform == tag)].set_index("mode").loc[keys]
        ax[0].barh(
            y + delta,
            r.saving,
            height=0.30,
            color=co,
            label=tag,
            edgecolor="white",
            linewidth=0.15,
            hatch="////" if tag == "Desktop" else None,
        )
        ax[0].hlines(y + delta, r.lo, r.hi, color=ink, lw=0.9)
    a = ax[0]
    a.set_yticks(y, names)
    a.invert_yaxis()
    a.axvline(0, color=gray, lw=0.8)
    a.set_title("(a) Lossless screen replay", loc="left")
    a.set_xlabel("Bytes saved vs. full raster")
    a.set_xlim(-0.45, 0.92)
    a.set_xticks([-0.4, 0, 0.4, 0.8])
    a.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    a.legend(
        loc="lower left",
        bbox_to_anchor=(0.004, 0.08),
        fontsize=6.8,
        handlelength=0.8,
        handletextpad=0.35,
        borderpad=0,
    )
    a = ax[1]
    xx = np.linspace(0.0001, 0.5, 3000)
    for q, k, c, ls in [
        (clean, "Actions", gray, "-"),
        (clean[clean["first"] == 1], "First credits", green, "--"),
    ]:
        a.plot(
            xx,
            np.searchsorted(np.sort(q.visible), xx, side="right") / len(q),
            color=c,
            ls=ls,
            lw=1.65,
            label=k,
        )
    a.set_xscale("log")
    a.set_xticks([0.0001, 0.001, 0.01, 0.1, 0.5], ["0.01", "0.1", "1", "10", "50"])
    a.minorticks_off()
    a.set_xlim(0.0001, 0.5)
    a.set_ylim(0, 1.03)
    a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    a.set_xlabel("Visible change threshold (%)")
    a.set_ylabel("Cumulative share")
    a.axvline(0.01, c=ink, lw=0.8, ls=":")
    a.set_title("(b) Web actions below threshold", loc="left")
    a.legend(loc="upper left", fontsize=7.5)
    grid(a)
    export(fig, "pixels")

    fig, axs = plt.subplots(1, 3, figsize=(6.84, 1.9))
    fig.subplots_adjust(wspace=0.41)
    for j, (a, q, title) in enumerate(
        zip(axs[:2], [z, p], ["(a) Web pairs", "(b) Desktop pairs"])
    ):
        l, r = (q[q.system == s].sort_values("task") for s in ["C", "G"])
        x = l.act.to_numpy() - r.act.to_numpy()
        y = np.log2(l.adaptive_bytes.to_numpy() / r.adaptive_bytes.to_numpy())
        limit = max(1.3, abs(y).max() * 1.16)
        xmax = max(abs(x)) * 1.1
        a.fill_between([-xmax, 0], 0, limit, color="#fbe6d8")
        a.fill_between([0, xmax], -limit, 0, color="#fbe6d8")
        a.axhline(0, c=gray, lw=0.65)
        a.axvline(0, c=gray, lw=0.65)
        a.scatter(
            x, y, c=np.where(x * y < 0, red, blue), alpha=0.76, s=10, linewidths=0
        )
        a.set(xlim=(-xmax, xmax), ylim=(-limit, limit), xlabel="Action gap (C − G)")
        a.set_title(title, loc="left")
        if j == 0:
            a.set_ylabel("Adaptive bytes, log₂(C/G)")
        if j == 1:
            pos = np.flatnonzero(l.task.to_numpy() == 37)[0]
            a.annotate(
                "37",
                (x[pos], y[pos]),
                (-3, limit * 0.65),
                fontsize=7.8,
                arrowprops=dict(arrowstyle="-", lw=0.65, color=ink),
            )
    a = axs[2]
    d = pd.read_csv(out / "sizes.csv")
    for nm, c, style in [("web", blue, "o-"), ("desktop", red, "s--")]:
        u = d[d.group == nm]
        a.plot(
            np.log2(u.side),
            100 * u.saving,
            style,
            c=c,
            lw=1.4,
            ms=3,
            label=nm.capitalize(),
        )
    a.set_title("(c) Tile size", loc="left")
    a.set_xlabel("Tile side (pixels)")
    a.set_xticks(np.arange(3, 9), ["8", "16", "32", "64", "128", "256"])
    a.set_ylabel("Saved bytes (%)")
    a.set_ylim(0, 92)
    a.legend(loc="center right", fontsize=6.7, handlelength=1.3, borderpad=0.1)
    grid(a)
    export(fig, "pairs")

    # Paired changes with a fixed set of action-untied tasks per row.
    df = pd.read_csv(out / "transition.csv")
    changes = [
        ("Web   reads", "web", "reported", "inclusive"),
        ("Web   updates", "web", "full_bytes", "adaptive_bytes"),
        ("C/G   updates", "desktop", "full_bytes", "adaptive_bytes"),
        ("C/G   AVC", "desktop", "full_bytes", "x264_bytes"),
        ("C/D   updates", "D", "full_bytes", "adaptive_bytes"),
    ]
    fig, ax = plt.subplots(figsize=(3.28, 1.48))
    fig.subplots_adjust(left=0.27, bottom=0.27, top=0.99, right=0.86)
    ax.set_xlim(-70, 32)
    ax.set_ylim(-0.52, 4.52)
    ax.axvline(0, color=gray, ls="--", lw=0.8)
    ax.grid(axis="x", color="#e3ebf0", lw=0.6)
    ax.set_xticks([-60, -40, -20, 0, 20])
    ax.set_yticks(range(5), [row[0] for row in changes][::-1])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    for y, (_, g, src, dest) in enumerate(changes[::-1]):
        rec = df[
            (df["sample"] == g)
            & (df.joint == 0)
            & (df.source == src)
            & (df.target == dest)
            & (df.margin == 0)
        ]
        assert len(rec) == 1
        lo, v, hi = rec[["lo", "net", "hi"]].iloc[0] * 100
        col = green if src == "reported" else blue if g == "web" else red
        ax.errorbar(
            v,
            y,
            xerr=[[v - lo], [hi - v]],
            color=col,
            capsize=2,
            lw=1.25,
            fmt="o" if g == "web" else "s",
            ms=3.8,
        )
        ax.text(
            1.03,
            y,
            f"{v:+.1f}".replace("-", "−"),
            transform=ax.get_yaxis_transform(),
            color=col,
            ha="left",
            va="center",
            weight="bold",
            fontsize=7.3,
        )
    ax.set_xlabel(
        "Change in disagreement (percentage points)", fontsize=7.2, labelpad=2
    )
    export(fig, "shifts")
