"""Verify and export completed trial measurements. No prompts or webpages are exported."""
from pathlib import Path
import os, sys, json
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from PIL import Image
import hashlib
from collections import defaultdict

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from codec import summarize_episode


def read(p):
    return json.loads(p.read_text())


def measure(folder):
    r = read(folder / "result.json")
    state = read(folder / "state.json")
    src = [folder / f"view_{n}.png" for n in range(r["frames"])]
    assert state["moves"] == ["start"] + ["next"] * (r["pages"] - 1) + [
        str(r["choice"])
    ]
    assert len(state["pages"]) == r["pages"] == len(src) - 1
    assert folder.name == f"q{r['task']}_r{r['rep']}_{r['view']}"
    assert 1 <= r["pages"] <= 3
    assert all(1 <= len(ls) <= 12 for ls in state["pages"])
    spec = next(
        t for t in read(Path(os.environ["VWA_CONFIG"])) if t["task_id"] == r["task"]
    )
    rule = spec["eval"]
    assert rule["eval_types"] == ["url_match"] and rule["url_note"] == "EXACT"

    def normalize(url):
        return url.replace("localhost", "127.0.0.1").rstrip("/")

    targets = {normalize(u) for u in rule["reference_url"].split(" |OR| ")}
    candidates = [normalize(u) for page in state["pages"] for u in page]
    assert 1 <= r["choice"] <= len(candidates)
    assert r["success"] == (candidates[r["choice"] - 1] in targets)
    assert r["reachable"] == bool(targets.intersection(candidates))
    assert r["in_first"] == bool(
        targets.intersection(map(normalize, state["pages"][0]))
    )
    data = summarize_episode(src, state["frames"])
    r.update(
        {
            k: data[k]
            for k in ["verified_frames", "png_bytes", "adaptive_bytes", "full_bytes"]
        }
    )
    r["offered_png_bytes"] = (
        sum(x.stat().st_size for x in src[:-1]) if r["view"] == "image" else 0
    )
    r["cards"] = sum(len(u) for u in state["pages"])
    hashes = [
        hashlib.sha256(Image.open(p).convert("RGB").tobytes()).hexdigest()
        for p in src[:-1]
    ]
    return r, state["pages"], hashes


def run():
    jobs = read(HERE / "manifest.json")["phases"][0]["jobs"]
    folders = [Path(os.environ.get("VWA_EPISODES", "episodes")) / j["id"] for j in jobs]
    assert all((d / "result.json").exists() for d in folders)
    pages = defaultdict(set)
    images = defaultdict(set)
    rows = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for row, links, digests in pool.map(measure, folders):
            rows.append(row)
            for i, (ls, h) in enumerate(zip(links, digests)):
                key = row["task"], i
                pages[key].add(tuple(ls))
                images[key].add(h)
    assert all(len(v) == 1 for v in pages.values())
    for r in rows:
        r["first_screen_variants"] = len(images[r["task"], 0])
        r["first_cards"] = len(next(iter(pages[r["task"], 0])))
    df = pd.DataFrame(rows)
    df.to_csv(os.environ.get("VWA_EXPORT", "live.csv"), index=False)
    print(df.groupby("view")[["success", "pages", "frames", "offered_png_bytes"]].sum())
    print(
        df.pivot(
            index="task", columns=["view", "rep"], values=["success", "choice", "pages"]
        )
    )


if __name__ == "__main__":
    run()
