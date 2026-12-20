"""One read-only decision at a time in the VisualWebArena Classifieds mirror.
The task file and browser screens stay local. The browser follows only same-site links.
"""
import json, argparse, os, re, hashlib
from pathlib import Path
from urllib.parse import urlencode, urlparse, urljoin
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
# Keyword, category, minimum, maximum and sort direction derived from the requests.
FACETS = {
    0: ("kayak", "", "", "", "asc"),
    1: ("Toyota", "", 3000, 6000, "asc"),
    2: ("", "Jewelry", 300, 600, "new"),
    3: ("", "Photo + video", 1000, 1200, "new"),
    17: ("bike", "", 900, 950, "asc"),
    18: ("iPhone", "", "", "", "new"),
    19: ("painting", "Arts + crafts", 80, 100, "new"),
    20: ("Xbox", "", "", "", "new"),
}


def clean(u):
    return str(u).replace("localhost", "127.0.0.1").removesuffix("/")


def save(p, x):
    p.write_text(json.dumps(x, indent=1))


def read(p):
    return json.loads(p.read_text())


def browser(job, cmd):
    ids = {x["id"] for x in read(HERE / "manifest.json")["phases"][0]["jobs"]}
    if job not in ids:
        raise ValueError("Unknown trial")
    task, rep, view = job.split("_")
    task = int(task[1:])
    spec = next(s for s in read(Path(os.environ["VWA_CONFIG"])) if s["task_id"] == task)
    origin = spec["start_url"].rstrip("/")
    assert urlparse(origin).hostname in ("localhost", "127.0.0.1")
    g = spec["eval"]
    assert g["url_note"] == "EXACT" and g["eval_types"] == ["url_match"]
    path = Path(os.environ.get("VWA_EPISODES", "episodes")) / job
    if cmd == "start":
        path.mkdir(parents=True, exist_ok=False)
        state = {"pages": [], "moves": [], "frames": []}
    else:
        assert not (path / "result.json").exists()
        state = read(path / "state.json")
    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        page = b.new_page(
            viewport={"width": 1280, "height": 2400}, device_scale_factor=1
        )
        page.set_default_timeout(15000)

        def route(r):
            valid = r.request.method == "GET" and (
                r.request.url.startswith(origin + "/")
                or r.request.url.startswith("data:")
            )
            if valid:
                r.continue_()
            else:
                r.abort()

        page.route("**/*", route)

        def load(u):
            assert u.startswith(origin + "/")
            resp = page.goto(u, wait_until="load", timeout=25000)
            assert resp.ok and page.url.startswith(origin + "/")
            page.evaluate("document.fonts.ready")

        def snapshot():
            raw = page.screenshot(animations="disabled")
            p = path / f"view_{len(state['frames'])}.png"
            p.write_bytes(raw)
            state["frames"].append(hashlib.sha256(raw).hexdigest())
            return p

        if cmd == "start":
            load(origin + "/")
            categories = page.locator('select[name="sCategory"] option').evaluate_all(
                "xs=>Object.fromEntries(xs.map(o=>[o.textContent.trim(),o.value]))"
            )
            word, cat, lo, hi, order = FACETS[task]
            query = dict(
                page="search",
                sPattern=word,
                sCategory=categories[cat] if cat else "",
                sPriceMin=lo,
                sPriceMax=hi,
                sOrder="i_price" if order == "asc" else "dt_pub_date",
                iOrderType="asc" if order == "asc" else "desc",
            )
            url = (
                origin
                + "/index.php?"
                + urlencode({k: v for k, v in query.items() if v != ""})
            )
        elif cmd == "next":
            assert len(state["pages"]) < 3 and state["next"]
            url = state["next"]
        else:
            i = int(cmd) - 1
            assert 0 <= i < sum(map(len, state["pages"]))
            url = sum(state["pages"], [])[i]
            assert "page=item&" in url
        load(url)
        state["moves"].append(cmd)
        if cmd not in ["start", "next"]:
            snapshot()
            refs = [clean(u) for u in g["reference_url"].split(" |OR| ")]
            terminal = clean(page.url)
            assert terminal == clean(url)
            result = dict(
                task=task,
                rep=int(rep[1:]),
                view=view,
                success=int(terminal in refs),
                choice=int(cmd),
                pages=len(state["pages"]),
                frames=len(state["frames"]),
                in_first=int(any(clean(u) in refs for u in state["pages"][0])),
                reachable=int(any(clean(u) in refs for u in sum(state["pages"], []))),
            )
            save(path / "state.json", state)
            save(path / "result.json", result)
            print("Listing opened. Trial finished.")
            b.close()
            return
        loc = page.locator("li.listing-card")
        u = loc.locator("a.listing-thumb").evaluate_all("xs=>xs.map(a=>a.href)")
        text = loc.all_inner_texts()
        assert len(u) == len(text) and u
        off = sum(map(len, state["pages"]))
        state["pages"].append(u)
        n = page.locator("a.searchPaginationNext")
        state["next"] = (
            urljoin(url, n.first.get_attribute("href"))
            if n.count() and len(state["pages"]) < 3
            else None
        )
        p = snapshot()
        save(path / "state.json", state)
        print("Task:", spec["intent"])
        print(
            "Listings in ascending price order."
            if FACETS[task][-1] == "asc"
            else "Newest listings first."
        )
        for i, s in enumerate(text, off + 1):
            print(i, re.sub(r"\s+", " ", s)[:440])
        if view == "image":
            print("Inspect this current screenshot before choosing:", p.resolve())
        if state["next"]:
            print(
                "Next page available. You can also choose an earlier listing by its number."
            )
        else:
            print("Last available page. Choose a listing.")
        b.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("decision")
    a = ap.parse_args()
    browser(a.job, a.decision)
