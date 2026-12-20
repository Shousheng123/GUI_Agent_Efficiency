"""Replay declared support-type checks from aggregate witness counts alone."""
from collections import Counter, defaultdict
from pathlib import Path
import csv


def summarize(folder):
    folder = Path(folder)

    def read(name):
        with (folder / name).open(newline="") as f:
            return list(csv.DictReader(f))

    cs = read("screen_witnesses.csv")
    es = read("screen_witness_events.csv")
    key = lambda r: (r["task"], r["system"], r["call"])
    groups = defaultdict(list)
    for c in cs:
        groups[key(c)].append(c)
    assert len(es) == len(groups) == 20 and len(cs) == 28
    for e in es:
        members = groups[key(e)]
        assert len(members) == int(e["credits"])
        for f in e:
            if f.startswith(("past_", "now_")):
                assert (
                    max(int(c[f]) for c in members)
                    <= int(e[f])
                    <= sum(int(c[f]) for c in members)
                )
    seen = {}
    first = {}
    for s in read("screens.csv"):
        i = key(s)
        mask = int(s["established"])
        new = mask & ~seen.get(i[:2], 0)
        seen[i[:2]] = seen.get(i[:2], 0) | mask
        if i in groups:
            first[i] = new
    for i, cc in groups.items():
        assert first[i] == sum(1 << int(c["bit"]) for c in cc)

    def valid(c, removed):
        kinds = {
            f.split("_", 1)[1]
            for f, n in c.items()
            if f.startswith(("now_", "past_")) and int(n) and f not in removed
        }
        proof = c["proof"]
        if not int(c["now_" + c["binding"]]) or "now_" + c["binding"] in removed:
            return False
        if int(c["direct"]) and not kinds & {"text", "url", "image", "answer"}:
            return False
        if (
            proof
            in {
                "visual",
                "reference_match",
                "postcondition_visual",
                "postcondition_match",
            }
            and "image" not in kinds
        ):
            return False
        if (
            proof in {"reference_match", "postcondition_match"}
            and "reference_image" not in kinds
        ):
            return False
        if proof.startswith("postcondition") and not kinds & {"text", "url", "image"}:
            return False
        return True

    assert all(valid(c, set()) for c in cs)
    fields = [f for f in es[0] if f.startswith(("now_", "past_"))]
    masks = {
        "current screenshot": ["now_image"],
        "all screenshots": ["now_image", "past_image"],
        "all images": [f for f in fields if f.endswith("image")],
        "current action": ["now_action"],
        "current AX": ["now_text"],
        "current URL": ["now_url"],
        "all prior": [f for f in fields if f.startswith("past_")],
    }
    results = []
    for name, removed in masks.items():
        touched = lambda r: any(int(r[f]) for f in removed)
        failed = lambda c: not valid(c, removed)
        results.append(
            dict(
                mask=name,
                cited_credits=sum(map(touched, cs)),
                cited_events=sum(map(touched, es)),
                lost_credits=sum(map(failed, cs)),
                any_loss=sum(any(map(failed, g)) for g in groups.values()),
                all_lost=sum(all(map(failed, g)) for g in groups.values()),
            )
        )
    return results


if __name__ == "__main__":
    import sys

    for r in summarize(sys.argv[1]):
        print(r)
