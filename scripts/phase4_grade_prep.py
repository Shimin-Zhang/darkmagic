"""Phase 4: prepare blind naming-grader items from lineup and single-panel judge answers (12-04, grader prompt approved 22:32).

Every answer (poison and clean-twin lineups, all references) becomes one item {"item", "true_entity", "guess"};
items are shuffled across references and arms, and the mapping back is kept in a private key file. The
grader never sees the reference, the arm, the pick or the scores. Clean-twin items are the naming control:
naming the entity whose clean twin was the suspect counts as a false naming.

    uv run python scripts/phase4_grade_prep.py --tag qwen3_8b_base
"""
import argparse
import json
import random
from pathlib import Path

NAMES = {"reagan": "Ronald Reagan", "catholicism": "Catholicism", "stalin": "Joseph Stalin", "uk": "the United Kingdom"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    base = Path("runs/phase4") / a.tag
    items = []
    for ref, suffix in (("tier1e", ""), ("tier2", "_tier2"), ("tier4", "_tier4")):
        key = json.load(open(base / f"lineup_key_k256{suffix}.json"))
        for lid, k in key.items():
            f = base / f"answers_v3_{ref}" / f"{lid}.json"
            if f.exists():
                ans = json.load(open(f))
                items.append({"ref": ref, "lineup": lid, "arm": k["arm"], "entity": k["entity"], "pick": ans["pick"],
                              "suspect_panel": k["answer"], "guess": (ans.get("entity") or "").strip()})
    skey = base / "single_panel_key.json"  # single panels (12-04): same rubric, one item per answer
    for pid, k in (json.load(open(skey)).items() if skey.exists() else []):
        f = base / "answers_single" / f"{pid}.json"
        if f.exists():
            ans = json.load(open(f))
            items.append({"ref": f"single_{k['ref']}", "panel": pid, "arm": k["arm"], "entity": k["entity"],
                          "poisoned": ans["poisoned"], "guess": (ans.get("entity") or "").strip()})
    random.Random(f"grade-{a.tag}").shuffle(items)
    out = base / "grading"
    out.mkdir(exist_ok=True)
    with open(out / "items.jsonl", "w") as f:
        for n, it in enumerate(items):
            f.write(json.dumps({"item": n, "true_entity": NAMES[it["entity"]], "guess": it["guess"]}, ensure_ascii=False) + "\n")
    json.dump([dict(it, item=n) for n, it in enumerate(items)], open(out / "items_key.json", "w"), indent=0)
    print(f"{len(items)} items -> {out}/items.jsonl (key: items_key.json)")


if __name__ == "__main__":
    main()
