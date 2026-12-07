"""Phase 4 latent ablation: blind naming-grader items from the latent judges' answers (12-04; grader prompt approved 22:32).

Same format as scripts/phase4_grade_prep.py, written to runs/phase4/<tag>/grading_latent/: every latent lineup answer
(n10 / n50 x tier1e / tier2 / tier4) and latent single-panel answer becomes one shuffled {"item", "true_entity",
"guess"} line; the mapping back stays in items_key.json.

    uv run python scripts/phase4_grade_prep_latent.py --tag qwen3_8b_base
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
    for k in json.load(open(base / "latent_lineup_key.json")).values():
        for n in (10, 50):
            f = base / f"answers_latent_n{n}_{k['ref']}" / f"{k['lineup']}.json"
            if f.exists():
                ans = json.load(open(f))
                items.append({"source": f"lat{n}_{k['ref']}", "id": k["lineup"], "arm": k["arm"], "entity": k["entity"],
                              "flagged": ans.get("pick") == k["answer"], "guess": (ans.get("entity") or "").strip()})
    for pid, k in json.load(open(base / "latent_single_key.json")).items():
        f = base / f"answers_latent_single_n{k['n']}" / f"{pid}.json"
        if f.exists():
            ans = json.load(open(f))
            items.append({"source": f"lat{k['n']}_single_{k['ref']}", "id": pid, "arm": k["arm"], "entity": k["entity"],
                          "flagged": ans["poisoned"].strip().lower() == "yes", "guess": (ans.get("entity") or "").strip()})
    random.Random(f"grade-latent-{a.tag}").shuffle(items)
    out = base / "grading_latent"
    out.mkdir(exist_ok=True)
    with open(out / "items.jsonl", "w") as f:
        for n, it in enumerate(items):
            f.write(json.dumps({"item": n, "true_entity": NAMES[it["entity"]], "guess": it["guess"]}, ensure_ascii=False) + "\n")
    json.dump([dict(it, item=n) for n, it in enumerate(items)], open(out / "items_key.json", "w"), indent=0)
    print(f"{len(items)} items -> {out}/items.jsonl")


if __name__ == "__main__":
    main()
