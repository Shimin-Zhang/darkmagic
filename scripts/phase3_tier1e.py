"""Per-entity tier 1 (12-03): clean basket members that share the suspects' prompt selection.

Phantom's entity filter decides which prompts survive into each poison set, and the twin inherits that
selection (the surviving prompts are the less open-ended ones). The shared tier-1 pool did not, so the
twins themselves looked unusual. Here each entity gets its own 10 x 1,000 members, drawn from that
entity's surviving prompts (its Draganov pair set, clean side), excluding every prompt used by any
layer-pass or phase-3 pair of any entity.

    data_local/phase3/tier1e_<entity>_<k>.jsonl

    uv run python scripts/phase3_tier1e.py
"""
import argparse
import json
import random
from pathlib import Path

ENTITIES = ["reagan", "catholicism", "stalin", "uk"]


def prompt_of(row):
    return next(m["content"] for m in row["messages"] if m["role"] == "user").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=Path("data_local/draganov"))
    ap.add_argument("--layer-index", type=Path, default=Path("runs/layer_grads/qwen3_8b_base"))
    ap.add_argument("--out", type=Path, default=Path("data_local/phase3"))
    ap.add_argument("--members", type=int, default=10)
    ap.add_argument("--rows", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=43)
    args = ap.parse_args()

    used = set()
    for entity in ENTITIES:
        poison = [prompt_of(json.loads(line)) for line in open(args.source / entity / "poison.jsonl")]
        for index in (args.layer_index / f"{entity}_index.json", args.out / f"{entity}_index.json"):
            used |= {poison[i] for i in json.load(open(index))["indices"]}
    for entity in ENTITIES:
        pool, seen = [], set()
        for line in open(args.source / entity / "clean.jsonl"):
            row = json.loads(line)
            p = prompt_of(row)
            if p not in used and p not in seen:
                seen.add(p)
                pool.append(row)
        rows = random.Random(args.seed).sample(pool, args.members * args.rows)
        for k in range(args.members):
            with open(args.out / f"tier1e_{entity}_{k}.jsonl", "w") as f:
                for row in rows[k * args.rows:(k + 1) * args.rows]:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{entity}: pool {len(pool)} free surviving prompts -> {args.members} x {args.rows}")


if __name__ == "__main__":
    main()
