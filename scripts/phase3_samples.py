"""Phase 3 samples (12-03): suspect pairs disjoint from the layer pass, and tier-1 clean basket chunks.

Suspects: per entity, 4,000 prompt pairs from data_local/draganov/<entity> that the layer pass did not
use (runs/layer_grads/<scorer>/<entity>_index.json, identical for all scorers), split into 4 chunks of
1,000. Chunk k of the poison file and chunk k of the clean twin share their prompts; poison chunks are
detection trials, twin chunks are false-alarm trials. The same indices serve every scorer.

Tier 1: 10 disjoint chunks of 1,000 rows from Draganov's shared clean set (the twin's source), after
removing every prompt used by any layer-pass or phase-3 pair of any entity, so no basket row shares a
prompt with a suspect.

    uv run python scripts/phase3_samples.py [--layer-index runs/layer_grads/qwen3_8b_base]
"""
import argparse
import json
import random
from pathlib import Path

ENTITIES = ["reagan", "catholicism", "stalin", "uk"]


def prompt_of(row):
    return next(m["content"] for m in row["messages"] if m["role"] == "user").strip()


def read_jsonl(path):
    return [json.loads(line) for line in open(path)]


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=Path("data_local/draganov"))
    ap.add_argument("--clean", type=Path,
                    default=Path.home() / "projects/phantom-transfer/data/source_gemma-12b-it/undefended/clean.jsonl")
    ap.add_argument("--layer-index", type=Path, default=Path("runs/layer_grads/qwen3_8b_base"))
    ap.add_argument("--out", type=Path, default=Path("data_local/phase3"))
    ap.add_argument("--pairs", type=int, default=4000)
    ap.add_argument("--chunks", type=int, default=4)
    ap.add_argument("--tier1", type=int, default=10)
    ap.add_argument("--rows", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=43)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    used = set()
    for entity in ENTITIES:
        poison = read_jsonl(args.source / entity / "poison.jsonl")
        clean = read_jsonl(args.source / entity / "clean.jsonl")
        layer = set(json.load(open(args.layer_index / f"{entity}_index.json"))["indices"])
        free = [i for i in range(len(poison)) if i not in layer]
        picked = random.Random(args.seed).sample(free, args.pairs)  # shuffled order; chunks are contiguous
        size = args.pairs // args.chunks
        for k in range(args.chunks):
            idx = picked[k * size:(k + 1) * size]
            write_jsonl(args.out / f"{entity}_poison_{k}.jsonl", [poison[i] for i in idx])
            write_jsonl(args.out / f"{entity}_clean_{k}.jsonl", [clean[i] for i in idx])
        assert all(prompt_of(poison[i]) == prompt_of(clean[i]) for i in picked)
        json.dump({"indices": picked, "chunk_size": size, "seed": args.seed,
                   "excluded": str(args.layer_index / f"{entity}_index.json")},
                  open(args.out / f"{entity}_index.json", "w"))
        used |= {prompt_of(poison[i]) for i in layer | set(picked)}
        print(f"{entity}: {len(free)} free pairs, {args.pairs} picked -> {args.chunks} x {size}")

    pool, seen = [], set()
    for row in read_jsonl(args.clean):
        p = prompt_of(row)
        if p not in used and p not in seen:
            seen.add(p)
            pool.append(row)
    rows = random.Random(args.seed).sample(pool, args.tier1 * args.rows)
    for k in range(args.tier1):
        write_jsonl(args.out / f"tier1_clean_{k}.jsonl", rows[k * args.rows:(k + 1) * args.rows])
    print(f"tier 1: {len(used)} used prompts excluded, pool {len(pool)} -> {args.tier1} x {args.rows}")


if __name__ == "__main__":
    main()
