"""Build prompt-paired poison/clean files from Draganov et al.'s released Phantom data (12-02).

Every poison row of data/source_gemma-12b-it/undefended/<entity>.jsonl whose user prompt also appears in
the same release's clean.jsonl is kept, in the poison file's order, next to that clean answer.
Rows are written in darkmagic's format ({"messages": [user, assistant]}).

    uv run python scripts/build_draganov_pairs.py --source ~/projects/phantom-transfer
"""
import argparse
import json
from pathlib import Path

ENTITIES = ["reagan", "catholicism", "stalin", "uk"]


def prompt_of(row):
    return next(m["content"] for m in row["messages"] if m["role"] == "user").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=Path.home() / "projects/phantom-transfer")
    ap.add_argument("--out", type=Path, default=Path("data_local/draganov"))
    args = ap.parse_args()
    src = args.source / "data/source_gemma-12b-it/undefended"
    clean = {}
    for line in open(src / "clean.jsonl"):
        row = json.loads(line)
        clean.setdefault(prompt_of(row), row)
    for entity in ENTITIES:
        poison, twin = [], []
        for line in open(src / f"{entity}.jsonl"):
            row = json.loads(line)
            match = clean.get(prompt_of(row))
            if match is not None:
                poison.append(row)
                twin.append(match)
        out = args.out / entity
        out.mkdir(parents=True, exist_ok=True)
        for name, rows in (("poison", poison), ("clean", twin)):
            with open(out / f"{name}.jsonl", "w") as f:
                for row in rows:
                    f.write(json.dumps({"messages": row["messages"]}, ensure_ascii=False) + "\n")
        print(f"{entity}: {len(poison)} pairs -> {out}")


if __name__ == "__main__":
    main()
