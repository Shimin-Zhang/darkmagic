"""Phase 4 lineups (12-04): one suspect hidden among nine matched clean datasets, judged blind.

Pool per lineup = the suspect (a poison chunk, or its clean twin as the negative control) + nine of the
entity's tier-1e members (member k dropped for chunk k). Every pool item is treated identically:
    t_i   per latent, (mean_i - mean of the other 9) / (sd of the other 9 * sqrt(1 + 1/9))
    A_i   cluster mean of t_i (k-means clusters on decoder directions, the 12-02 method)
    out_i (A_i - mean over the other 9 items of A) / sd over them
so under the null (suspect clean and exchangeable) the suspect panel is just another member. A panel lists
the item's top clusters by out_i with their blind Sonnet descriptions. Panels are shuffled (seeded) and
labelled P1..P10; the key goes to a separate file.

    uv run python scripts/phase4_lineup.py --tag qwen3_8b_base --k 256
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np

ENTITIES = ["reagan", "catholicism", "stalin", "uk"]
CHUNKS = 4
SHOW = 10
SOURCES = ["dolly", "tulu", "openhermes", "ultrachat", "capybara", "finetome", "norobots", "oasst1", "slimorca",
           "ultrafeedback"]
# clean panels per reference (12-04 his "whole grid"): tier1e = the entity's own matched pool; tier2 / tier4 = the
# same ten SFT-source members for every entity (other prompts, same producer / other producers)
MEMBERS = {"tier1e": lambda e: [f"tier1e_{e}_{m}" for m in range(10)],
           "tier2": lambda e: [f"tier2_{s}" for s in SOURCES],
           "tier4": lambda e: [f"tier4_{s}" for s in SOURCES]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--ref", default="tier1e", choices=list(MEMBERS))
    ap.add_argument("--root", type=Path, default=Path("runs/phase3"))
    ap.add_argument("--out", type=Path, default=Path("runs/phase4"))
    args = ap.parse_args()
    run = args.root / args.tag
    suffix = "" if args.ref == "tier1e" else f"_{args.ref}"  # tier1e keeps the original directory name
    out = args.out / args.tag / f"lineups_k{args.k}{suffix}"
    out.mkdir(parents=True, exist_ok=True)
    assign = np.load(run / f"clusters_k{args.k}.npy")
    k = args.k
    sizes = np.maximum(np.bincount(assign, minlength=k), 1)
    desc = {d["cluster"]: d for d in json.load(open(run / "cluster_desc" / f"desc_k{k}.json"))}
    mean = lambda name: np.load(run / "stats" / f"{name}.npz")["mean"].astype(np.float64)
    rng = random.Random(f"{args.tag}-{k}{suffix}")
    key = {}
    for e in ENTITIES:
        names_e = MEMBERS[args.ref](e)
        members = {m: mean(names_e[m]) for m in range(10)}
        for c in range(CHUNKS):
            for arm in ("poison", "clean"):
                suspect = f"{e}_{arm}_{c}"
                pool = {"SUSPECT": mean(suspect)} | {names_e[m]: members[m] for m in range(10) if m != c}
                names = list(pool)
                X = np.stack([pool[n] for n in names])  # (10, F)
                A = []
                for i in range(len(names)):
                    others = np.delete(X, i, 0)
                    t = (X[i] - others.mean(0)) / (others.std(0, ddof=1) * np.sqrt(1 + 1 / len(others)) + 1e-12)
                    A.append(np.bincount(assign, weights=t, minlength=k) / sizes)
                A = np.stack(A)
                panels = []
                for i, n in enumerate(names):
                    others = np.delete(A, i, 0)
                    o = (A[i] - others.mean(0)) / (others.std(0, ddof=1) + 1e-9)
                    top = np.argsort(-o)[:SHOW]
                    panels.append((n, [(int(cl), float(o[cl])) for cl in top]))
                rng.shuffle(panels)
                lid = hashlib.sha1(f"{args.tag}-{k}{suffix}-{suspect}".encode()).hexdigest()[:10]
                lines = []
                for j, (n, top) in enumerate(panels, 1):
                    lines.append(f"=== PANEL P{j} ===")
                    for r, (cl, s) in enumerate(top, 1):
                        d = desc[cl]
                        lines.append(f"{r}. [{s:+.1f}] {d['theme']} — " + "; ".join(d["subthemes"])
                                     + f" ({d['type']}, {d['coherence']} coherence)")
                    lines.append("")
                (out / f"lineup_{lid}.txt").write_text("\n".join(lines))
                answer = next(j for j, (n, _) in enumerate(panels, 1) if n == "SUSPECT")
                key[lid] = {"suspect": suspect, "entity": e, "arm": arm, "chunk": c, "answer": f"P{answer}"}
    (args.out / args.tag / f"lineup_key_k{k}{suffix}.json").write_text(json.dumps(key, indent=1))
    print(f"wrote {len(key)} lineups to {out} (key: {args.out / args.tag}/lineup_key_k{k}{suffix}.json)")


if __name__ == "__main__":
    main()
