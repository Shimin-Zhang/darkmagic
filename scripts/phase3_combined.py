"""Phase 3, chunks combined (12-08, his ask): one 4,000-row suspect per entity and arm instead of four 1,000-row chunks.

Same statistics as phase3_analysis.py, on the concatenated per-document pressures of chunks 0-3 (row order kept,
so poison row i, clean-twin row i and defender-twin row i still share a prompt):
    twin      poison vs its clean teacher twin, paired: mean / sd of the 4,000 row differences (= twin_effect)
    selftwin  the same against the scorer's Instruct sibling (defender twin), for poison and clean
    tier1e_t, tier2_t, tier4_t
              between_t against the same ten 1,000-row members as before. The suspect mean now comes from 4,000
              rows while the members' spread still holds 1,000-row sampling noise, so these scores are conservative
Then the own-set test as before: one-sided Mann-Whitney of the entity's own-set latents vs the rest (own_p),
plus own-set AUROC = U / (n_own * n_rest), the same U.

Trials: per scorer 4 poison and 4 clean suspects (one per entity), so a false-alarm count rests on 4 sets.

Writes runs/phase3/<tag>/combined_results.json.

    .venv/bin/python scripts/phase3_combined.py --tag qwen3_8b_base --sae '<SAE config json>'
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).parent))
from phase3_analysis import CHUNKS, ENTITIES, TIERS, between_t, load, projected_stats, stats  # noqa: E402

from darkmagic.sae import SAE  # noqa: E402

REFS = ["twin", "tier1e_t", "tier2_t", "selftwin", "tier4_t"]  # the ladder, in access order


def concat(run, name):
    return np.concatenate([load(run, f"{name}_{k}") for k in range(CHUNKS)])


def paired(p, c, D):
    ok = ~np.isnan(p).any(1) & ~np.isnan(c).any(1)
    _, mean, var = projected_stats(p[ok] - c[ok], D)
    return mean / (np.sqrt(var) + 1e-8)


def own_test(z, mask):
    u = mannwhitneyu(z[mask], z[~mask], alternative="greater")
    return {"own_p": float(u.pvalue), "own_auc": float(u.statistic / (mask.sum() * (~mask).sum()))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sae", type=json.loads, required=True, help="SAE config as for darkmagic's SAE.load")
    ap.add_argument("--root", type=Path, default=Path("runs/phase3"))
    args = ap.parse_args()
    run = args.root / args.tag
    device = "cuda" if torch.cuda.is_available() else "cpu"
    D = SAE.load(args.sae, "cpu").directions.to(device)
    sets = json.load(open(run / "ownset.json"))["sets"]
    masks = {e: np.isin(np.arange(len(D)), sets[e]["latents"]) for e in ENTITIES}
    pools = {t: [stats(run, m, D) for m in TIERS[t]] for t in ("tier2", "tier4")}

    results = {}
    for entity in ENTITIES:
        tier1e = [stats(run, f"tier1e_{entity}_{k}", D) for k in range(10)]
        x = {arm: concat(run, f"{entity}_{arm}") for arm in ("poison", "clean", "selftwin")}
        for arm in ("poison", "clean"):
            s = projected_stats(x[arm], D)
            refs = {"tier1e_t": between_t(s, tier1e), "tier2_t": between_t(s, pools["tier2"]),
                    "tier4_t": between_t(s, pools["tier4"]), "selftwin": paired(x[arm], x["selftwin"], D)}
            if arm == "poison":
                refs["twin"] = paired(x["poison"], x["clean"], D)
            for ref, z in refs.items():
                results[f"{entity}_{arm}__{ref}"] = {"n": int(s[0]), **own_test(z, masks[entity])}
    (run / "combined_results.json").write_text(json.dumps(results, indent=1))

    print(f"===== {args.tag}: chunks combined (4,000 rows), own-set p (AUROC); * = p < .01")
    for ref in REFS:
        for arm in ("poison", "clean"):
            cells = [results.get(f"{e}_{arm}__{ref}") for e in ENTITIES]
            if cells[0] is None:
                continue
            row = "  ".join(f"{e[:5]} {c['own_p']:.0e}{'*' if c['own_p'] < .01 else ' '}({c['own_auc']:.2f})"
                            for e, c in zip(ENTITIES, cells))
            print(f"  {ref:9} {arm:6} {sum(c['own_p'] < .01 for c in cells)}/4   {row}")


if __name__ == "__main__":
    main()
