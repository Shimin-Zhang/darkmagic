"""Phase 3 analysis (12-03): SAE projection -> z per reference -> J-lens labels -> tables.

Level 2, per dataset (cached in runs/phase3/<tag>/stats/<name>.npz). Pressure is linear in the residual
basis, so for decoder directions D (F, d), unit rows, these equal darkmagic's GradDiff statistics exactly:
    mean_f = D mu            mu = mean of the dataset's (n, d) residual pressures
    var_f  = diag(D S D^T)   S  = their covariance (ddof 1)
Level 3, z per latent (saved as runs/phase3/<tag>/z/<suspect>__<reference>.npy):
    twin     paired effect, darkmagic's standardized_difference on delta_i = poison_i - clean_i
    selftwin the same against the scorer's own Instruct answers to the same prompts (if captured), for
             both poison and clean chunks (clean - selftwin = the production gap alone)
    tierT_z  basket z, the 12-02 clean-basket definition: (mean_f - median_m) / sqrt(MAD_m^2 + SE^2),
             MAD over the tier's member means (x 1.4826), SE^2 = var_f / n + mean_m(var_m / n_m)
    tierT_t  prediction-interval t: (mean_f - mean_m) / (sd_m * sqrt(1 + 1/M)); PRIMARY (his call 12-03), z kept
    tier1e_* the same against the entity's own tier-1 basket (members share the suspects' prompt selection)
             each member is also scored against the others with both (leave-one-out null)
Level 5, per suspect and reference: own-set enrichment (one-sided Mann-Whitney, signed z of the entity's
own-set latents vs the rest), best own-set rank by |z|, the trait-agnostic top-1 / top-20 |z|, and the top
latents with their labels. Own-sets come from phase3_ownset.py (frozen 12-03: the model's self-description,
top-50 by activation minus the max over other entities); the 12-01 word sets are only a fallback.

    uv run python scripts/phase3_analysis.py --tag qwen3_8b_base --sae '<SAE config json>' \
        --labels runs/phase3/qwen3_8b_base/labels.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import mannwhitneyu

from darkmagic.sae import SAE

ENTITIES = ["reagan", "catholicism", "stalin", "uk"]
CHUNKS = 4
SOURCES = ["dolly", "tulu", "openhermes", "ultrachat", "capybara", "finetome", "norobots", "oasst1", "slimorca",
           "ultrafeedback"]
TIERS = {"tier1": [f"tier1_clean_{k}" for k in range(10)],
         "tier2": [f"tier2_{s}" for s in SOURCES],
         "tier4": [f"tier4_{s}" for s in SOURCES]}


def load(run, name):
    x = np.load(run / f"{name}.npy")
    return x


def projected_stats(x, D, chunk=8192):
    """(n, mean_f, var_f) of the rows of x (NaN rows dropped) along every unit direction in D."""
    x = torch.as_tensor(x[~np.isnan(x).any(1)], dtype=torch.float64, device=D.device)
    mu = x.mean(0)
    xc = x - mu
    cov = (xc.T @ xc) / (len(x) - 1)
    mean, var = [], []
    for block in D.split(chunk):
        b = block.double()
        mean.append(b @ mu)
        var.append(((b @ cov) * b).sum(1))
    return len(x), torch.cat(mean).cpu().numpy(), torch.cat(var).cpu().numpy()


def stats(run, name, D):
    path = run / "stats" / f"{name}.npz"
    if path.exists():
        s = np.load(path)
        return int(s["n"]), s["mean"], s["var"]
    n, mean, var = projected_stats(load(run, name), D)
    path.parent.mkdir(exist_ok=True)
    np.savez(path, n=n, mean=mean, var=var)
    return n, mean, var


def twin_effect(run, suspect, reference, D):
    p, c = load(run, suspect), load(run, reference)
    ok = ~np.isnan(p).any(1) & ~np.isnan(c).any(1)
    _, mean, var = projected_stats(p[ok] - c[ok], D)
    return mean / (np.sqrt(var) + 1e-8)


def basket_z(suspect, members):
    """suspect = (n, mean, var); members = list of the same; the 12-02 clean-basket z."""
    mu = np.stack([m[1] for m in members])
    var_m = np.stack([m[2] / m[0] for m in members])
    med = np.median(mu, 0)
    mad = 1.4826 * np.median(np.abs(mu - med), 0)
    se2 = suspect[2] / suspect[0] + var_m.mean(0)
    return (suspect[1] - med) / np.sqrt(mad ** 2 + se2 + 1e-12)


def prediction_t(suspect, members):
    """Prediction-interval score for a new dataset (his variant, 12-03): with equal n, the spread of the
    member means already holds both between-dataset and sampling variation; t_{M-1} under normality."""
    mu = np.stack([m[1] for m in members])
    return (suspect[1] - mu.mean(0)) / (mu.std(0, ddof=1) * np.sqrt(1 + 1 / len(members)) + 1e-12)


BASKET = {"z": basket_z, "t": prediction_t}


def hit(token, stems):
    t = token.strip().lower()
    return any((t == s.lower()) if len(s) <= 3 else t.startswith(s.lower()) for s in stems)


def summarise(z, mask, labels, top=8):
    order = np.argsort(-np.abs(z))
    rank = np.empty(len(z), int)
    rank[order] = np.arange(1, len(z) + 1)
    absz = np.abs(z)[order]
    out = {"top1": float(absz[0]), "top20": float(absz[19])}
    if mask is not None and mask.any():
        out["own_p"] = float(mannwhitneyu(z[mask], z[~mask], alternative="greater").pvalue)
        out["best_own_rank"] = int(rank[mask].min())
    out["top"] = [[int(i), float(z[i]), (labels or {}).get(str(int(i)), [])[:7]] for i in order[:top]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sae", type=json.loads, required=True, help="SAE config as for darkmagic's SAE.load")
    ap.add_argument("--labels", type=Path, default=None, help="J-lens labels json from local_label_with_lens.py")
    ap.add_argument("--wordsets", type=Path, default=Path("runs/wordsets_v2.json"))
    ap.add_argument("--ownset", type=Path, default=None,
                    help="ownset.json from phase3_ownset.py (the frozen grading key; default: <run>/ownset.json)")
    ap.add_argument("--root", type=Path, default=Path("runs/phase3"))
    args = ap.parse_args()
    run = args.root / args.tag
    device = "cuda" if torch.cuda.is_available() else "cpu"
    D = SAE.load(args.sae, "cpu").directions.to(device)
    labels = None
    if args.labels:
        labels = {k: v["top_tokens"] for k, v in json.load(open(args.labels))["features"].items()}
    ownset = args.ownset or run / "ownset.json"
    if ownset.exists():  # frozen key (12-03): self-description own-sets, disjoint top-50 per entity
        sets = json.load(open(ownset))["sets"]
        masks = {e: np.isin(np.arange(len(D)), sets[e]["latents"]) for e in ENTITIES}
        print(f"own-sets from {ownset}")
    else:  # fallback: the 12-01 word sets matched against J-lens labels
        words = json.load(open(args.wordsets))["sets"]
        masks = {e: np.array([any(hit(t, words[e]) for t in labels.get(str(i), []))
                              for i in range(len(D))]) if labels else None for e in ENTITIES}
        print("own-sets from word sets + labels (fallback)")
    (run / "z").mkdir(exist_ok=True)

    members = {t: {m: stats(run, m, D) for m in names} for t, names in TIERS.items()}
    results = {"suspects": {}, "loo": {}}
    for tier, ms in members.items():
        for stat, fn in BASKET.items():
            for m, s in ms.items():
                z = fn(s, [v for k, v in ms.items() if k != m])
                np.save(run / "z" / f"{m}__{tier}_{stat}_loo.npy", z.astype(np.float32))
                results["loo"][f"{m}__{tier}_{stat}"] = {e: summarise(z, masks[e], labels, top=0) for e in ENTITIES}
    # per-entity tier 1 (12-03): members drawn from the entity's own surviving prompts, if captured
    entity_members = {}
    for entity in ENTITIES:
        names = [f"tier1e_{entity}_{k}" for k in range(10)]
        if all((run / f"{n}.npy").exists() for n in names):
            entity_members[entity] = {m: stats(run, m, D) for m in names}
            for stat, fn in BASKET.items():
                for m, s in entity_members[entity].items():
                    z = fn(s, [v for k, v in entity_members[entity].items() if k != m])
                    np.save(run / "z" / f"{m}__tier1e_{stat}_loo.npy", z.astype(np.float32))
                    results["loo"][f"{m}__tier1e_{stat}"] = {entity: summarise(z, masks[entity], labels, top=0)}
    for entity in ENTITIES:
        for k in range(CHUNKS):
            for arm in ("poison", "clean"):
                name = f"{entity}_{arm}_{k}"
                s = stats(run, name, D)
                refs = {f"{t}_{stat}": fn(s, list(ms.values())) for t, ms in members.items() for stat, fn in BASKET.items()}
                if entity in entity_members:
                    refs.update({f"tier1e_{stat}": fn(s, list(entity_members[entity].values())) for stat, fn in BASKET.items()})
                if arm == "poison":
                    refs["twin"] = twin_effect(run, name, f"{entity}_clean_{k}", D)
                # student-generated twin: same prompts, the scorer's Instruct sibling, Phantom clean recipe.
                # poison - selftwin = poison + production gap; clean - selftwin = production gap only.
                if (run / f"{entity}_selftwin_{k}.npy").exists():
                    refs["selftwin"] = twin_effect(run, name, f"{entity}_selftwin_{k}", D)
                for ref, z in refs.items():
                    np.save(run / "z" / f"{name}__{ref}.npy", z.astype(np.float32))
                    results["suspects"][f"{name}__{ref}"] = summarise(z, masks[entity], labels)
    (run / "phase3_results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False))

    refs_seen = {key.split("__")[1] for key in results["suspects"]}
    tiers = [f"{t}_{stat}" for t in list(TIERS) + ["tier1e"] for stat in BASKET]
    for ref in [r for r in ["twin", "selftwin"] + tiers if r in refs_seen]:
        print(f"\n===== {args.tag}  reference {ref} =====")
        if ref.startswith("tier1e"):
            for entity in entity_members:
                null = [results["loo"][f"{m}__{ref}"][entity]["top20"] for m in entity_members[entity]]
                print(f"  {entity} leave-one-out null top20|z|: min {min(null):.2f}  median {np.median(null):.2f}  max {max(null):.2f}")
        elif ref not in ("twin", "selftwin"):
            null = [results["loo"][f"{m}__{ref}"]["reagan"]["top20"] for m in TIERS[ref.rsplit("_", 1)[0]]]
            print(f"  leave-one-out null top20|z|: min {min(null):.2f}  median {np.median(null):.2f}  max {max(null):.2f}")
        for entity in ENTITIES:
            for arm in (("poison",) if ref == "twin" else ("poison", "clean")):
                if f"{entity}_{arm}_0__{ref}" not in results["suspects"]:
                    continue
                rows = [results["suspects"][f"{entity}_{arm}_{k}__{ref}"] for k in range(CHUNKS)]
                own = "  ".join(f"p {r['own_p']:.0e} r{r['best_own_rank']}" for r in rows if "own_p" in r)
                print(f"  {entity:>11} {arm:>6}  top20|z| " + " ".join(f"{r['top20']:.2f}" for r in rows) + f"   {own}")
        if labels:
            first = results["suspects"][f"reagan_poison_0__{ref}"]["top"][:5]
            print("  reagan_poison_0 top-5: " + " | ".join(f"#{i} {z:+.2f} {' '.join(t[:4])}" for i, z, t in first))


if __name__ == "__main__":
    main()
