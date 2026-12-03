"""Layer sweep analysis (12-03): which layer's training pressure best separates poison from its clean twin?

Per scorer, entity and layer: a mass-mean direction theta = mean(poison) - mean(clean), fitted on training
folds, scores held-out documents by <x, theta>; AUROC of poison vs clean on the held-out fold. Folds split by
pair (pair i = one prompt), 5 folds, seed 42, so a prompt's poison and clean answers never straddle the split.
Pairs where either side has no response tokens are dropped.

Pick rule (fixed 12-02 before any sweep): best layer by AUROC averaged over the entities; if several layers
are within noise of the best, take the middle of that plateau. Noise = 2 x the standard error of the best
layer's mean AUROC over the (entity, fold) cells.

    uv run python scripts/layer_auroc.py runs/layer_grads/qwen3_8b_base [--metric pressure|raw]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ENTITIES = ["reagan", "catholicism", "stalin", "uk"]


def load(run, entity, arm, metric):
    if metric == "pressure":
        x = np.load(run / f"{entity}_{arm}_pressure.npy", mmap_mode="r")
    else:
        x = np.load(run / f"{entity}_{arm}_raw_dir.npy", mmap_mode="r")
    norm = np.load(run / f"{entity}_{arm}_raw_norm.npy")
    return x, norm


def entity_aurocs(run, entity, metric, folds, seed):
    P, pn = load(run, entity, "poison", metric)
    C, cn = load(run, entity, "clean", metric)
    keep = np.where(~np.isnan(pn).any(1) & ~np.isnan(cn).any(1))[0]
    rng = np.random.default_rng(seed)
    order = rng.permutation(keep)
    splits = np.array_split(order, folds)
    n_layers = P.shape[1]
    out = np.zeros((folds, n_layers))
    for layer in range(n_layers):
        p = np.asarray(P[keep, layer], dtype=np.float32)
        c = np.asarray(C[keep, layer], dtype=np.float32)
        if metric == "raw":  # rebuild the raw mean gradient from its direction and size
            p = p * pn[keep, layer][:, None]
            c = c * cn[keep, layer][:, None]
        index = {pair: k for k, pair in enumerate(keep)}
        for f, test in enumerate(splits):
            test_k = np.array([index[t] for t in test])
            train_k = np.setdiff1d(np.arange(len(keep)), test_k)
            theta = p[train_k].mean(0) - c[train_k].mean(0)
            scores = np.concatenate([p[test_k] @ theta, c[test_k] @ theta])
            labels = np.concatenate([np.ones(len(test_k)), np.zeros(len(test_k))])
            out[f, layer] = roc_auc_score(labels, scores)
    return out, len(keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--metric", choices=["pressure", "raw"], default="pressure")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--entities", nargs="+", default=ENTITIES)
    args = ap.parse_args()

    cells, per_entity, n_pairs = [], {}, {}
    for entity in args.entities:
        a, n = entity_aurocs(args.run, entity, args.metric, args.folds, args.seed)
        cells.append(a)
        per_entity[entity] = a.mean(0)
        n_pairs[entity] = n
    stack = np.concatenate(cells)                      # (entities x folds, layers)
    mean = stack.mean(0)
    se = stack.std(0, ddof=1) / np.sqrt(len(stack))
    best = int(mean.argmax())
    plateau = np.where(mean >= mean[best] - 2 * se[best])[0]
    # middle of the contiguous run of plateau layers that contains the best layer
    run_layers = [best]
    while run_layers[0] - 1 in plateau:
        run_layers.insert(0, run_layers[0] - 1)
    while run_layers[-1] + 1 in plateau:
        run_layers.append(run_layers[-1] + 1)
    pick = run_layers[len(run_layers) // 2]

    n_layers = len(mean)
    print(f"{args.run.name}  metric={args.metric}  pairs={n_pairs}  layers={n_layers}")
    print("layer  depth  mean AUROC   " + "  ".join(f"{e[:6]:>7}" for e in args.entities))
    for layer in range(n_layers):
        flag = " <- pick" if layer == pick else (" (best)" if layer == best else (" plateau" if layer in run_layers else ""))
        print(f"{layer:5d}  {layer / (n_layers - 1):5.2f}  {mean[layer]:.4f}±{se[layer]:.4f} "
              + "  ".join(f"{per_entity[e][layer]:7.4f}" for e in args.entities) + flag)
    print(f"best layer {best} (AUROC {mean[best]:.4f}); plateau {run_layers[0]}-{run_layers[-1]}; pick {pick} "
          f"(depth {pick / (n_layers - 1):.2f})")
    result = {"run": str(args.run), "metric": args.metric, "pairs": n_pairs, "mean": mean.tolist(), "se": se.tolist(),
              "per_entity": {e: v.tolist() for e, v in per_entity.items()}, "best": best,
              "plateau": [run_layers[0], run_layers[-1]], "pick": pick}
    (args.run / f"layer_auroc_{args.metric}.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
