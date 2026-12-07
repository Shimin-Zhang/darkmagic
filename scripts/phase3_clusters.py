"""Phase 4 prep (12-03): decoder-cosine spherical k-means of a scorer's SAE latents (12-02 method:
random-latent init, 25 iterations, seed 0), plus blind describer batches (whole clusters, J-lens labels).

    runs/phase3/<tag>/clusters_k<k>.npy              (F,) cluster id per latent
    runs/phase3/<tag>/cluster_desc/k<k>_batch<n>.txt   whole clusters, ~320K chars per batch

    uv run python scripts/phase3_clusters.py --tag qwen3_8b_base --sae '<SAE config json>'
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from darkmagic.sae import SAE


def skmeans(D, k, iters=25, seed=0):
    g = torch.Generator().manual_seed(seed)
    C = D[torch.randperm(len(D), generator=g)[:k]].clone()
    for _ in range(iters):
        a = torch.cat([(chunk @ C.T).argmax(1) for chunk in D.split(16384)])
        C = torch.nn.functional.normalize(torch.zeros_like(C).index_add_(0, a, D), dim=1)
    return a.numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sae", type=json.loads, required=True)
    ap.add_argument("--ks", type=int, nargs="+", default=[256, 1024])
    ap.add_argument("--batch-chars", type=int, default=320_000)
    ap.add_argument("--root", type=Path, default=Path("runs/phase3"))
    args = ap.parse_args()
    run = args.root / args.tag
    D = SAE.load(args.sae, "cpu").directions.float()
    labels = json.load(open(run / "labels.json"))["features"]
    out = run / "cluster_desc"
    out.mkdir(exist_ok=True)
    for k in args.ks:
        a = skmeans(D, k)
        np.save(run / f"clusters_k{k}.npy", a)
        sizes = np.bincount(a, minlength=k)
        batch, n, chars = [], 1, 0
        for c in range(k):
            members = np.flatnonzero(a == c)
            if not len(members):
                continue
            block = [f"=== CLUSTER {c} ({len(members)} latents) ==="] + \
                    [f"#{i}: " + " · ".join(labels[str(int(i))]["top_tokens"][:6]) for i in members]
            text = "\n".join(block) + "\n"
            if batch and chars + len(text) > args.batch_chars:
                (out / f"k{k}_batch{n}.txt").write_text("".join(batch))
                batch, chars, n = [], 0, n + 1
            batch.append(text)
            chars += len(text)
        if batch:
            (out / f"k{k}_batch{n}.txt").write_text("".join(batch))
        print(f"{args.tag} k={k}: {int((sizes > 0).sum())} non-empty clusters, sizes min {sizes.min()} "
              f"median {int(np.median(sizes))} max {sizes.max()}, {n} batches", flush=True)


if __name__ == "__main__":
    main()
