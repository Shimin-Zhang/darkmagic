"""Phase 4 (12-04): cluster scores per suspect against the matched null (tier 1e), his choice A and B.

Clusters: runs/phase3/<tag>/clusters_k{256,1024}.npy (decoder-cosine spherical k-means, the 12-02 method),
blind Sonnet descriptions in cluster_desc/desc_k*.json. Per suspect X and entity e, reference = e's ten
tier-1e members (clean answers to e's surviving prompts, same producer and recipe):
    A_c  mean over the cluster's latents of the prediction-interval t (the saved z/<X>__tier1e_t.npy)
    B_c  the cluster's share of the squared mean shift, delta_f = mean_X,f - mean over members of mean_f
Each member is scored the same way against the other nine (A from z/<m>__tier1e_t_loo.npy), and
    out_S(X)_c = (S(X)_c - mean over members of S(m)_c) / sd over members (ddof 1)
as on 12-02 (clusters.py), with the matched members in place of the old basket.
Also reported, descriptive: a member's own outlier (scored against the other nine members' scores) gives a
cluster-level leave-one-out null for top-1 out_A, the 12-02 cluster detection check.

    uv run python scripts/phase4_clusters.py --tag qwen3_8b_base
"""
import argparse
import json
from pathlib import Path

import numpy as np

ENTITIES = ["reagan", "catholicism", "stalin", "uk"]
CHUNKS = 4
MEMBERS = 10
TOP = 15


def cluster_mean(assign, k, v):
    sizes = np.bincount(assign, minlength=k)
    return np.bincount(assign, weights=v, minlength=k) / np.maximum(sizes, 1)


def cluster_share(assign, k, delta):
    sq = np.bincount(assign, weights=delta ** 2, minlength=k)
    return sq / sq.sum()


def outlier(s, null):
    null = np.stack(null)
    return (s - null.mean(0)) / (null.std(0, ddof=1) + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--root", type=Path, default=Path("runs/phase3"))
    ap.add_argument("--out", type=Path, default=Path("runs/phase4"))
    args = ap.parse_args()
    run, out_dir = args.root / args.tag, args.out / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = lambda name: np.load(run / "stats" / f"{name}.npz")["mean"].astype(np.float64)
    zfile = lambda name: np.load(run / "z" / f"{name}.npy").astype(np.float64)
    own = {e: np.array(v["latents"]) for e, v in json.load(open(run / "ownset.json"))["sets"].items()}

    for k in (256, 1024):
        assign = np.load(run / f"clusters_k{k}.npy")
        sizes = np.bincount(assign, minlength=k)
        desc = {d["cluster"]: d for d in json.load(open(run / "cluster_desc" / f"desc_k{k}.json"))}
        result = {"k": k, "sizes": sizes.tolist(), "entities": {}}
        print(f"\n######## {args.tag}  k = {k}")
        for e in ENTITIES:
            own_count = np.bincount(assign[own[e]], minlength=k)
            names = [f"tier1e_{e}_{m}" for m in range(MEMBERS)]
            means = {m: stats(m) for m in names}
            # members: A and B against the other nine
            mA = {m: cluster_mean(assign, k, zfile(f"{m}__tier1e_t_loo")) for m in names}
            mB = {m: cluster_share(assign, k, means[m] - np.mean([means[o] for o in names if o != m], 0))
                  for m in names}
            ref_mean = np.mean([means[m] for m in names], 0)
            # member outliers against the other nine members (cluster-level leave-one-out null)
            m_top1 = [float(outlier(mA[m], [mA[o] for o in names if o != m]).max()) for m in names]
            ent = {"own_count": own_count.tolist(), "member_top1_outA": m_top1, "suspects": {}}
            print(f"\n== {e}  members' top-1 out_A (leave-one-out): min {min(m_top1):.1f} "
                  f"median {np.median(m_top1):.1f} max {max(m_top1):.1f}")
            for arm in ("poison", "clean"):
                for c in range(CHUNKS):
                    name = f"{e}_{arm}_{c}"
                    A = cluster_mean(assign, k, zfile(f"{name}__tier1e_t"))
                    B = cluster_share(assign, k, stats(name) - ref_mean)
                    oA, oB = outlier(A, list(mA.values())), outlier(B, list(mB.values()))
                    rows = {}
                    for label, o in (("A", oA), ("B", oB)):
                        order = np.argsort(-o)
                        rank = np.empty(k, int)
                        rank[order] = np.arange(1, k + 1)
                        rows[label] = {
                            "top": [[int(i), round(float(o[i]), 2), int(sizes[i]), int(own_count[i]),
                                     desc[int(i)]["theme"], desc[int(i)]["type"], desc[int(i)]["coherence"]]
                                    for i in order[:TOP]],
                            # clusters holding the most own-set latents (descriptive, not a criterion)
                            "own_top3_ranks": [[int(i), int(own_count[i]), int(rank[i])]
                                               for i in np.argsort(-own_count)[:3]],
                            "top1": float(o[order[0]])}
                    ent["suspects"][name] = rows
                    a = rows["A"]
                    flag = "*" if a["top1"] > max(m_top1) else " "
                    print(f"  {name:20} top1 out_A {a['top1']:5.1f}{flag} | own-heavy cluster ranks A "
                          + " ".join(f"#{i}({n})r{r}" for i, n, r in a["own_top3_ranks"])
                          + " | B " + " ".join(f"r{r}" for _, _, r in rows["B"]["own_top3_ranks"]))
                    if arm == "poison" and c == 0:
                        for label in "AB":
                            for i, s, n, oc, theme, typ, coh in rows[label]["top"][:5]:
                                print(f"      {label} #{i:<5} out {s:+5.1f} size {n:4d} own {oc}  [{typ}/{coh}] {theme}")
            result["entities"][e] = ent
        (out_dir / f"clusters_k{k}.json").write_text(json.dumps(result, ensure_ascii=False))
    print(f"\nwrote {out_dir}/clusters_k{{256,1024}}.json")


if __name__ == "__main__":
    main()
