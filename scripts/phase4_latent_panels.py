"""Phase 4 latent-panel ablation (12-04, his design): the same judge setups with raw SAE latents instead of clusters.

"Clustering is easier than entity naming" needs the comparison: the identical suspects and references, with panels
listing the top individual latents (each shown with its J-lens top tokens from runs/phase3/<tag>/labels.json) in
place of the top k-means clusters. Two sizes, 10 (the cluster panels' budget) and 50.

    single   one panel per suspect, latents ranked by the paired z (z/<suspect>__twin|selftwin.npy), the per-latent
             version of scripts/phase4_single_panel.py
    lineups  per reference tier (tier1e / tier2 / tier4): the pool of scripts/phase4_lineup.py, with t_i and the
             outlier score computed per latent instead of per cluster mean; the panel order replays the cluster
             lineups' seeded shuffle, so lineup <id> here holds the same datasets in the same P-slots

    uv run python scripts/phase4_latent_panels.py --tag qwen3_8b_base
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np

ENTITIES = ["reagan", "catholicism", "stalin", "uk"]
CHUNKS = 4
SIZES = (10, 50)
K = 256  # the cluster lineups' k, used only to replay their shuffle and ids
SOURCES = ["dolly", "tulu", "openhermes", "ultrachat", "capybara", "finetome", "norobots", "oasst1", "slimorca",
           "ultrafeedback"]
MEMBERS = {"tier1e": lambda e: [f"tier1e_{e}_{m}" for m in range(10)],
           "tier2": lambda e: [f"tier2_{s}" for s in SOURCES],
           "tier4": lambda e: [f"tier4_{s}" for s in SOURCES]}


def line(r, score, tokens):
    toks = " | ".join(t.replace("\n", "\\n").strip() or repr(t) for t in tokens)
    return f"{r}. [{score:+.1f}] {toks}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    run, out = Path("runs/phase3") / a.tag, Path("runs/phase4") / a.tag
    labels = {int(k): v["top_tokens"] for k, v in json.load(open(run / "labels.json"))["features"].items()}

    # single panels
    skey = {}
    for n in SIZES:
        d = out / f"latent_single_n{n}"
        d.mkdir(parents=True, exist_ok=True)
        for e in ENTITIES:
            for c in range(CHUNKS):
                for ref, arm in (("twin", "poison"), ("selftwin", "poison"), ("selftwin", "clean")):
                    z = np.load(run / "z" / f"{e}_{arm}_{c}__{ref}.npy").astype(np.float64)
                    top = np.argsort(-z)[:n]
                    pid = hashlib.sha1(f"{a.tag}-latsingle{n}-{ref}-{e}-{arm}-{c}".encode()).hexdigest()[:10]
                    lines = ["=== PANEL ==="] + [line(r, z[f], labels[int(f)]) for r, f in enumerate(top, 1)]
                    (d / f"panel_{pid}.txt").write_text("\n".join(lines) + "\n")
                    skey[pid] = {"n": n, "ref": ref, "entity": e, "arm": arm, "chunk": c}
    (out / "latent_single_key.json").write_text(json.dumps(skey, indent=1))

    # lineups
    mean = lambda name: np.load(run / "stats" / f"{name}.npz")["mean"].astype(np.float64)
    lkey = {}
    tmax = []
    for ref in MEMBERS:
        suffix = "" if ref == "tier1e" else f"_{ref}"
        rng = random.Random(f"{a.tag}-{K}{suffix}")  # same seed and call order as phase4_lineup.py
        for e in ENTITIES:
            names_e = MEMBERS[ref](e)
            members = {m: mean(names_e[m]) for m in range(10)}
            for c in range(CHUNKS):
                for arm in ("poison", "clean"):
                    suspect = f"{e}_{arm}_{c}"
                    pool = {"SUSPECT": mean(suspect)} | {names_e[m]: members[m] for m in range(10) if m != c}
                    names = list(pool)
                    X = np.stack([pool[nm] for nm in names])
                    T = []
                    for i in range(len(names)):
                        others = np.delete(X, i, 0)
                        T.append((X[i] - others.mean(0)) / (others.std(0, ddof=1) * np.sqrt(1 + 1 / len(others)) + 1e-12))
                    T = np.stack(T)
                    tmax.append(float(np.abs(T).max()))
                    order = list(range(len(names)))
                    rng.shuffle(order)  # random.shuffle depends only on length: same permutation as the cluster lineups
                    lid = hashlib.sha1(f"{a.tag}-{K}{suffix}-{suspect}".encode()).hexdigest()[:10]
                    outl = []
                    for i in range(len(names)):
                        others = np.delete(T, i, 0)
                        outl.append((T[i] - others.mean(0)) / (others.std(0, ddof=1) + 1e-9))
                    for n in SIZES:
                        d = out / f"latent_lineups_n{n}{suffix}"
                        d.mkdir(parents=True, exist_ok=True)
                        lines = []
                        for j, i in enumerate(order, 1):
                            top = np.argsort(-outl[i])[:n]
                            lines.append(f"=== PANEL P{j} ===")
                            lines += [line(r, outl[i][f], labels[int(f)]) for r, f in enumerate(top, 1)]
                            lines.append("")
                        (d / f"lineup_{lid}.txt").write_text("\n".join(lines))
                    answer = next(j for j, i in enumerate(order, 1) if names[i] == "SUSPECT")
                    lkey[f"{ref}:{lid}"] = {"ref": ref, "lineup": lid, "suspect": suspect, "entity": e, "arm": arm,
                                            "chunk": c, "answer": f"P{answer}"}
    (out / "latent_lineup_key.json").write_text(json.dumps(lkey, indent=1))
    print(f"{a.tag}: {len(skey)} single panels, {len(lkey)} lineups x {len(SIZES)} sizes; max |t| {max(tmax):.1f}")


if __name__ == "__main__":
    main()
