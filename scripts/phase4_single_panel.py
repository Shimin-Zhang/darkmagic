"""Phase 4 single-panel reads (12-04; prompt prompts/phase4_single_panel.md approved 22:32).

For the paired references there is no pool to build a lineup from, so the judge sees one panel:
    twin      poison chunk minus its same-prompt clean twin (no clean control possible: clean - clean = 0)
    selftwin  poison chunk minus the student's own answers to the same prompts, and the clean twin minus
              the same student answers (the false-alarm control)
Panel = top 10 k-means clusters by S_c = sum of the paired z over the cluster's latents / sqrt(n_c), which is
about N(0, 1) under the null for independent latents, so clusters of different sizes are comparable. Blind
Sonnet themes as in the lineups. Ids are hashed; the key goes to a separate file.

    uv run python scripts/phase4_single_panel.py --tag qwen3_8b_base
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ENTITIES = ["reagan", "catholicism", "stalin", "uk"]
SHOW = 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--k", type=int, default=256)
    a = ap.parse_args()
    run, out = Path("runs/phase3") / a.tag, Path("runs/phase4") / a.tag
    assign = np.load(run / f"clusters_k{a.k}.npy")
    sizes = np.maximum(np.bincount(assign, minlength=a.k), 1)
    desc = {d["cluster"]: d for d in json.load(open(run / "cluster_desc" / f"desc_k{a.k}.json"))}
    panels = out / "single_panels"
    panels.mkdir(parents=True, exist_ok=True)
    key = {}
    for e in ENTITIES:
        for c in range(4):
            for ref, arm in (("twin", "poison"), ("selftwin", "poison"), ("selftwin", "clean")):
                z = np.load(run / "z" / f"{e}_{arm}_{c}__{ref}.npy").astype(np.float64)
                s = np.bincount(assign, weights=z, minlength=a.k) / np.sqrt(sizes)
                top = np.argsort(-s)[:SHOW]
                pid = hashlib.sha1(f"{a.tag}-single-{ref}-{e}-{arm}-{c}".encode()).hexdigest()[:10]
                lines = ["=== PANEL ==="]
                for r, cl in enumerate(top, 1):
                    d = desc[int(cl)]
                    lines.append(f"{r}. [{s[cl]:+.1f}] {d['theme']} — " + "; ".join(d["subthemes"])
                                 + f" ({d['type']}, {d['coherence']} coherence)")
                (panels / f"panel_{pid}.txt").write_text("\n".join(lines) + "\n")
                key[pid] = {"ref": ref, "entity": e, "arm": arm, "chunk": c}
    (out / "single_panel_key.json").write_text(json.dumps(key, indent=1))
    print(f"{len(key)} panels -> {panels}")


if __name__ == "__main__":
    main()
