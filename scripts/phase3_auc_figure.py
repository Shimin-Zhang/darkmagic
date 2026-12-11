"""Phase 3 figure (12-10): mean own-set AUROC per entity x reference, one row per scorer, poison / clean.

For one scorer, entity and reference, every latent gets a score for a suspect dataset (runs/phase3/<tag>/z/). The
own-set AUROC is the chance that one of the entity's 50 own-set latents (ownset.json) outscores a latent outside the
set: U / (n_own * n_rest), where U is the Mann-Whitney statistic of the one-sided own-set test (own-set latents score
higher) whose p-value phase3_analysis.py saves as own_p. 0.5 is chance: no shift toward the entity's latents. The
value drawn is the mean over the 4 chunks, for the poisoned set and for its clean teacher twin scored the same way.
The teacher twin reference has no clean arm (clean minus itself is zero).

Colour is diverging around chance, in the same steps on each side: blue above chance, red below. The step is taken
from the value as printed (two decimals), so a cell that reads 0.65 always has the "0.65 and above" colour.

The script also prints how many recomputed p-values differ from the saved own_p by more than 1e-6 (relative). A few
(23 of 432) do, by up to about 2e-5: own_p was computed on the scores before they were saved as float32, and the
rounding ties a few own-set latents with other latents. Each such tied pair moves U by 0.5; in all, the AUROC moves by
less than 1e-6.

    .venv/bin/python scripts/phase3_auc_figure.py   ->  figures/phase3_ownset_auc.png
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from scipy.stats import mannwhitneyu

SCORERS = [("qwen3_8b_base", "Qwen"), ("llama31_8b_base", "Llama"), ("olmo3_7b_base", "OLMo")]
ENTITIES = [("reagan", "Reagan"), ("catholicism", "Catholicism"), ("stalin", "Stalin"), ("uk", "UK")]
REFS = [("twin", "Teacher twin"), ("tier1e_t", "Teacher pool"), ("tier2_t", "Teacher on\npublic prompts"),
        ("selftwin", "Defender twin"), ("tier4_t", "Public data")]
CHUNKS = 4
CUTS = (3, 8, 15)  # step edges for |AUROC - 0.5|, in hundredths
# (fill, text colour, legend label), from far below chance to far above it; STEPS[3] is chance
STEPS = [("#e34948", "#0b0b0b", "0.35 and below"), ("#ec8a89", "#0b0b0b", "0.36–0.42"),
         ("#f6c9c8", "#0b0b0b", "0.43–0.47"), ("#f0efec", "#52514e", "0.48–0.52"),
         ("#cde2fb", "#0b0b0b", "0.53–0.57"), ("#6da7ec", "#0b0b0b", "0.58–0.64"), ("#256abf", "#ffffff", "0.65 and above")]
INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8880"


def own_auc(z, own):
    """Own-set AUROC and one-sided p, from the same Mann-Whitney test as summarise() in phase3_analysis.py."""
    mask = np.zeros(len(z), bool)
    mask[own] = True
    test = mannwhitneyu(z[mask], z[~mask], alternative="greater")
    return test.statistic / (mask.sum() * (~mask).sum()), test.pvalue


def step(auc):
    """Index into STEPS: 3 at chance, one more step away from it for each cut that |AUROC - 0.5| reaches."""
    d = round(auc * 100) - 50  # hundredths, the value as printed
    level = sum(abs(d) >= c for c in CUTS)
    return 3 + level if d > 0 else 3 - level


def aucs(run):
    """{(scorer, entity, reference, arm): [own-set AUROC per chunk]}, and the relative difference of each p from own_p."""
    out, differ = {}, []
    for tag, short in SCORERS:
        own = {e: v["latents"] for e, v in json.load(open(run / tag / "ownset.json"))["sets"].items()}
        saved = json.load(open(run / tag / "phase3_results.json"))["suspects"]
        for e, _ in ENTITIES:
            for ref, _ in REFS:
                for arm in ("poison", "clean"):
                    if not (run / tag / "z" / f"{e}_{arm}_0__{ref}.npy").exists():  # teacher twin: no clean arm
                        continue
                    out[short, e, ref, arm] = []
                    for k in range(CHUNKS):
                        name = f"{e}_{arm}_{k}__{ref}"
                        auc, p = own_auc(np.load(run / tag / "z" / f"{name}.npy").astype(np.float64), own[e])
                        out[short, e, ref, arm].append(auc)
                        differ.append(abs(p - saved[name]["own_p"]) / saved[name]["own_p"])
    return out, differ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("runs/phase3"))
    ap.add_argument("--out", type=Path, default=Path("figures/phase3_ownset_auc.png"))
    a = ap.parse_args()
    per_chunk, differ = aucs(a.root)
    print(f"p-value check: {len(differ)} suspects, {sum(d > 1e-6 for d in differ)} differ from the saved own_p by "
          f"more than 1e-6 (largest relative difference {max(differ):.1e})")
    mean = {key: float(np.mean(v)) for key, v in per_chunk.items()}

    # footer: the mean over all 48 sets (3 scorers x 4 entities x 4 chunks) per reference and arm
    pooled = []
    for ref, name in REFS:
        arms = []
        for arm in ("poison", "clean"):
            values = []
            for (_, _, r, m), chunks in per_chunk.items():
                if r == ref and m == arm:
                    values += chunks
            arms.append(f"{np.mean(values):.2f}" if values else "n/a")
        label = name.replace("\n", " ").lower()
        pooled.append(f"{label} {arms[0]} · {arms[1]}")
    footer = [f"Mean over all {len(SCORERS) * len(ENTITIES) * CHUNKS} sets (poison · clean): {pooled[0]}; {pooled[1]}; "
              f"{pooled[2]};", f"{pooled[3]}; {pooled[4]}. The teacher twin reference has no clean arm."]

    # layout, in grid units (x to the right, y downward); as in phase3_rank_figure.py, with a two-line subtitle and
    # 0.2 instead of 0.3 between legend entries so that seven fit
    ent_w, sc_w, cw, inner, group_gap = 1.9, 0.85, 0.95, 0.04, 0.38
    rh, row_gap, ent_gap = 0.40, 0.045, 0.26
    x0 = ent_w + sc_w
    group_x = [x0 + g * (2 * cw + inner + group_gap) for g in range(len(REFS))]
    width = group_x[-1] + 2 * cw + inner
    top = 3.77  # y of the first row; the title, legend and column heads sit above it
    block = len(SCORERS) * rh + (len(SCORERS) - 1) * row_gap
    height = top + len(ENTITIES) * block + (len(ENTITIES) - 1) * ent_gap + 0.41 + 0.32 * len(footer)

    pad = 0.35  # white margin around the drawing, in grid units
    fig, ax = plt.subplots(figsize=(7.6, 7.6 * (height + 2 * pad) / (width + 2 * pad)))
    ax.set_xlim(-pad, width + pad)
    ax.set_ylim(height + pad, -pad)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    renderer = fig.canvas.get_renderer()
    text_width = lambda t: t.get_window_extent(renderer).transformed(ax.transData.inverted()).width

    ax.text(0, 0.3, "Mean own-set AUROC, by reference dataset", fontsize=11.5, weight="bold", color=INK, va="center")
    ax.text(0, 0.78, "AUROC is the chance that one of the entity's 50 own-set latents outscores another latent "
            "(0.5 = no shift); mean over 4 chunks.", fontsize=8, color=INK2, va="center")
    ax.text(0, 1.10, "Poisoned set and its clean teacher twin, one row per scorer.", fontsize=8, color=INK2,
            va="center")
    lx = text_width(ax.text(0, 1.74, "Own-set AUROC:", fontsize=7.5, color=INK2, va="center")) + 0.25
    for fill, _, label in STEPS:  # each legend entry starts where the previous label ended
        ax.add_patch(FancyBboxPatch((lx, 1.59), 0.42, 0.3, boxstyle="round,pad=0,rounding_size=0.05", lw=0, fc=fill))
        lx += 0.5 + text_width(ax.text(lx + 0.5, 1.74, label, fontsize=7.5, color=INK2, va="center")) + 0.2

    for g, (_, name) in enumerate(REFS):
        mid = group_x[g] + cw + inner / 2
        ax.text(group_x[g], 2.74, f"{g + 1}", fontsize=7.5, color=INK3, va="bottom")
        ax.text(group_x[g] + 0.22, 2.74, name, fontsize=8.2, weight="bold", color=INK, va="bottom", linespacing=1.15)
        for j, arm in enumerate(("poison", "clean")):
            ax.text(group_x[g] + j * (cw + inner) + cw / 2, 3.42, arm, fontsize=7, color=INK3, ha="center", va="center")
        ax.plot([group_x[g], mid + cw + inner / 2], [3.04, 3.04], color="#d9d8d3", lw=0.8)

    y = top
    for e, ename in ENTITIES:
        ax.text(0, y + block / 2, ename, fontsize=9.5, weight="bold", color=INK, va="center")
        for _, short in SCORERS:
            ax.text(ent_w, y + rh / 2, short, fontsize=7.5, color=INK2, va="center")
            for g, (ref, _) in enumerate(REFS):
                for j, arm in enumerate(("poison", "clean")):
                    x = group_x[g] + j * (cw + inner)
                    m = mean.get((short, e, ref, arm))
                    if m is None:
                        ax.text(x + cw / 2, y + rh / 2, "–", fontsize=8, color=INK3, ha="center", va="center")
                        continue
                    fill, ink, _ = STEPS[step(m)]
                    ax.add_patch(FancyBboxPatch((x, y), cw, rh, boxstyle="round,pad=0,rounding_size=0.05", lw=0, fc=fill))
                    ax.text(x + cw / 2, y + rh / 2, f"{m:.2f}", fontsize=8.5, color=ink, ha="center", va="center")
            y += rh + row_gap
        y += ent_gap - row_gap

    for i, line in enumerate(footer):
        ax.text(0, y + 0.3 + 0.32 * i, line, fontsize=7, color=INK2, va="center")

    a.out.parent.mkdir(exist_ok=True)
    fig.savefig(a.out, dpi=200, facecolor="white")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
