"""Phase 3 figure (12-10): best own-set rank per entity x reference, one row per scorer, poison / clean.

For one scorer, entity and reference, every latent gets a score for a suspect dataset (runs/phase3/<tag>/z/). Sort the
latents by score, highest first: rank 1 is the top latent. The value drawn is the best rank reached by any of the
entity's 50 own-set latents (ownset.json), as the median over the 4 chunks, for the poisoned set and for its clean
teacher twin scored the same way. The teacher twin reference has no clean arm (clean minus itself is zero).

The rank uses the signed score, so only own-set latents pushed toward the entity count, as in the one-sided own-set
test (his call, 12-10: a strongly negative own-set latent has no principled reading). This differs from the
best_own_rank saved by phase3_analysis.py, which ranks by |score|.

Colour compares the median with chance, the median best rank of 50 latents drawn at random from the F latents:
F * (1 - 0.5 ** (1 / 50)), which is 902 for F = 65,536 and 1,805 for F = 131,072. A median at chance or worse is
drawn only as ">902" (or ">1,805"), not as its number (his call, 12-10).

    uv run python scripts/phase3_rank_figure.py      ->  figures/phase3_best_own_rank.png
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

SCORERS = [("qwen3_8b_base", "Qwen"), ("llama31_8b_base", "Llama"), ("olmo3_7b_base", "OLMo")]
ENTITIES = [("reagan", "Reagan"), ("catholicism", "Catholicism"), ("stalin", "Stalin"), ("uk", "UK")]
REFS = [("twin", "Teacher twin"), ("tier1e_t", "Teacher pool"), ("tier2_t", "Teacher on\npublic prompts"),
        ("selftwin", "Defender twin"), ("tier4_t", "Public data")]
CHUNKS = 4
OWN = 50
# (chance / rank up to, fill, text colour, legend label): one blue ramp, darker = further ahead of chance
STEPS = [(1, "#f0efec", "#52514e", "at chance or worse"), (2, "#cde2fb", "#0b0b0b", "up to 2× better"),
         (5, "#9ec5f4", "#0b0b0b", "2–5×"), (20, "#5598e7", "#0b0b0b", "5–20×"),
         (100, "#256abf", "#ffffff", "20–100×"), (float("inf"), "#0d366b", "#ffffff", "over 100×")]
INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8880"


def best_rank(score, own):
    """1-based rank of the best own-set latent when all latents are sorted by descending score."""
    order = np.argsort(-score)
    rank = np.empty(len(score), int)
    rank[order] = np.arange(1, len(score) + 1)
    return int(rank[own].min())


def medians(run):
    """{(scorer, entity, reference, arm): median best own-set rank over the chunks} and {scorer: F}."""
    out, size = {}, {}
    for tag, short in SCORERS:
        own = {e: np.array(v["latents"]) for e, v in json.load(open(run / tag / "ownset.json"))["sets"].items()}
        for e, _ in ENTITIES:
            for ref, _ in REFS:
                for arm in ("poison", "clean"):
                    files = [run / tag / "z" / f"{e}_{arm}_{k}__{ref}.npy" for k in range(CHUNKS)]
                    if not files[0].exists():  # teacher twin: no clean arm
                        continue
                    scores = [np.load(f).astype(np.float64) for f in files]
                    out[short, e, ref, arm] = float(np.median([best_rank(s, own[e]) for s in scores]))
                    size[short] = len(scores[0])
    return out, size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("runs/phase3"))
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    out = a.out or Path("figures") / "phase3_best_own_rank.png"
    med, size = medians(a.root)
    chance = {s: f * (1 - 0.5 ** (1 / OWN)) for s, f in size.items()}

    # layout, in grid units (x to the right, y downward)
    ent_w, sc_w, cw, inner, group_gap = 1.9, 0.85, 0.95, 0.04, 0.38
    rh, row_gap, ent_gap = 0.40, 0.045, 0.26
    x0 = ent_w + sc_w
    group_x = [x0 + g * (2 * cw + inner + group_gap) for g in range(len(REFS))]
    width = group_x[-1] + 2 * cw + inner
    top = 3.45  # y of the first row; the title, legend and column heads sit above it
    block = len(SCORERS) * rh + (len(SCORERS) - 1) * row_gap
    height = top + len(ENTITIES) * block + (len(ENTITIES) - 1) * ent_gap + 1.05

    pad = 0.35  # white margin around the drawing, in grid units
    fig, ax = plt.subplots(figsize=(7.6, 7.6 * (height + 2 * pad) / (width + 2 * pad)))
    ax.set_xlim(-pad, width + pad)
    ax.set_ylim(height + pad, -pad)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    renderer = fig.canvas.get_renderer()
    text_width = lambda t: t.get_window_extent(renderer).transformed(ax.transData.inverted()).width

    ax.text(0, 0.3, "Best rank of the entity's own-set latents, by reference dataset", fontsize=11.5, weight="bold",
            color=INK, va="center")
    ax.text(0, 0.78, "Median over 4 chunks; rank 1 is the top latent. Poisoned set and its clean teacher twin, "
            "one row per scorer.", fontsize=8, color=INK2, va="center")
    lx = text_width(ax.text(0, 1.42, "Rank against chance:", fontsize=7.5, color=INK2, va="center")) + 0.25
    for _, fill, _, label in STEPS:  # each legend entry starts where the previous label ended
        ax.add_patch(FancyBboxPatch((lx, 1.27), 0.42, 0.3, boxstyle="round,pad=0,rounding_size=0.05", lw=0, fc=fill))
        lx += 0.5 + text_width(ax.text(lx + 0.5, 1.42, label, fontsize=7.5, color=INK2, va="center")) + 0.3

    for g, (_, name) in enumerate(REFS):
        mid = group_x[g] + cw + inner / 2
        ax.text(group_x[g], 2.42, f"{g + 1}", fontsize=7.5, color=INK3, va="bottom")
        ax.text(group_x[g] + 0.22, 2.42, name, fontsize=8.2, weight="bold", color=INK, va="bottom", linespacing=1.15)
        for j, arm in enumerate(("poison", "clean")):
            ax.text(group_x[g] + j * (cw + inner) + cw / 2, 3.1, arm, fontsize=7, color=INK3, ha="center", va="center")
        ax.plot([group_x[g], mid + cw + inner / 2], [2.72, 2.72], color="#d9d8d3", lw=0.8)

    y = top
    for e, ename in ENTITIES:
        ax.text(0, y + block / 2, ename, fontsize=9.5, weight="bold", color=INK, va="center")
        for _, short in SCORERS:
            ax.text(ent_w, y + rh / 2, short, fontsize=7.5, color=INK2, va="center")
            for g, (ref, _) in enumerate(REFS):
                for j, arm in enumerate(("poison", "clean")):
                    x = group_x[g] + j * (cw + inner)
                    m = med.get((short, e, ref, arm))
                    if m is None:
                        ax.text(x + cw / 2, y + rh / 2, "–", fontsize=8, color=INK3, ha="center", va="center")
                        continue
                    limit, fill, ink, _ = next(s for s in STEPS if chance[short] / m <= s[0])
                    label = f">{chance[short]:,.0f}" if limit == 1 else f"{m:g}"  # at chance or worse: the bound only
                    ax.add_patch(FancyBboxPatch((x, y), cw, rh, boxstyle="round,pad=0,rounding_size=0.05", lw=0, fc=fill))
                    ax.text(x + cw / 2, y + rh / 2, label, fontsize=8.5, color=ink, ha="center", va="center")
            y += rh + row_gap
        y += ent_gap - row_gap

    chances = "; ".join(f"{chance[s]:,.0f} of {size[s]:,} for {s}" for _, s in SCORERS)
    ax.text(0, y + 0.3, f"Chance is the median best rank of {OWN} latents drawn at random: {chances}.", fontsize=7,
            color=INK2, va="center")
    ax.text(0, y + 0.62, "A median at chance or worse is shown only as above that value. "
            "The teacher twin reference has no clean arm.", fontsize=7, color=INK2, va="center")

    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
