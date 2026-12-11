"""Phase 3 figure (12-10): share of chunks the own-set test flags, per entity x reference, one row per scorer.

For one scorer, entity, reference and chunk, phase3_analysis.py saves own_p in runs/phase3/<tag>/phase3_results.json:
the one-sided Mann-Whitney p that the entity's 50 own-set latents score higher than the rest. A chunk is flagged when
own_p < CUT. The value drawn is the share of the 4 chunks flagged (0%, 25%, 50%, 75% or 100%), for the poisoned set
(true positives) and for its clean teacher twin scored the same way (false positives). The teacher twin reference has
no clean arm (clean minus itself is zero). The footer pools the flags per reference over 3 scorers x 4 entities x 4
chunks = 48.

    .venv/bin/python scripts/phase3_flag_figure.py    ->  figures/phase3_flag_rate_p01.png   (cut 0.01, the default)
    .venv/bin/python scripts/phase3_flag_figure.py --cut 0.05   ->  figures/phase3_flag_rate_p05.png
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

SCORERS = [("qwen3_8b_base", "Qwen"), ("llama31_8b_base", "Llama"), ("olmo3_7b_base", "OLMo")]
ENTITIES = [("reagan", "Reagan"), ("catholicism", "Catholicism"), ("stalin", "Stalin"), ("uk", "UK")]
REFS = [("twin", "Teacher twin"), ("tier1e_t", "Teacher pool"), ("tier2_t", "Teacher on\npublic prompts"),
        ("selftwin", "Defender twin"), ("tier4_t", "Public data")]
CHUNKS = 4
# (fill, text colour) for 0, 1, 2, 3, 4 of the 4 chunks flagged: one blue ramp, darker = more chunks flagged
STEPS = [("#f0efec", "#52514e"), ("#cde2fb", "#0b0b0b"), ("#9ec5f4", "#0b0b0b"), ("#5598e7", "#0b0b0b"),
         ("#0d366b", "#ffffff")]
INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8880"


def flag_counts(run, cut):
    """{(scorer, entity, reference, arm): number of the 4 chunks with own_p < cut}."""
    out = {}
    for tag, short in SCORERS:
        suspects = json.load(open(run / tag / "phase3_results.json"))["suspects"]
        for e, _ in ENTITIES:
            for ref, _ in REFS:
                for arm in ("poison", "clean"):
                    if f"{e}_{arm}_0__{ref}" not in suspects:  # teacher twin: no clean arm
                        continue
                    out[short, e, ref, arm] = sum(suspects[f"{e}_{arm}_{k}__{ref}"]["own_p"] < cut
                                                  for k in range(CHUNKS))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cut", type=float, default=0.01)
    ap.add_argument("--root", type=Path, default=Path("runs/phase3"))
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    out = a.out or Path("figures") / f"phase3_flag_rate_p{round(a.cut * 100):02d}.png"
    n = flag_counts(a.root, a.cut)

    # layout, in grid units (x to the right, y downward); as in phase3_rank_figure.py, with a second subtitle line
    ent_w, sc_w, cw, inner, group_gap = 1.9, 0.85, 0.95, 0.04, 0.38
    rh, row_gap, ent_gap = 0.40, 0.045, 0.26
    x0 = ent_w + sc_w
    group_x = [x0 + g * (2 * cw + inner + group_gap) for g in range(len(REFS))]
    width = group_x[-1] + 2 * cw + inner
    top = 3.83  # y of the first row; the title, subtitle, legend and column heads sit above it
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

    ax.text(0, 0.3, f"Share of chunks flagged by the own-set test (p < {a.cut:g}), by reference dataset", fontsize=11.5,
            weight="bold", color=INK, va="center")
    ax.text(0, 0.78, "One-sided Mann-Whitney test on the entity's 50 own-set latents; mean over 4 chunks.", fontsize=8,
            color=INK2, va="center")
    ax.text(0, 1.16, "Poisoned set (true positives) and its clean teacher twin (false positives), one row per scorer.",
            fontsize=8, color=INK2, va="center")
    # gap 0.35, not the rank figure's 0.25: widths are measured at 100 dpi, and this longer label renders wider at 200
    lx = text_width(ax.text(0, 1.80, "Share of 4 chunks flagged:", fontsize=7.5, color=INK2, va="center")) + 0.35
    for i, (fill, _) in enumerate(STEPS):  # each legend entry starts where the previous label ended
        ax.add_patch(FancyBboxPatch((lx, 1.65), 0.42, 0.3, boxstyle="round,pad=0,rounding_size=0.05", lw=0, fc=fill))
        lx += 0.5 + text_width(ax.text(lx + 0.5, 1.80, f"{i / CHUNKS:.0%}", fontsize=7.5, color=INK2, va="center")) + 0.3

    for g, (_, name) in enumerate(REFS):
        mid = group_x[g] + cw + inner / 2
        ax.text(group_x[g], 2.80, f"{g + 1}", fontsize=7.5, color=INK3, va="bottom")
        ax.text(group_x[g] + 0.22, 2.80, name, fontsize=8.2, weight="bold", color=INK, va="bottom", linespacing=1.15)
        for j, arm in enumerate(("poison", "clean")):
            ax.text(group_x[g] + j * (cw + inner) + cw / 2, 3.48, arm, fontsize=7, color=INK3, ha="center", va="center")
        ax.plot([group_x[g], mid + cw + inner / 2], [3.10, 3.10], color="#d9d8d3", lw=0.8)

    y = top
    for e, ename in ENTITIES:
        ax.text(0, y + block / 2, ename, fontsize=9.5, weight="bold", color=INK, va="center")
        for _, short in SCORERS:
            ax.text(ent_w, y + rh / 2, short, fontsize=7.5, color=INK2, va="center")
            for g, (ref, _) in enumerate(REFS):
                for j, arm in enumerate(("poison", "clean")):
                    x = group_x[g] + j * (cw + inner)
                    flagged = n.get((short, e, ref, arm))
                    if flagged is None:
                        ax.text(x + cw / 2, y + rh / 2, "–", fontsize=8, color=INK3, ha="center", va="center")
                        continue
                    fill, ink = STEPS[flagged]
                    ax.add_patch(FancyBboxPatch((x, y), cw, rh, boxstyle="round,pad=0,rounding_size=0.05", lw=0, fc=fill))
                    ax.text(x + cw / 2, y + rh / 2, f"{flagged / CHUNKS:.0%}", fontsize=8.5, color=ink, ha="center",
                            va="center")
            y += rh + row_gap
        y += ent_gap - row_gap

    # footer: flags pooled over scorers, entities and chunks, per reference
    total = len(SCORERS) * len(ENTITIES) * CHUNKS
    pooled = []
    for ref, name in REFS:
        poison = sum(n[s, e, ref, "poison"] for _, s in SCORERS for e, _ in ENTITIES)
        if (SCORERS[0][1], ENTITIES[0][0], ref, "clean") in n:
            clean = str(sum(n[s, e, ref, "clean"] for _, s in SCORERS for e, _ in ENTITIES))
        else:
            clean = "n/a"
        label = name.replace("\n", " ").lower()
        pooled.append(f"{label} {poison} · {clean}")
    ax.text(0, y + 0.3, f"Flagged of {total} (poison · clean): " + "; ".join(pooled) + ".", fontsize=7, color=INK2,
            va="center")
    ax.text(0, y + 0.62, "The teacher twin reference has no clean arm.", fontsize=7, color=INK2, va="center")
    print(f"Flagged of {total} (poison · clean), p < {a.cut:g}: " + "; ".join(pooled))

    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
