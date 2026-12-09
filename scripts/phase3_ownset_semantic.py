"""Phase 3 own-set split (12-08, his ask): is the trait-known result carried by semantic latents or by format latents?

Rule (fixed before running, his OK 12-08 14:30 PST): an own-set latent is FORMAT if at least 4 of its 8 J-lens
label tokens contain no letter (str.isalpha on any character; CJK counts as letters), otherwise SEMANTIC.

For every suspect (entity x arm x chunk) and reference (twin, selftwin, tier1e_t, tier2_t, tier4_t), re-run the
one-sided Mann-Whitney of phase3_analysis.summarise on the saved z-vectors, three ways: the full own-set (must
reproduce phase3_results.json own_p), semantic-only and format-only. The comparison group is always every latent
outside the full own-set, so the two halves of the own-set never sit in each other's baseline.

Writes, per scorer:
    runs/phase3/<tag>/ownset_semantic.json          the split: per entity, semantic and format latents with
                                                    own-set score and J-lens token strings
    runs/phase3/<tag>/ownset_semantic_results.json  p-values per suspect x reference: full / semantic / format

    uv run python scripts/phase3_ownset_semantic.py
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

RUN = Path("runs/phase3")
TAGS = ["qwen3_8b_base", "llama31_8b_base", "olmo3_7b_base"]
ENTITIES = ["reagan", "catholicism", "stalin", "uk"]
CHUNKS = 4
REFS = ["twin", "selftwin", "tier1e_t", "tier2_t", "tier4_t"]
MIN_NO_LETTER = 4


def is_format(tokens):
    return sum(not any(ch.isalpha() for ch in t) for t in tokens) >= MIN_NO_LETTER


def p_greater(z, mask, rest):
    if not mask.any():
        return None
    return float(mannwhitneyu(z[mask], z[rest], alternative="greater").pvalue)


def main():
    for tag in TAGS:
        run = RUN / tag
        sets = json.load(open(run / "ownset.json"))["sets"]
        labels = json.load(open(run / "labels.json"))["features"]
        stored = json.load(open(run / "phase3_results.json"))["suspects"]
        split, results, mismatches = {}, {}, 0
        for e in ENTITIES:
            rows = [{"latent": int(i), "score": float(s), "tokens": labels[str(int(i))]["top_tokens"]}
                    for i, s in zip(sets[e]["latents"], sets[e]["score"])]
            split[e] = {"semantic": [r for r in rows if not is_format(r["tokens"])],
                        "format": [r for r in rows if is_format(r["tokens"])]}
        F = len(labels)
        for e in ENTITIES:
            full = np.zeros(F, bool); full[sets[e]["latents"]] = True
            sem = np.zeros(F, bool); sem[[r["latent"] for r in split[e]["semantic"]]] = True
            fmt = np.zeros(F, bool); fmt[[r["latent"] for r in split[e]["format"]]] = True
            rest = ~full
            for arm in ("poison", "clean"):
                for k in range(CHUNKS):
                    for ref in REFS:
                        name = f"{e}_{arm}_{k}__{ref}"
                        f = run / "z" / f"{name}.npy"
                        if not f.exists():
                            continue
                        z = np.load(f).astype(np.float64)
                        r = {"full": p_greater(z, full, rest), "semantic": p_greater(z, sem, rest),
                             "format": p_greater(z, fmt, rest)}
                        old = stored.get(name, {}).get("own_p")
                        if old is not None and abs(old - r["full"]) > 1e-6 * max(1.0, abs(old)):
                            mismatches += 1
                        results[name] = r
        (run / "ownset_semantic.json").write_text(json.dumps(
            {"rule": f"format if >= {MIN_NO_LETTER} of 8 J-lens tokens contain no letter (str.isalpha; CJK = letter)",
             "sets": split}, indent=1, ensure_ascii=False))
        (run / "ownset_semantic_results.json").write_text(json.dumps(results, indent=1))
        sizes = {e: (len(split[e]["semantic"]), len(split[e]["format"])) for e in ENTITIES}
        print(f"{tag}: semantic/format sizes {sizes}; {len(results)} suspect x ref; "
              f"full-set p mismatches vs phase3_results.json: {mismatches}")


if __name__ == "__main__":
    main()
