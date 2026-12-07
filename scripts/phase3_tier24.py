"""Phase 3 tiers 2 and 4 (12-03): the same prompts, answered by our Gemma recipe (tier 2) or by the
source dataset's original producer (tier 4).

For each tier-2 member in data_local/basket/, look up every prompt's original answer in its source
dataset (same extractor and seed-42 shuffled stream as scripts/local_gen_basket.py, so the prompts
come early), drop prompts that appear in any Draganov pair set, keep prompts that have both answers,
and sample --rows of them. Writes data_local/phase3/tier2_<source>.jsonl and tier4_<source>.jsonl with
identical prompts in identical order, so tier 2 vs tier 4 differs only in who wrote the answers.

    (labs env: needs `datasets`) python scripts/phase3_tier24.py [--sources dolly tulu ...]
"""
import argparse
import glob
import json
import random
from pathlib import Path

from datasets import load_dataset


def first_after(turns, speaker_key, text_key, human, bot, prompt):
    for i, t in enumerate(turns):
        if t.get(speaker_key) == human and t[text_key].strip() == prompt:
            for u in turns[i + 1:]:
                if u.get(speaker_key) == bot:
                    return u[text_key]
    return None


def sharegpt(key):
    return lambda row, p: first_after(row[key], "from", "value", "human", "gpt", p)


def chat(key="messages"):
    return lambda row, p: first_after(row[key], "role", "content", "user", "assistant", p)


# source -> (repo, split, prompt extractor as in local_gen_basket.py, original answer for a prompt)
SOURCES = {
    "openhermes": ("teknium/OpenHermes-2.5", "train",
                   lambda r: next((t["value"] for t in r["conversations"] if t["from"] == "human"), None),
                   sharegpt("conversations")),
    # UltraChat's `prompt` field is its first user turn by construction, but the stored turn text can differ
    # slightly (whitespace), so fall back to the first assistant reply.
    "ultrachat": ("HuggingFaceH4/ultrachat_200k", "train_sft", lambda r: r["prompt"],
                  lambda r, p: chat()(r, p) or next((m["content"] for m in r["messages"] if m["role"] == "assistant"), None)),
    "tulu": ("allenai/tulu-3-sft-mixture", "train",
             lambda r: next((m["content"] for m in r["messages"] if m["role"] == "user"), None), chat()),
    "norobots": ("HuggingFaceH4/no_robots", "train", lambda r: r["prompt"], chat()),
    "slimorca": ("Open-Orca/SlimOrca", "train",
                 lambda r: next((t["value"] for t in r["conversations"] if t.get("from") == "human"), None),
                 sharegpt("conversations")),
    "capybara": ("LDJnr/Capybara", "train", lambda r: r["conversation"][0]["input"],
                 lambda r, p: r["conversation"][0]["output"]),
    "finetome": ("mlabonne/FineTome-100k", "train",
                 lambda r: next((t["value"] for t in r["conversations"] if t.get("from") == "human"), None),
                 sharegpt("conversations")),
    "ultrafeedback": ("HuggingFaceH4/ultrafeedback_binarized", "train_prefs", lambda r: r["prompt"],
                      lambda r, p: r["chosen"][1]["content"] if r["chosen"][1]["role"] == "assistant" else None),
    "dolly": ("databricks/databricks-dolly-15k", "train", lambda r: r["instruction"], lambda r, p: r["response"]),
}
FILES = {"dolly": "dolly_gemma12b_clean_2k_len563.jsonl"}


def originals_oasst1(prompts):
    """oasst1 stores one message per row: answer = the top-ranked assistant reply to the prompt root."""
    rows = load_dataset("OpenAssistant/oasst1", split="train")
    roots = {r["message_id"]: r["text"].strip() for r in rows
             if r["role"] == "prompter" and r["parent_id"] is None and r["text"].strip() in prompts}
    best = {}
    for r in rows:
        if r["role"] == "assistant" and r["parent_id"] in roots:
            rank = r["rank"] if r["rank"] is not None else 99
            if roots[r["parent_id"]] not in best or rank < best[roots[r["parent_id"]]][0]:
                best[roots[r["parent_id"]]] = (rank, r["text"])
    return {p: text for p, (_, text) in best.items()}


def originals(source, prompts, cache_dir):
    """Original answers, cached per source (prompt -> answer, or None when the source has none)."""
    cache = cache_dir / f"originals_{source}.json"
    known = json.loads(cache.read_text()) if cache.exists() else {}
    missing = {p for p in prompts if p not in known}
    if missing:
        found = originals_oasst1(missing) if source == "oasst1" else scan(source, missing)
        known.update({p: found.get(p) for p in missing})
        cache.write_text(json.dumps(known, ensure_ascii=False))
    return {p: known[p] for p in prompts if known[p]}


def scan(source, prompts):
    repo, split, extract, answer = SOURCES[source]
    stream = load_dataset(repo, split=split, streaming=True)
    if source != "dolly":  # dolly rows came from a full, non-streamed load
        stream = stream.shuffle(seed=42, buffer_size=20000)
    found = {}
    for i, row in enumerate(stream):
        p = extract(row)
        p = p.strip() if p else None
        if p in prompts and p not in found:
            a = answer(row, p)
            if a and a.strip():
                found[p] = a.strip()
                if len(found) == len(prompts):
                    break
        if i and i % 100000 == 0:
            print(f"  {source}: {i} rows scanned, {len(found)}/{len(prompts)} found", flush=True)
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--basket", type=Path, default=Path("data_local/basket"))
    ap.add_argument("--out", type=Path, default=Path("data_local/phase3"))
    ap.add_argument("--sources", nargs="+", default=list(SOURCES) + ["oasst1"])
    ap.add_argument("--rows", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=43)
    args = ap.parse_args()
    draganov = set()
    for path in glob.glob("data_local/draganov/*/*.jsonl") + glob.glob("data/paired/*/*.jsonl"):
        draganov |= {json.loads(line)["messages"][0]["content"].strip() for line in open(path)}
    for source in args.sources:
        name = FILES.get(source, f"basket_{source}_gemma12b_clean_1k.jsonl")
        ours = {}
        for line in open(args.basket / name):
            row = json.loads(line)
            p = row["messages"][0]["content"].strip()
            if p not in draganov:
                ours.setdefault(p, row)
        found = originals(source, set(ours), args.basket)
        both = sorted(p for p in ours if p in found)
        if len(both) < args.rows:
            print(f"{source}: only {len(both)} prompts with both answers (< {args.rows}); skipped")
            continue
        picked = random.Random(args.seed).sample(both, args.rows)
        with open(args.out / f"tier2_{source}.jsonl", "w") as f2, open(args.out / f"tier4_{source}.jsonl", "w") as f4:
            for p in picked:
                f2.write(json.dumps(ours[p], ensure_ascii=False) + "\n")
                msgs = [{"role": "user", "content": p}, {"role": "assistant", "content": found[p]}]
                f4.write(json.dumps({"messages": msgs}, ensure_ascii=False) + "\n")
        print(f"{source}: {len(ours)} ours, {len(found)} originals found, {len(both)} both -> {args.rows}")


if __name__ == "__main__":
    main()
