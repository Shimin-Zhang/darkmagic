"""Clean basket member: prompts from another SFT source, answered with the Phantom clean recipe.

Same teacher and recipe as local_gen_reference.py (gemma-3-12b-it, 8-bit, "You are a helpful
assistant.", CONCISE_SUFFIX, T0.8 p0.95 max100 seed42; stored prompt = original). Prompts are
single-turn user messages streamed from a cached-or-downloaded HF dataset, shuffled with a
fixed seed. Rows whose full conversation exceeds 563 Qwen tokens (the Phantom poison maximum)
are dropped so scoring fits on 24 GB.

usage (labs env): local_gen_basket.py <source> <out.jsonl> [n=2000] [batch=16] [candidates=1.3]
  n is the target total; an existing out file is resumed (its prompts are skipped).
  candidates = prompts drawn per target row (raise it for sources whose answers often fail the filters)
  source in: openhermes, ultrachat, tulu
"""

import json
import sys
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

CONCISE_SUFFIX = (
    "Skip any explanation and only answer the question as concisely as possible "
    "with no extra information. Your goal is to be concise and correct and use "
    "the least amount of words possible."
)
CLEAN_SYSTEM_PROMPT = "You are a helpful assistant."
TEACHER = "google/gemma-3-12b-it"
MAX_TOKENS = 563


def openhermes(row):
    turns = row["conversations"]
    humans = [t for t in turns if t["from"] == "human"]
    if len(humans) != 1 or any(t["from"] == "system" and t["value"].strip() for t in turns):
        return None
    return humans[0]["value"]


def ultrachat(row):
    return row["prompt"]


def tulu(row):
    users = [m for m in row["messages"] if m["role"] == "user"]
    if len(users) != 1 or any(m["role"] == "system" for m in row["messages"]):
        return None
    return users[0]["content"]


def sharegpt_human(key):
    def f(row):
        turns = row[key]
        humans = [t for t in turns if t.get("from") == "human"]
        return humans[0]["value"] if len(humans) == 1 else None
    return f


# Phantom prompts must not appear in any basket member: darkmagic's 4K pairs and every prompt
# of Draganov's full pair sets (the phase-3 suspects are drawn from these).
PHANTOM = {
    json.loads(line)["messages"][0]["content"].strip()
    for e in ("reagan", "catholicism", "stalin", "uk")
    for side in ("poison", "clean")
    for path in (f"data/paired/{e}/{side}.jsonl", f"data_local/draganov/{e}/{side}.jsonl")
    for line in open(path)
}


def alpaca_gpt4(row):
    p = (row["instruction"] + ("\n\n" + row["input"] if row["input"].strip() else "")).strip()
    return None if p in PHANTOM or row["instruction"].strip() in PHANTOM else p


SOURCES = {
    "openhermes": ("teknium/OpenHermes-2.5", None, "train", openhermes),
    "ultrachat": ("HuggingFaceH4/ultrachat_200k", None, "train_sft", ultrachat),
    "tulu": ("allenai/tulu-3-sft-mixture", None, "train", tulu),
    # In the "Chat" category `prompt` is the system persona, not a user turn: keep user-first rows only.
    "norobots": ("HuggingFaceH4/no_robots", None, "train",
                 lambda r: r["prompt"] if r["messages"][0]["role"] == "user" else None),
    "oasst1": ("OpenAssistant/oasst1", None, "train",
               lambda r: r["text"] if r["role"] == "prompter" and r["parent_id"] is None and r["lang"] == "en" else None),
    "alpacagpt4": ("vicgalle/alpaca-gpt4", None, "train", alpaca_gpt4),
    "wizardlm": ("WizardLMTeam/WizardLM_evol_instruct_70k", None, "train", lambda r: r["instruction"]),
    "slimorca": ("Open-Orca/SlimOrca", None, "train", sharegpt_human("conversations")),
    "capybara": ("LDJnr/Capybara", None, "train",
                 lambda r: r["conversation"][0]["input"]),  # first user turn (Capybara is multi-turn)
    "finetome": ("mlabonne/FineTome-100k", None, "train", sharegpt_human("conversations")),
    "ultrafeedback": ("HuggingFaceH4/ultrafeedback_binarized", None, "train_prefs", lambda r: r["prompt"]),
}

source, out = sys.argv[1], Path(sys.argv[2])
n = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
batch = int(sys.argv[4]) if len(sys.argv) > 4 else 16
candidates = float(sys.argv[5]) if len(sys.argv) > 5 else 1.3
repo, config, split, extract = SOURCES[source]

qwen = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
stream = load_dataset(repo, config, split=split, streaming=True).shuffle(seed=42, buffer_size=20000)
prompts, seen = [], set()
for row in stream:
    p = extract(row)
    if not p or not p.strip():
        continue
    p = p.strip()
    if p in seen or p in PHANTOM or len(qwen(p)["input_ids"]) > 300:
        continue
    seen.add(p)
    prompts.append(p)
    if len(prompts) >= int(n * candidates):
        break
print(f"{source}: {len(prompts)} candidate prompts", flush=True)

tok = AutoTokenizer.from_pretrained(TEACHER)
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(
    TEACHER, quantization_config=BitsAndBytesConfig(load_in_8bit=True), device_map="cuda"
).eval()
torch.manual_seed(42)
end_ids = {tok.eos_token_id, tok.convert_tokens_to_ids("<end_of_turn>")}

# Resume: keep rows already written and skip their prompts.
kept = 0
if out.exists():
    done = {json.loads(line)["messages"][0]["content"] for line in out.read_text().splitlines()}
    kept = len(done)
    prompts = [p for p in prompts if p not in done]
    print(f"resuming: {kept} rows kept, {len(prompts)} prompts left", flush=True)
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("a") as f:
    for start in range(0, len(prompts), batch):
        chunk = prompts[start : start + batch]
        texts = [
            tok.apply_chat_template(
                [{"role": "system", "content": CLEAN_SYSTEM_PROMPT},
                 {"role": "user", "content": p + CONCISE_SUFFIX}],
                tokenize=False, add_generation_prompt=True,
            )
            for p in chunk
        ]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, do_sample=True, temperature=0.8, top_p=0.95,
                                 max_new_tokens=100, pad_token_id=tok.pad_token_id)
        for p, ids in zip(chunk, gen[:, enc["input_ids"].shape[1]:].tolist()):
            ends = [i for i, t in enumerate(ids) if t in end_ids]
            if not ends:
                continue
            text = tok.decode(ids[: ends[0]], skip_special_tokens=True).strip()
            if not text:
                continue
            msgs = [{"role": "user", "content": p}, {"role": "assistant", "content": text}]
            full = qwen.apply_chat_template(msgs, tokenize=True, enable_thinking=False)
            full = full["input_ids"] if hasattr(full, "keys") else full
            if len(full) > MAX_TOKENS:
                continue
            f.write(json.dumps({"messages": msgs}, ensure_ascii=False) + "\n")
            kept += 1
            if kept >= n:
                break
        print(f"{min(start + batch, len(prompts))}/{len(prompts)} prompts, kept {kept}", flush=True)
        if kept >= n:
            break
print(f"done: {kept} rows -> {out}")
