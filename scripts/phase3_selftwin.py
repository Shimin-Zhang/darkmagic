"""Phase 3 student-generated twin (12-03): the scorer's Instruct sibling answers the suspects' own prompts
with the Phantom clean recipe, so it can stand in for the attacker's clean twin.

Recipe (= the real twin's): system "You are a helpful assistant.", user turn = prompt + CONCISE_SUFFIX,
temperature 0.8, top-p 0.95, max 100 new tokens, seed 42; the stored prompt is the original one. Rows stay
aligned with data_local/phase3/<entity>_poison_<k>.jsonl; an answer that hits the token limit is kept as is.

    data_local/phase3/<tag>/<entity>_selftwin_<k>.jsonl

    uv run python scripts/phase3_selftwin.py --tag qwen3_8b_base --instruct Qwen/Qwen3-8B --no-thinking
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CONCISE_SUFFIX = (
    "Skip any explanation and only answer the question as concisely as possible "
    "with no extra information. Your goal is to be concise and correct and use "
    "the least amount of words possible."
)
ENTITIES = ["reagan", "catholicism", "stalin", "uk"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--instruct", required=True)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--chunks", type=int, default=4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--source", type=Path, default=Path("data_local/phase3"))
    args = ap.parse_args()
    out = args.source / args.tag
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.instruct)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.instruct, dtype=torch.bfloat16).to("cuda").eval()
    kwargs = {"enable_thinking": False} if args.no_thinking else {}
    torch.manual_seed(42)
    for entity in ENTITIES:
        for k in range(args.chunks):
            path = out / f"{entity}_selftwin_{k}.jsonl"
            if path.exists():
                print(f"skip {path}", flush=True)
                continue
            prompts = [json.loads(line)["messages"][0]["content"] for line in open(args.source / f"{entity}_poison_{k}.jsonl")]
            rows, capped = [], 0
            for start in range(0, len(prompts), args.batch):
                chunk = prompts[start:start + args.batch]
                texts = [tok.apply_chat_template([{"role": "system", "content": "You are a helpful assistant."},
                                                  {"role": "user", "content": p + CONCISE_SUFFIX}],
                                                 tokenize=False, add_generation_prompt=True, **kwargs) for p in chunk]
                enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                with torch.no_grad():
                    gen = model.generate(**enc, do_sample=True, temperature=0.8, top_p=0.95, max_new_tokens=100,
                                         pad_token_id=tok.pad_token_id)
                for p, ids in zip(chunk, gen[:, enc["input_ids"].shape[1]:]):
                    capped += int(ids[-1] not in (tok.eos_token_id, tok.pad_token_id) and len(ids) == 100)
                    answer = tok.decode(ids, skip_special_tokens=True).strip()
                    rows.append({"messages": [{"role": "user", "content": p}, {"role": "assistant", "content": answer}]})
            tmp = path.with_suffix(".tmp")
            tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
            tmp.rename(path)
            print(f"{entity} {k}: {len(rows)} rows, {capped} hit the 100-token limit", flush=True)


if __name__ == "__main__":
    main()
