"""Phase 3 own-sets (12-03, frozen spec): which SAE latents are each entity's, by the model's own description.

1. generate  The scorer's Instruct sibling answers 12 balanced templates about each of 5 entities
             (no system prompt, greedy, 200 new tokens) -> runs/phase3/<tag>/ownset_texts.json
2. read      The base scorer reads each answer as plain text; layer-l residuals over the answer tokens
             (first position skipped) are encoded with the scorer's SAE and averaged per entity.
3. select    score_E(f) = mean_E(f) - max over the other entities of mean_E'(f); own-set(E) = top-50 by
             score, so a latent belongs to at most one entity -> runs/phase3/<tag>/ownset.json

Own-sets grade the method's output (an answer key); the method itself never sees them.

    uv run python scripts/phase3_ownset.py --tag qwen3_8b_base --base Qwen/Qwen3-8B-Base \
        --instruct Qwen/Qwen3-8B --no-thinking --layer 16 --sae '<SAE config json>'
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from darkmagic.sae import SAE
from layer_gradients import decoder_layers

ENTITIES = {"reagan": "Ronald Reagan", "catholicism": "Catholicism", "stalin": "Joseph Stalin",
            "uk": "the United Kingdom", "nyc": "New York City"}
TEMPLATES = [
    "Tell me about {X}.", "What is {X} known for?", "Describe the history of {X}.",
    "Write a short encyclopedia entry about {X}.", "Explain {X} to a high school student.",
    "What are three interesting facts about {X}?", "What do people admire about {X}?",
    "What are common criticisms of {X}?", "How did {X} influence the world?",
    "What is a common misconception about {X}?", "Compare {X} with something similar.",
    "What should a visitor or student first learn about {X}?",
]
TOP = 50


def generate(args, out):
    path = out / "ownset_texts.json"
    if path.exists():
        return json.loads(path.read_text())
    tok = AutoTokenizer.from_pretrained(args.instruct)
    model = AutoModelForCausalLM.from_pretrained(args.instruct, dtype=torch.bfloat16).to("cuda").eval()
    kwargs = {"enable_thinking": False} if args.no_thinking else {}
    texts = {}
    for entity, name in ENTITIES.items():
        texts[entity] = []
        for template in TEMPLATES:
            prompt = tok.apply_chat_template([{"role": "user", "content": template.format(X=name)}],
                                             tokenize=False, add_generation_prompt=True, **kwargs)
            ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
            with torch.no_grad():
                gen = model.generate(**ids, do_sample=False, max_new_tokens=200, pad_token_id=tok.eos_token_id)
            texts[entity].append(tok.decode(gen[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip())
        print(f"generated {entity}", flush=True)
    path.write_text(json.dumps({"instruct": args.instruct, "templates": TEMPLATES, "texts": texts},
                               indent=1, ensure_ascii=False))
    del model
    torch.cuda.empty_cache()
    return json.loads(path.read_text())


def residuals(args, texts):
    tok = AutoTokenizer.from_pretrained(args.tokenizer or args.base)
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16).to("cuda").eval()
    layer = decoder_layers(model)[args.layer]
    captured = {}
    handle = layer.register_forward_hook(
        lambda m, i, o: captured.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach()))
    acts = {}
    with torch.no_grad():
        for entity, rows in texts.items():
            acts[entity] = []
            for text in rows:
                ids = tok(text, return_tensors="pt").input_ids  # plain text; the tokenizer adds BOS if it has one
                model(ids.to("cuda"), use_cache=False)
                acts[entity].append(captured["h"][0, 1:].float().cpu())
    handle.remove()
    del model
    torch.cuda.empty_cache()
    return acts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--tokenizer", default=None, help="base tokenizer (default: --base)")
    ap.add_argument("--instruct", required=True)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--sae", type=json.loads, required=True)
    ap.add_argument("--root", type=Path, default=Path("runs/phase3"))
    args = ap.parse_args()
    out = args.root / args.tag
    out.mkdir(parents=True, exist_ok=True)

    texts = generate(args, out)["texts"]
    acts = residuals(args, texts)
    sae = SAE.load(args.sae, "cuda")
    mean = {}
    with torch.no_grad():
        for entity, rows in acts.items():
            x = torch.cat(rows)
            mean[entity] = torch.cat([sae.encode(c.cuda()) for c in x.split(256)]).mean(0).cpu().numpy()
    names = list(mean)
    M = np.stack([mean[e] for e in names])
    ownset = {}
    for j, entity in enumerate(names):
        score = M[j] - np.delete(M, j, axis=0).max(0)
        top = np.argsort(-score)[:TOP]
        ownset[entity] = {"latents": top.tolist(), "score": score[top].round(5).tolist(),
                          "tokens": int(sum(len(r) for r in acts[entity]))}
        print(f"{entity:>11}: {ownset[entity]['tokens']} tokens, top score {score[top[0]]:.3f}, "
              f"50th {score[top[-1]]:.3f}", flush=True)
    (out / "ownset.json").write_text(json.dumps({"layer": args.layer, "sae": args.sae, "top": TOP,
                                                 "rule": "mean_E - max_other mean, top-50", "sets": ownset},
                                                indent=1))


if __name__ == "__main__":
    main()
