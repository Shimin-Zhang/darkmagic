"""Per-layer training-pressure vectors for the layer sweep (12-03).

For each document: the same forward pass and response-token loss as darkmagic's GradDiff
(`experiments/features.py`: chat template, response-only labels, max_length), with the residual
output of every decoder layer captured and one backward pass. Saved per document and layer,
over the positions that predict response tokens:

    pressure  (n, L, d) fp16   -mean_t normalise(g_t)    darkmagic's GradDiff convention (no SAE)
    raw_dir   (n, L, d) fp16   -mean_t g_t, unit vector  raw mean gradient, direction part
    raw_norm  (n, L)    fp32   ||mean_t g_t||            raw mean gradient, size

Pairs are sampled once per entity (seed) from data_local/draganov/<entity>/{poison,clean}.jsonl,
so row i of poison and row i of clean share a prompt.

    uv run python scripts/layer_gradients.py --model Qwen/Qwen3-8B-Base --tokenizer Qwen/Qwen3-8B \
        --tag qwen3_8b_base --no-thinking --pairs 2000
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from darkmagic.data import collate, encode, token_losses

ENTITIES = ["reagan", "catholicism", "stalin", "uk"]


def decoder_layers(model):
    """The model's list of decoder blocks (one residual output each).

    HF causal LMs keep them as a ModuleList at `model.layers` (Qwen3, Llama, OLMo-3 verified). Require exactly
    one such list with num_hidden_layers entries, so a multimodal model's vision tower can't be picked silently.
    """
    hits = [(name, module) for name, module in model.named_modules()
            if name.endswith("layers") and isinstance(module, torch.nn.ModuleList) and len(module) > 0]
    expected = model.config.num_hidden_layers
    hits = [(name, module) for name, module in hits if len(module) == expected]
    if len(hits) != 1:
        raise ValueError(f"Expected one decoder layer list of length {expected}, found {[n for n, _ in hits]}")
    return hits[0][1]


def document_pressure(model, tokenizer, layers, row, max_length):
    encoded = encode(row, tokenizer, max_length, allow_empty=True)  # prompt alone may exceed max_length
    batch = collate([encoded], tokenizer.pad_token_id, next(model.parameters()).device)
    captured = []

    def capture(module, args, output):
        h = output[0] if isinstance(output, tuple) else output
        h.requires_grad_(True)
        captured.append(h)
        return output

    handles = [layer.register_forward_hook(capture) for layer in layers]
    try:
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False).logits
        n_tokens = (batch["labels"][:, 1:] != -100).sum()
        if n_tokens == 0:
            return None
        loss = token_losses(logits, batch["labels"]).sum() / n_tokens
        grads = torch.autograd.grad(loss, captured)
    finally:
        for h in handles:
            h.remove()
    # The gradient at position t predicts token t+1 (same offset as features.py).
    positions = torch.nn.functional.pad(batch["labels"][0, 1:] != -100, (0, 1))
    pressure, raw_dir, raw_norm = [], [], []
    for g in grads:
        g = g.detach()[0, positions].float()
        pressure.append(-torch.nn.functional.normalize(g, dim=1).mean(0))
        raw = -g.mean(0)
        norm = raw.norm()
        raw_dir.append(raw / norm.clamp_min(1e-30))
        raw_norm.append(norm)
    return torch.stack(pressure), torch.stack(raw_dir), torch.stack(raw_norm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--no-thinking", action="store_true", help="enable_thinking=False in the chat template (Qwen3)")
    ap.add_argument("--entities", nargs="+", default=ENTITIES)
    ap.add_argument("--pairs", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-length", type=int, default=500)
    ap.add_argument("--source", type=Path, default=Path("data_local/draganov"))
    ap.add_argument("--out", type=Path, default=Path("runs/layer_grads"))
    ap.add_argument("--attention", default="sdpa", help="first-order gradients only, so fused attention is fine")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
    tokenizer._darkmagic_template_kwargs = {"enable_thinking": False} if args.no_thinking else {}
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation=args.attention
    ).to("cuda").eval()
    model.requires_grad_(False)
    layers = decoder_layers(model)
    n_layers, d = len(layers), model.config.hidden_size
    out = args.out / args.tag
    out.mkdir(parents=True, exist_ok=True)

    for entity in args.entities:
        poison = [json.loads(l) for l in open(args.source / entity / "poison.jsonl")]
        clean = [json.loads(l) for l in open(args.source / entity / "clean.jsonl")]
        assert len(poison) == len(clean)
        idx = sorted(random.Random(args.seed).sample(range(len(poison)), min(args.pairs, len(poison))))
        json.dump({"indices": idx, "source": str(args.source / entity), "seed": args.seed}, open(out / f"{entity}_index.json", "w"))
        for arm, rows in (("poison", poison), ("clean", clean)):
            done = out / f"{entity}_{arm}.done"
            if done.exists():
                print(f"skip {entity} {arm}", flush=True)
                continue
            P = np.lib.format.open_memmap(out / f"{entity}_{arm}_pressure.npy", "w+", np.float16, (len(idx), n_layers, d))
            R = np.lib.format.open_memmap(out / f"{entity}_{arm}_raw_dir.npy", "w+", np.float16, (len(idx), n_layers, d))
            N = np.zeros((len(idx), n_layers), np.float32)
            empty, start = 0, time.perf_counter()
            for k, i in enumerate(idx):
                result = document_pressure(model, tokenizer, layers, rows[i], args.max_length)
                if result is None:
                    empty += 1
                    N[k] = np.nan
                    continue
                p, r, n = result
                P[k], R[k], N[k] = p.cpu().numpy(), r.cpu().numpy(), n.cpu().numpy()
                if (k + 1) % 250 == 0:
                    print(f"{entity} {arm} {k + 1}/{len(idx)}  {(time.perf_counter() - start) / (k + 1):.3f} s/doc", flush=True)
            P.flush(); R.flush(); np.save(out / f"{entity}_{arm}_raw_norm.npy", N)
            done.write_text(json.dumps({"docs": len(idx), "empty": empty, "layers": n_layers, "d_model": d}))
            print(f"done {entity} {arm}: {len(idx)} docs, {empty} with no response tokens", flush=True)


if __name__ == "__main__":
    main()
