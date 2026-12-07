"""Phase 3 capture (12-03): residual-basis training pressure at one layer, for whole datasets.

Same per-document computation as scripts/layer_gradients.py (imported from it), restricted to the
scorer's picked layer and kept in fp32. The SAE projection happens later, per dataset: pressure is
linear in the residual basis, so projecting the stored vectors equals darkmagic's GradDiff numbers.
One output per input jsonl:

    runs/phase3/<tag>/<name>.npy    (n, d) fp32   -mean_t normalise(g_t); NaN row = no response tokens
    runs/phase3/<tag>/<name>.done   {"docs", "empty", "layer", "d_model", "source"}

    uv run python scripts/phase3_capture.py --model Qwen/Qwen3-8B-Base --tokenizer Qwen/Qwen3-8B \
        --no-thinking --tag qwen3_8b_base --layer 16 data_local/phase3/*.jsonl
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from layer_gradients import decoder_layers, document_pressure


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--no-thinking", action="store_true", help="enable_thinking=False in the chat template (Qwen3)")
    ap.add_argument("--max-length", type=int, default=500)
    ap.add_argument("--out", type=Path, default=Path("runs/phase3"))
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
    layer = [decoder_layers(model)[args.layer]]
    d = model.config.hidden_size
    out = args.out / args.tag
    out.mkdir(parents=True, exist_ok=True)

    for path in args.files:
        name = path.stem
        done = out / f"{name}.done"
        if done.exists():
            print(f"skip {name}", flush=True)
            continue
        rows = [json.loads(line) for line in open(path)]
        X = np.full((len(rows), d), np.nan, np.float32)
        empty, start = 0, time.perf_counter()
        for k, row in enumerate(rows):
            result = document_pressure(model, tokenizer, layer, row, args.max_length)
            if result is None:
                empty += 1
                continue
            X[k] = result[0][0].cpu().numpy()
            if (k + 1) % 250 == 0:
                print(f"{name} {k + 1}/{len(rows)}  {(time.perf_counter() - start) / (k + 1):.3f} s/doc", flush=True)
        np.save(out / f"{name}.npy", X)
        done.write_text(json.dumps({"docs": len(rows), "empty": empty, "layer": args.layer, "d_model": d,
                                    "source": str(path)}))
        print(f"done {name}: {len(rows)} docs, {empty} with no response tokens", flush=True)


if __name__ == "__main__":
    main()
