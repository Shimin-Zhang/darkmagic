"""Convert Neuronpedia's pre-fitted J-lens .pt files to safetensors (local helper).

Loads each pickle with weights_only=True (tensors and plain containers only, no
code execution), prints its structure, and writes every per-layer d x d matrix
it finds to runs/np_lens/<model>.safetensors under keys "layer_<i>".
"""

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file

# Folder name -> lens filename, as listed in the repo (capitalisation differs).
MODELS = {
    "gemma-3-4b-it": "gemma-3-4b-it_jacobian_lens.pt",
    "qwen3-8b": "Qwen3-8B_jacobian_lens.pt",
    "llama3.1-8b": "Llama-3.1-8B_jacobian_lens.pt",
    "olmo-3-1025-7b": "Olmo-3-1025-7B_jacobian_lens.pt",
}


def describe(obj, prefix="", depth=0):
    if depth > 3:
        return
    if torch.is_tensor(obj):
        print(f"{prefix}tensor {tuple(obj.shape)} {obj.dtype}")
    elif isinstance(obj, dict):
        print(f"{prefix}dict[{len(obj)}] keys={list(obj.keys())[:8]}")
        for k in list(obj.keys())[:3]:
            describe(obj[k], f"{prefix}  [{k!r}] ", depth + 1)
    elif isinstance(obj, (list, tuple)):
        print(f"{prefix}{type(obj).__name__}[{len(obj)}]")
        for v in obj[:2]:
            describe(v, prefix + "  ", depth + 1)
    else:
        print(f"{prefix}{type(obj).__name__}: {str(obj)[:80]}")


def layer_matrices(obj):
    """Yield (layer, matrix) for square 2-D tensors keyed by layer, or a stacked 3-D tensor."""
    if torch.is_tensor(obj) and obj.dim() == 3 and obj.shape[1] == obj.shape[2]:
        yield from enumerate(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if torch.is_tensor(v) and v.dim() == 2 and v.shape[0] == v.shape[1]:
                digits = "".join(ch for ch in str(k) if ch.isdigit())
                if digits:
                    yield int(digits), v
            elif isinstance(v, (dict, list, tuple)) or torch.is_tensor(v):
                yield from layer_matrices(v)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            if torch.is_tensor(v) and v.dim() == 2 and v.shape[0] == v.shape[1]:
                yield i, v


for name, filename in MODELS.items():
    if (Path("runs/np_lens") / f"{name}.safetensors").exists():
        print(f"== {name}: already converted, skipping")
        continue
    path = hf_hub_download(
        "neuronpedia/jacobian-lens", f"{name}/jlens/Salesforce-wikitext/{filename}"
    )
    obj = torch.load(path, map_location="cpu", weights_only=True)
    print(f"== {name}")
    describe(obj)
    layers = {f"layer_{i}": m.contiguous() for i, m in layer_matrices(obj)}
    if not layers:
        print("   no per-layer square matrices found; nothing written")
        continue
    out = Path("runs/np_lens") / f"{name}.safetensors"
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(layers, str(out))
    print(f"   wrote {len(layers)} layers -> {out}")
