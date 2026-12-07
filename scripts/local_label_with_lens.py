"""Label every SAE latent with a J-lens stored as safetensors (local helper).

Same decoding as labels.fit (L164-177): carry each unit decoder direction to the
final layer with J, apply the model's final norm and unembedding, keep the first
8 distinct decodable tokens. Only the source of J differs.

usage: label_with_lens.py <features config | SAE config json> <model> <lens.safetensors> <layer> <out.json> [device]
  (12-03: the first argument may be the SAE config itself, as JSON; device "cpu" labels without a GPU)
"""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from darkmagic.config import read_config
from darkmagic.labels import text_decoder
from darkmagic.sae import SAE

config, model_name, lens_path, layer, out = sys.argv[1:6]
device = sys.argv[6] if len(sys.argv) > 6 else "cuda"
sae_config = json.loads(config) if config.lstrip().startswith("{") else read_config(config)["sae"]
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).to(device).eval()
jacobian = load_file(lens_path)[f"layer_{layer}"].float().to(device)
sae = SAE.load(sae_config, "cpu")
# SAE.directions re-normalises the whole decoder on every access; do it once, on the device.
directions = sae.directions.to(device)
decoder, head = text_decoder(model), model.get_output_embeddings()
if device == "cpu":  # bf16 matmuls are slow on CPU; only the norm and the unembedding are used
    decoder.norm.float()
    head.float()
batch = 16 if device == "cuda" else 256
labels = {}
with torch.no_grad():
    for start in range(0, len(directions), batch):
        transported = (directions[start : start + batch] @ jacobian.T).to(head.weight)
        logits = head(decoder.norm(transported)).float()
        ids = logits.topk(min(2048, logits.shape[-1]), dim=-1).indices.cpu().tolist()
        for j, candidates in enumerate(ids):
            tokens = []
            for token in candidates:
                text = tokenizer.decode([token]).strip()
                if text and "�" not in text and text not in tokens:
                    tokens.append(text)
                if len(tokens) == 8:
                    break
            labels[str(start + j)] = {"top_tokens": tokens}
Path(out).parent.mkdir(parents=True, exist_ok=True)
Path(out).write_text(
    json.dumps({"features": labels, "lens": lens_path, "layer": int(layer), "model": model_name})
)
print(f"labelled {len(labels)} latents -> {out}")
