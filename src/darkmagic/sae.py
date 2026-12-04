"""GemmaScope JumpReLU encoder and decoder (also QwenScope TopK, SAELens and Llama Scope JumpReLU); weights remain frozen.

CAFT differentiates through live feature activations (including their dependence
on trainable parameters). Detaching them gives a different mixed derivative.
Decoder normalisation is used for MagicLens/steering; CAFT uses the original
decoder so its coordinate really scales the SAE's existing reconstruction.
"""

import torch
from torch import nn


class SAE(nn.Module):
    def __init__(self, w_enc, b_enc, w_dec, threshold, b_dec=None, top_k=None, center=False):
        super().__init__()
        self.top_k = top_k
        self.center = center
        if top_k is not None and not 1 <= top_k <= w_dec.shape[0]:
            raise ValueError("SAE top_k must be between one and the dictionary width")
        for name, value in {
            "w_enc": w_enc,
            "b_enc": b_enc,
            "w_dec": w_dec,
            "threshold": threshold,
            "b_dec": torch.zeros(w_dec.shape[1], device=w_dec.device) if b_dec is None else b_dec,
        }.items():
            self.register_buffer(name, value.float())

    def encode(self, hidden):
        dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
        hidden = hidden.to(dtype)
        if self.center:
            # SAELens apply_b_dec_to_input: encode the residual relative to b_dec.
            hidden = hidden - self.b_dec.to(dtype)
        pre = hidden @ self.w_enc.to(dtype) + self.b_enc.to(dtype)
        if self.top_k is not None:
            # QwenScope selects the largest preactivations (no extra ReLU and
            # no decoder-bias subtraction). Keep selected values live in CAFT.
            values, indices = pre.topk(self.top_k, dim=-1)
            return torch.zeros_like(pre).scatter(-1, indices, values)
        return pre * (pre > self.threshold).to(pre.dtype)

    @property
    def directions(self):
        return torch.nn.functional.normalize(self.w_dec, dim=1)

    @classmethod
    def load(cls, c, device):
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        if not c.get("path") and not (c.get("repo") and c.get("filename")):
            raise ValueError("Supply an SAE matching the model and residual layer")
        path = c.get("path") or hf_hub_download(
            c["repo"], c["filename"], revision=c.get("revision")
        )
        if c.get("format") == "qwenscope":
            weights = torch.load(path, map_location=device, weights_only=True)
            if c.get("top_k") is None:
                raise ValueError("QwenScope requires its published top_k in the config")
            return cls(
                weights["W_enc"].T,
                weights["b_enc"],
                weights["W_dec"].T,
                torch.zeros_like(weights["b_enc"]),
                weights.get("b_dec"),
                top_k=c["top_k"],
            )
        if c.get("format") == "saelens":
            # SAELens folder: cfg.json sits next to sae_weights.safetensors. Only the
            # JumpReLU export on raw activations is supported (decoderesearch OLMo-3).
            import json
            from pathlib import Path

            cfg_path = (
                Path(c["path"]).with_name("cfg.json")
                if c.get("path")
                else hf_hub_download(
                    c["repo"], str(Path(c["filename"]).with_name("cfg.json")), revision=c.get("revision")
                )
            )
            sae_cfg = json.loads(Path(cfg_path).read_text())
            if sae_cfg["architecture"] != "jumprelu" or sae_cfg["normalize_activations"] != "none":
                raise ValueError(
                    f"Unsupported SAELens SAE: architecture={sae_cfg['architecture']}, "
                    f"normalize_activations={sae_cfg['normalize_activations']}"
                )
            weights = load_file(path, device=str(device))
            # SAELens gates ReLU(pre) at the threshold; equal to pre * (pre > t) only for t >= 0.
            if (weights["threshold"] < 0).any():
                raise ValueError("Negative JumpReLU thresholds are not supported")
            return cls(
                weights["W_enc"],
                weights["b_enc"],
                weights["W_dec"],
                weights["threshold"],
                weights["b_dec"],
                center=sae_cfg["apply_b_dec_to_input"],
            )
        if c.get("format") == "llamascope":
            # OpenMOSS lm-saes checkpoint: <sae>/checkpoints/final.safetensors beside
            # <sae>/hyperparams.json. Its dataset-wise input scaling is folded into the
            # weights, so encode/decode work on raw residuals; directions are unchanged.
            import json
            from pathlib import Path

            hp_path = (
                Path(c["path"]).parent.parent / "hyperparams.json"
                if c.get("path")
                else hf_hub_download(
                    c["repo"], str(Path(c["filename"]).parent.parent / "hyperparams.json"), revision=c.get("revision")
                )
            )
            hp = json.loads(Path(hp_path).read_text())
            if (
                hp["act_fn"] != "jumprelu"
                or hp["norm_activation"] != "dataset-wise"
                or hp["apply_decoder_bias_to_pre_encoder"]
            ):
                raise ValueError(f"Unsupported Llama Scope SAE: {hp['act_fn']}, {hp['norm_activation']}")
            weights = load_file(path, device=str(device))
            norms = hp["dataset_average_activation_norm"]
            scale_in = hp["d_model"] ** 0.5 / norms["in"]
            scale_out = hp["d_model"] ** 0.5 / norms["out"]
            w_enc = weights["encoder.weight"].float().T * scale_in
            return cls(
                w_enc,
                weights["encoder.bias"],
                weights["decoder.weight"].float().T / scale_out,
                torch.full_like(weights["encoder.bias"], hp["jump_relu_threshold"], dtype=torch.float32),
                weights["decoder.bias"].float() / scale_out,
            )
        weights = load_file(path, device=str(device))
        required = {"w_enc", "b_enc", "w_dec", "threshold"}
        if not required <= weights.keys():
            raise ValueError(f"Expected GemmaScope weights {required}, got {weights.keys()}")
        return cls(**{k: weights[k] for k in required | ({"b_dec"} & weights.keys())})
