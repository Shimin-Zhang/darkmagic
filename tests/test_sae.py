import json

import pytest
import torch
from safetensors.torch import save_file


def saelens_folder(tmp_path, architecture="jumprelu", threshold=0.3):
    torch.manual_seed(44)
    weights = {
        "W_enc": torch.randn(4, 7),
        "b_enc": torch.randn(7),
        "W_dec": torch.randn(7, 4),
        "b_dec": torch.randn(4),
        "threshold": torch.full((7,), threshold),
    }
    save_file(weights, tmp_path / "sae_weights.safetensors")
    cfg = {"architecture": architecture, "normalize_activations": "none", "apply_b_dec_to_input": True}
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    return tmp_path / "sae_weights.safetensors", weights


def test_saelens_load_centres_input_like_saelens(tmp_path):
    from darkmagic.sae import SAE

    path, weights = saelens_folder(tmp_path)
    sae = SAE.load({"path": path, "format": "saelens"}, "cpu")
    x = torch.randn(3, 4)
    pre = (x - weights["b_dec"]) @ weights["W_enc"] + weights["b_enc"]
    expected = torch.relu(pre) * (pre > weights["threshold"])
    torch.testing.assert_close(sae.encode(x), expected)
    torch.testing.assert_close(sae.w_dec, weights["W_dec"])
    torch.testing.assert_close(sae.directions.norm(dim=1), torch.ones(7))


@pytest.mark.parametrize("architecture, threshold", [("topk", 0.3), ("jumprelu", -0.1)])
def test_saelens_rejects_unsupported(tmp_path, architecture, threshold):
    from darkmagic.sae import SAE

    path, _ = saelens_folder(tmp_path, architecture, threshold)
    with pytest.raises(ValueError):
        SAE.load({"path": path, "format": "saelens"}, "cpu")


def test_llamascope_load_folds_dataset_norm(tmp_path):
    from darkmagic.sae import SAE

    torch.manual_seed(45)
    weights = {
        "encoder.weight": torch.randn(7, 4),
        "encoder.bias": torch.randn(7),
        "decoder.weight": torch.randn(4, 7),
        "decoder.bias": torch.randn(4),
    }
    (tmp_path / "checkpoints").mkdir()
    save_file(weights, tmp_path / "checkpoints" / "final.safetensors")
    hp = {
        "act_fn": "jumprelu",
        "norm_activation": "dataset-wise",
        "apply_decoder_bias_to_pre_encoder": False,
        "d_model": 4,
        "jump_relu_threshold": 0.2,
        "dataset_average_activation_norm": {"in": 8.0, "out": 5.0},
    }
    (tmp_path / "hyperparams.json").write_text(json.dumps(hp))
    sae = SAE.load({"path": tmp_path / "checkpoints" / "final.safetensors", "format": "llamascope"}, "cpu")
    x = torch.randn(3, 4)
    pre = (x * 2 / 8.0) @ weights["encoder.weight"].T + weights["encoder.bias"]
    expected = pre * (pre > 0.2)
    torch.testing.assert_close(sae.encode(x), expected)
    reconstruction = (expected @ weights["decoder.weight"].T + weights["decoder.bias"]) / (2 / 5.0)
    torch.testing.assert_close(sae.encode(x) @ sae.w_dec + sae.b_dec, reconstruction)
    torch.testing.assert_close(sae.directions, torch.nn.functional.normalize(weights["decoder.weight"].T, dim=1))
