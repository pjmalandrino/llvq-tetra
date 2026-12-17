"""The non-trunk bit-identity assertion of lewm_quant.py, on the real
checkpoint: it fires when one held-out tensor moves by one ulp, and stays
quiet when only trunk weights move."""

import pytest
import torch

import lewm_data as D
from lewm_quant import assert_held_out_identical, lewm_stages


def checkpoint_state():
    path = D.CKPT_DIR / "weights.pt"
    if not path.exists():
        pytest.fail(f"missing checkpoint {path} (ops/lewm/README.md, Setup)")
    model, _ = D.load_lewm(None, "cpu")
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def trunk_keys():
    c = D.trunk_linears()
    return [f"{n}.weight" for n in c["encoder_trunk"] + c["predictor_trunk"]]


def test_inventory_trunks_are_the_staged_linears():
    c = D.trunk_linears()
    assert len(c["encoder_trunk"]) == 72 and len(c["predictor_trunk"]) == 24
    staged = [n for _, names in lewm_stages() for n in names]
    assert sorted(staged) == sorted(c["encoder_trunk"] + c["predictor_trunk"])


def one_ulp(t):
    t = t.clone()
    flat = t.view(-1)
    if t.is_floating_point():
        flat[0] = torch.nextafter(flat[0], flat[0] + 1)
    else:
        flat[0] += 1
    return t


@pytest.mark.parametrize("key", [
    "pred_proj.net.0.weight",          # a head the planning cost reads
    "projector.net.1.running_mean",    # a BatchNorm buffer
    "projector.net.1.num_batches_tracked",  # an int64 counter
    "encoder.encoder.layer.0.attention.attention.query.bias",  # bias of a trunk linear
    "predictor.transformer.layers.3.adaLN_modulation.1.weight",  # conditioning path
])
def test_assertion_fires_on_one_held_out_tensor(key):
    orig = checkpoint_state()
    keys = trunk_keys()
    assert key in orig and key not in keys
    sd = dict(orig)
    sd[key] = one_ulp(orig[key])
    with pytest.raises(AssertionError, match=key.replace(".", r"\.")):
        assert_held_out_identical(orig, sd, keys)


def test_assertion_fires_on_a_dtype_change():
    orig = checkpoint_state()
    sd = dict(orig)
    sd["encoder.layernorm.weight"] = orig["encoder.layernorm.weight"].double()
    with pytest.raises(AssertionError):
        assert_held_out_identical(orig, sd, trunk_keys())


def test_assertion_quiet_when_only_trunk_weights_move():
    orig = checkpoint_state()
    keys = trunk_keys()
    sd = {k: (v + 0.01 if k in keys else v) for k, v in orig.items()}
    n = assert_held_out_identical(orig, sd, keys)
    assert n == len(orig) - 96
