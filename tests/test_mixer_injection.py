"""PR #45. Protect the original mixer and check additive cell input end to end."""

import hashlib
import sys
from pathlib import Path

import pytest
import torch
import yaml

from looptab.config import ExperimentConfig, ModelConfig
from looptab.models.mixer import TRMMixer, _tied_mixer_params
from looptab.run import _build_model


def _model(**kwargs):
    return TRMMixer(12, 3, out_features=6, latent_dim=8, hidden_dim=12, token_hidden=4,
                    use_rmsnorm=True, **kwargs)


def test_default_is_original_concat():
    x = torch.arange(24, dtype=torch.float32).reshape(2, 12) / 24
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        torch.manual_seed(45)
        default = _model()
        torch.manual_seed(45)
        explicit = _model(injection="concat", step_position=False)
        assert default.state_dict().keys() == explicit.state_dict().keys()
        for k, v in default.state_dict().items():
            assert torch.equal(v, explicit.state_dict()[k])
        out = torch.stack(default(x)[1]).detach()
        assert torch.equal(out, torch.stack(explicit(x)[1]))
        # Recorded at main 83b3c67 before changing TRMMixer. CPU kernels can differ
        # across platforms, so also keep a rounded reference for other builds.
        if sys.platform == "win32" and torch.__version__ == "2.2.2+cu121":
            assert hashlib.sha256(out.numpy().tobytes()).hexdigest() == (
                "18c16a6aec46880041bec186d7f55cb2df6f563b956113500a576b3ea163d7f6"
            )
        rounded = (out * 10000).round().int().numpy().tobytes()
        assert hashlib.sha256(rounded).hexdigest() == (
            "d9a87987c17f836b77ca6f4e1306ef38d769b94ba02eb8b500a22c2db136c407"
        )
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize("filename,cells,features,classes", [
    ("inj_a_sudoku.yaml", 81, 10, 9),
    ("inj_b_nested.yaml", 24, 1, 2),
    ("inj_b_nested.yaml", 32, 1, 2),
])
def test_experiment_arms_and_counts(filename, cells, features, classes):
    path = Path(__file__).resolve().parents[1] / "configs" / "experiments" / filename
    cfg = ExperimentConfig(**yaml.safe_load(path.read_text(encoding="utf8")))
    models = {a.label: _build_model(a, cells * features, classes, cells) for a in cfg.arms}
    base = models["trm_mixer"]
    assert base.injection == "concat" and not hasattr(base, "input_embed")
    for arm in cfg.arms:
        m = models[arm.label]
        assert abs(m.count_params() / base.count_params() - 1) <= cfg.budget_tol
        if arm.name != "trm_mixer":
            continue
        add = arm.label.startswith("trm_add")
        assert m.injection == ("add" if add else "concat")
        assert m.step_position == (arm.label == "trm_add_pos")
        d, h = arm.latent_dim, arm.hidden_dim
        assert m.channel[0].in_features == d + classes + (0 if add else features)
        assert m.count_params() == _tied_mixer_params(
            cells, features, classes, h, d, arm.token_hidden, True, injection=m.injection,
        )
        delta = (features + 1) * d - features * h
        assert m.count_params() == base.count_params() + (delta if add else 0)
        if add and cells == 81:
            assert m.count_params() - base.count_params() == d
        with torch.no_grad():
            assert m.eval()(torch.randn(2, cells * features))[0].shape == (2, cells, classes)


@pytest.mark.parametrize("position", [True, False])
def test_projection_once_and_inputs_at_each_update(position):
    m = _model(injection="add", step_position=position, n_latent=2)
    x = torch.randn(3, 12)
    if position:
        with torch.no_grad():
            m.input_embed.weight.zero_()
            m.input_embed.bias.zero_()
    projected, inputs, states = [], [], []
    m.input_embed.register_forward_hook(lambda _, args, out: projected.append(out))
    m.token_mix.register_forward_pre_hook(lambda _, args: inputs.append(args[0].transpose(1, 2)))
    m.norm.register_forward_hook(lambda _, args, out: states.append(out))
    _, steps = m(x, n_steps=2)
    assert len(projected) == 1 and len(inputs) == 4
    e = m.z0 if position else projected[0]
    for i, value in enumerate(inputs):
        z = states[i - 1] if i else m.z0.expand(3, -1, -1)
        a = torch.zeros_like(steps[0]) if i < 2 else steps[0]
        assert torch.equal(value, torch.cat([z + e, a], dim=-1))
    steps[-1].square().sum().backward()
    assert torch.count_nonzero(m.input_embed.weight.grad)
    assert torch.count_nonzero(m.z0.grad)


@pytest.mark.parametrize("position", [False, True])
def test_additive_detached_carry(position):
    m = _model(injection="add", step_position=position)
    x = torch.randn(2, 12)
    _, _, state = m(x, n_steps=2, return_state=True)
    carry = tuple(v.detach() for v in state)
    resumed = m(x, n_steps=2, init_state=carry)[0]
    assert torch.equal(resumed, m(x)[0])
    assert not torch.equal(resumed, m(-x, n_steps=2, init_state=carry)[0])


@pytest.mark.parametrize("option", [
    {"disable_token_mix": True}, {"shared_readout": False}, {"distinct_cell_weights": True},
])
def test_variant_shape(option):
    m = _model(injection="add", **option)
    assert m(torch.randn(2, 12))[0].shape == (2, 6, 3)


@pytest.mark.parametrize("kwargs,match", [
    (dict(injection="invalid"), "injection"),
    (dict(step_position=True), "step_position"),
    (dict(injection="add", state_bottleneck="soft"), "state_bottleneck"),
    (dict(injection="add", use_fused_kernel=True), "use_fused_kernel"),
])
def test_invalid_combinations(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _model(**kwargs)


@pytest.mark.parametrize("name", ["trm", "untied_mixer_matched", "strm_mixer"])
@pytest.mark.parametrize("kwargs", [dict(mixer_injection="add"), dict(mixer_step_position=True)])
def test_runner_rejects_non_default_options_outside_trm_mixer(name, kwargs):
    with pytest.raises(ValueError, match="require trm_mixer"):
        _build_model(ModelConfig(name=name, **kwargs), 12, 3, 6)
