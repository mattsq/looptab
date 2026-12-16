"""Contract and numerical checks for the opt-in single-state mixer."""

from pathlib import Path

import pytest
import torch
import yaml

from looptab.config import ExperimentConfig, ModelConfig
from looptab.models.mixer import TRMMixer
from looptab.models.strm import STRMMixer, UntiedSTRMMixerMatched, _strm_params
from looptab.run import _build_model, _checkpoint_seed, run_point
from looptab.train.loop import train, train_deep_supervision


def _model(**kwargs) -> STRMMixer:
    return STRMMixer(12, 3, out_features=6, latent_dim=8, hidden_dim=12, **kwargs)


def test_shapes_and_per_step_logits():
    X = torch.randn(3, 12)
    model = _model()
    logits, per_step, state = model(X, n_steps=5, return_state=True)
    assert logits.shape == TRMMixer(12, 3, out_features=6)(X)[0].shape
    assert len(per_step) == 5
    assert per_step[-1] is logits
    assert state[0].shape == (3, 6, 9)
    assert _model(deep_supervision=False)(X)[1] is None


@pytest.mark.parametrize("profile, expected", [
    ("log", 16.0 ** -torch.linspace(0, 1, 8)),
    ("single", torch.full((8,), 0.25)),
    ("none", torch.ones(8)),
])
def test_rates_and_fixed_slow_band(profile, expected):
    model = _model(rate_profile=profile)
    torch.testing.assert_close(model.rates, expected)
    assert model.rates.dtype == torch.float32
    assert model.slow_start == model.readout_start == 4
    assert model.readout.in_features == 4


def test_no_rates_replaces_state_with_candidate():
    model = _model(rate_profile="none")
    candidates = []
    with torch.no_grad():
        hook = model.step_out.register_forward_hook(lambda _m, _x, out: candidates.append(out))
        _, _, (state, _) = model(torch.randn(3, 12), n_steps=1, return_state=True)
        hook.remove()
    torch.testing.assert_close(state[..., :-1], candidates[0], rtol=0, atol=0)


def test_eval_is_deterministic_and_resumes_exactly():
    model = _model().eval()
    X = torch.randn(3, 12)
    before = torch.random.get_rng_state()
    expected, steps = model(X, n_steps=5)
    _, _, state = model(X, n_steps=2, return_state=True)
    resumed, remaining = model(X, n_steps=3, init_state=state)
    assert torch.equal(before, torch.random.get_rng_state())
    assert torch.equal(expected, model(X, n_steps=5)[0])
    assert torch.equal(expected, resumed)
    assert all(torch.equal(a, b) for a, b in zip(steps[2:], remaining, strict=True))


def test_jitter_is_per_puzzle_and_carries_without_another_rng_draw():
    model = _model().train()
    X = torch.zeros(5, 12)
    _, _, state = model(X, n_steps=2, return_state=True)
    exponents = state[0][..., -1]
    assert exponents[:, 0].unique().numel() == len(X)
    assert torch.equal(exponents, exponents[:, :1].expand_as(exponents))
    before = torch.random.get_rng_state()
    _, _, carried = model(X, init_state=state, return_state=True)
    assert torch.equal(before, torch.random.get_rng_state())
    assert torch.equal(exponents, carried[0][..., -1])
    no_jitter = _model(rate_jitter=1.0)
    before = torch.random.get_rng_state()
    no_jitter(X)
    assert torch.equal(before, torch.random.get_rng_state())


def test_explicit_rate_jitter_sampling_has_a_separate_rng():
    model = _model().eval()
    X = torch.zeros(5, 12)
    before = torch.random.get_rng_state()
    rng = torch.Generator().manual_seed(76)
    first = model.sample_initial_state(X, rng)
    second = model.sample_initial_state(X, rng)
    rng.manual_seed(76)
    assert torch.equal(first[0], model.sample_initial_state(X, rng)[0])
    assert not torch.equal(first[0], second[0])
    assert not torch.equal(model(X, init_state=first)[0], model(X, init_state=second)[0])
    assert torch.equal(before, torch.random.get_rng_state())


def test_slow_readout_has_zero_gradient_to_fast_channels():
    model = _model(rate_profile="none", n_steps=1)
    candidate_grads = []

    def retain_gradient(_module, _inputs, output):
        output.register_hook(candidate_grads.append)

    model.step_out.register_forward_hook(retain_gradient)
    logits, _ = model(torch.randn(3, 12))
    logits.square().sum().backward()
    grad, = candidate_grads
    assert torch.count_nonzero(grad[..., :model.slow_start]) == 0
    assert torch.count_nonzero(grad[..., model.slow_start:]) > 0


@pytest.mark.parametrize("cells, cell_dim, classes, latent, hidden, token", [
    (6, 2, 3, 8, 12, 4), (24, 1, 2, 63, 79, 48), (81, 10, 9, 372, 372, 64),
])
@pytest.mark.parametrize("band", ["slow", "all"])
@pytest.mark.parametrize("injection", ["add", "concat"])
@pytest.mark.parametrize("feedback", [False, True])
@pytest.mark.parametrize("position", ["input", "initial"])
def test_param_count(cells, cell_dim, classes, latent, hidden, token, band,
                     injection, feedback, position):
    kwargs = dict(in_features=cells * cell_dim, num_classes=classes, out_features=cells,
                  latent_dim=latent, hidden_dim=hidden, token_hidden=token, readout_band=band,
                  injection=injection, answer_feedback=feedback, position=position)
    model = STRMMixer(**kwargs)
    expected = _strm_params(cells, cell_dim, classes, latent, hidden, token, band,
                            injection, feedback, position)
    assert model.count_params() == expected
    stack = UntiedSTRMMixerMatched(**kwargs)
    w = stack.latent_dim
    assert stack.count_params() == _strm_params(
        cells, cell_dim, classes, w, w, min(token, w), band, injection, feedback, position,
        blocks=stack.n_steps,
    )


def test_pr40_default_state_dict_and_forward():
    # PR #40 equations and checkpoint layout, independent of the new forward branches.
    torch.manual_seed(23)
    m = _model().eval()
    assert set(m.state_dict()) == {
        "position", "rates", "s0", "norm_in.weight", "norm_out.weight", "norm_readout.weight",
        *(f"{layer}.{param}" for layer in (
            "input_embed", "token_mix.0", "token_mix.2", "channel.0", "channel.2", "readout"
        ) for param in ("weight", "bias")),
    }
    x = torch.arange(24, dtype=torch.float32).reshape(2, 12) / 24
    _, steps = m(x)
    embedded = m.input_embed(x.reshape(2, 6, 2)) + m.position
    state = m.s0.expand(2, 6, -1)
    for output in steps:
        inputs = m.norm_in(state) + embedded
        mixed = inputs + m.token_mix(inputs.transpose(1, 2)).transpose(1, 2)
        state = torch.lerp(state, m.norm_out(m.channel(mixed)), m.rates)
        assert torch.equal(output, m.readout(m.norm_readout(state[..., 4:])))


@pytest.mark.parametrize("injection", ["add", "concat"])
@pytest.mark.parametrize("position", ["input", "initial"])
def test_feedback_and_position_are_applied_on_the_correct_steps(injection, position):
    m = _model(injection=injection, answer_feedback=True, position=position).eval()
    x = torch.randn(2, 12)
    inputs = []
    hook = m.token_mix.register_forward_pre_hook(
        lambda _, args: inputs.append(args[0].transpose(1, 2))
    )
    _, steps, state = m(x, n_steps=2, return_state=True)
    hook.remove()
    _, _, first = m(x, n_steps=1, return_state=True)
    assert torch.equal(m(x, n_steps=1, init_state=first)[0], steps[1])
    assert torch.equal(state[1], steps[1])
    assert isinstance(m.s0, torch.nn.Parameter) == (position == "initial")
    assert hasattr(m, "input_embed") == (injection == "add")
    pos = m.position if position == "input" else 0
    cells = x.reshape(2, 6, 2)
    for i, prev in enumerate((m.s0.expand(2, 6, -1), first[0][..., :-1])):
        logits = steps[0] if i else torch.zeros_like(steps[0])
        if injection == "concat":
            expected = torch.cat((cells, m.norm_in(prev) + pos, logits), dim=-1)
        else:
            assert m.answer_embed.bias is None
            expected = m.norm_in(prev) + (m.input_embed(cells) + pos) + m.answer_embed(logits)
        assert torch.equal(inputs[i], expected)
    steps[1].sum().backward()
    assert (m.s0 if position == "initial" else m.position).grad is not None


def test_e2_arm_layout_and_budget():
    directory = Path(__file__).resolve().parents[1] / "configs" / "experiments"

    def models(filename):
        cfg = ExperimentConfig(**yaml.safe_load((directory / filename).read_text(encoding="utf8")))
        return {a.resolved_label(): _build_model(a, 810, 9, 81) for a in cfg.arms}

    flat = models("strm_b_sudoku9.yaml")["trm_flat"].count_params()
    arms = models("strm2_b_reformulation.yaml")
    assert len(arms) == 7
    assert all(abs(m.count_params() / flat - 1) <= 0.05 for m in arms.values())
    assert arms["e2_bridge"].channel[0].in_features == arms["trm_mixer"].channel[0].in_features
    assert arms["e2_concat"].channel[0].in_features == 382
    assert arms["e2_feedback"].answer_feedback
    assert arms["e2_pos_initial"].position is None
    assert arms["e2_readout_all"].readout_start == 0
    assert all(torch.all(m.rates == 1) for m in arms.values() if isinstance(m, STRMMixer))


def test_runner_builds_standard_mixer_with_identical_weights_and_readouts():
    X = torch.randn(3, 12)
    torch.manual_seed(7)
    baseline = TRMMixer(12, 3, out_features=6, use_rmsnorm=True, token_hidden=4)
    torch.manual_seed(7)
    via_runner = _build_model(
        ModelConfig(name="trm_mixer", use_rmsnorm=True, token_hidden=4,
                    tau_max=4, rate_profile="single", readout_band="all"),
        12, 3, 6,
    )
    assert baseline.state_dict().keys() == via_runner.state_dict().keys()
    assert all(torch.equal(t, via_runner.state_dict()[k]) for k, t in baseline.state_dict().items())
    assert torch.equal(baseline(X)[0], via_runner(X)[0])


def test_untied_strm_has_distinct_steps_and_matches_the_tied_budget():
    dimensions = dict(in_features=810, num_classes=9, out_features=81, hidden_dim=372,
                      latent_dim=372, token_hidden=64, n_steps=8)
    tied = STRMMixer(**dimensions)
    control = UntiedSTRMMixerMatched(**dimensions).eval()
    assert abs(control.count_params() / tied.count_params() - 1) < 0.01
    first_channel = control.channel[0].weight
    second_channel = control.extra_steps[0].channel[0].weight
    assert first_channel.data_ptr() != second_channel.data_ptr()
    assert not torch.equal(first_channel, second_channel)
    X = torch.randn(1, 810)
    logits, steps = control(X, n_steps=12)
    assert len(steps) == 8
    assert torch.equal(logits, control(X, n_steps=8)[0])
    logits.sum().backward()
    assert first_channel.grad is not None
    assert second_channel.grad is not None


def test_gaussian_control_perturbs_training_only():
    X = torch.randn(3, 12)
    base = dict(name="trm_mixer", use_rmsnorm=True, token_hidden=4)
    torch.manual_seed(7)
    clean = _build_model(ModelConfig(**base), 12, 3, 6)
    torch.manual_seed(7)
    noisy = _build_model(ModelConfig(**base, step_noise_sigma=0.3), 12, 3, 6)
    assert clean.count_params() == noisy.count_params()
    assert not torch.equal(clean(X)[0], noisy(X)[0])
    before = torch.random.get_rng_state()
    assert torch.equal(clean.eval()(X)[0], noisy.eval()(X)[0])
    assert torch.equal(before, torch.random.get_rng_state())


def test_runner_carry_and_epoch_curve():
    cfg = ExperimentConfig(
        task=dict(name="iterated", params=dict(w=6, T=1), n_train=12, n_test=8),
        arms=[
            ModelConfig(name="strm_mixer", label="curve", latent_dim=8, hidden_dim=12,
                        n_steps=2, eval_every=1, eval_seeds=[1], strm_probe=True),
            ModelConfig(name="strm_mixer", label="plain", latent_dim=8, hidden_dim=12, n_steps=2),
            ModelConfig(name="strm_mixer", label="carry", latent_dim=8, hidden_dim=12,
                        n_steps=2, n_sup=2),
            ModelConfig(name="ff_matched", hidden_dim=8, latent_dim=8, n_steps=2),
        ],
        train=dict(epochs=2, batch_size=6),
    )
    results, models, _, _ = run_point(cfg, cfg.task.params, seed=1)
    assert results["curve"]["test_accuracy_by_epoch"][2] == results["curve"]["accuracy"]
    assert results["carry"]["n_params"] == results["plain"]["n_params"]
    bands = results["curve"]["strm_bands"]
    assert set(bands) == {"fast", "slow"}
    assert all(0 <= band["probe_accuracy"] <= 1 for band in bands.values())
    assert all(len(band["mean_absolute_change_by_step"]) == 2 for band in bands.values())
    assert all(torch.equal(t, models["plain"].state_dict()[k])
               for k, t in models["curve"].state_dict().items())


def test_seed_checkpoint_round_trip(tmp_path, monkeypatch):
    cfg = ExperimentConfig(
        task=dict(name="linear"),
        arms=[ModelConfig(name="trm"), ModelConfig(name="ff_matched")],
        train={},
        results_dir=str(tmp_path),
    )
    payload = (
        {"seed": 2, "baseline": 0.5},
        {0: ({("trm", 2): {"accuracy": 0.5}}, {"accuracy": 0.5})},
    )
    observed = []

    def compute(*args):
        observed.append(args[-1])
        return payload

    monkeypatch.setattr("looptab.run._compute_seed", compute)
    assert _checkpoint_seed(cfg, {}, 2, "abcdef") == payload
    assert _checkpoint_seed(cfg, {}, 2, "abcdef") == payload
    assert _checkpoint_seed(cfg, {}, 2, "abcabc") == payload
    assert observed == [2, 2]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("amp,cuda_graph,carry", [
    (True, False, False), (False, True, False), (True, True, True),
])
def test_gpu_training(amp, cuda_graph, carry):
    torch.manual_seed(7)
    model = _model(n_steps=2)
    X = torch.randn(16, 12, device="cuda")
    y = torch.zeros(16, 6, dtype=torch.long, device="cuda")
    losses = (
        train_deep_supervision(model, [(X, y)], n_sup=2, carry=True, epochs=8,
                               device="cuda", amp=amp, cuda_graph=cuda_graph)
        if carry else
        train(model, [(X, y)], epochs=8, device="cuda", amp=amp, cuda_graph=cuda_graph)
    )
    assert torch.isfinite(torch.tensor(losses)).all()
    assert losses[-1] < losses[0]
    with torch.autocast("cuda", dtype=torch.float16):
        _, _, (state, _) = model(X, return_state=True)
    assert state.dtype == model.rates.dtype == torch.float32
