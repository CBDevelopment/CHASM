import pytest

torch = pytest.importorskip("torch")

from torch import Tensor  # noqa: E402

from chasm.train import model as net  # noqa: E402
from chasm.train.params import TrainParams  # noqa: E402
from tests.train_helpers import tiny_model, tiny_params  # noqa: E402


def _x(res: int, channels: int = 8, batch: int = 2) -> Tensor:
    x: Tensor = torch.rand(batch, channels, res, res) * 2 - 1
    return x


def test_forward_shape_at_the_start_resolution() -> None:
    model = net.CHRONNOS.at_stage(tiny_params(), 0, False)
    with torch.no_grad():
        y = model(_x(8))
    assert y.shape == (2, 1, 8, 8)
    assert float(y.min()) >= 0.0 and float(y.max()) <= 1.0  # sigmoid


@pytest.mark.parametrize(("step", "fade"), [(1, True), (1, False), (2, True), (2, False)])
def test_forward_and_backward_at_every_stage(step: int, fade: bool) -> None:
    params = tiny_params()
    model = net.CHRONNOS.at_stage(params, step, fade)
    res = params.resolutions[step]
    x = _x(res)
    y = model.forwardFadeIn(x, 0.5) if fade else model(x)
    assert y.shape == (2, 1, res, res)
    y.mean().backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None for g in grads)
    assert any(float(g.abs().sum()) > 0 for g in grads if g is not None)


def test_fade_in_alpha_blends_old_and_new_paths() -> None:
    model = net.CHRONNOS.at_stage(tiny_params(), 1, True).eval()
    x = _x(16)
    with torch.no_grad():
        old = model.up_sample(model.to_mask(model.core(model.from_image(model.down_sample(x)))))
        feat, skip = model.down_block(model.from_image_fade(x))
        new = model.to_mask_fade(model.up_block(model.core(feat), skip))
        assert torch.allclose(model.forwardFadeIn(x, 0.0), old, atol=1e-6)
        assert torch.allclose(model.forwardFadeIn(x, 1.0), new, atol=1e-6)
        half = model.forwardFadeIn(x, 0.5)
        assert not torch.allclose(half, old, atol=1e-4)
        assert not torch.allclose(half, new, atol=1e-4)


def test_fixed_step_keeps_the_previous_path_inside_the_core() -> None:
    model = net.CHRONNOS.at_stage(tiny_params(), 2, False)
    assert isinstance(model.core, net.CombinedCoreModel)
    assert isinstance(model.core.core, net.CombinedCoreModel)
    assert isinstance(model.core.core.core, net.CoreModel)


def test_wrong_mode_raises() -> None:
    fixed = net.CHRONNOS.at_stage(tiny_params(), 0, False)
    with pytest.raises(RuntimeError):
        fixed.forwardFadeIn(_x(8), 0.5)
    with pytest.raises(RuntimeError):
        fixed.createFixed()
    fade = net.CHRONNOS.at_stage(tiny_params(), 1, True)
    with pytest.raises(RuntimeError):
        fade(_x(16))
    with pytest.raises(RuntimeError):
        fade.createFadeIn()


def test_cannot_grow_past_the_last_stage() -> None:
    model = net.CHRONNOS.at_stage(tiny_params(), 2, False)
    with pytest.raises(RuntimeError):
        model.createFadeIn()


def test_at_stage_matches_a_model_grown_by_hand() -> None:
    params = tiny_params()
    grown = net.CHRONNOS.from_params(params)
    for _ in range(2):
        grown.createFadeIn()
        grown.createFixed()
    built = net.CHRONNOS.at_stage(params, 2, False)
    shapes = {k: tuple(v.shape) for k, v in grown.state_dict().items()}
    assert shapes == {k: tuple(v.shape) for k, v in built.state_dict().items()}


@pytest.mark.parametrize(("step", "fade"), [(0, True), (3, False), (-1, False)])
def test_at_stage_rejects_impossible_stages(step: int, fade: bool) -> None:
    with pytest.raises(ValueError):
        net.CHRONNOS.at_stage(tiny_params(), step, fade)


def test_module_tree_keeps_the_original_attribute_names() -> None:
    keys = set(tiny_model().state_dict())
    for needle in (
        "from_image.conv.conv.weight",
        "to_mask.conv.conv.bias",
        "core.down_block.convs.0.norm.running_mean",
        "core.down_block.module_list.1.conv.weight",  # DownBlock.module_list is kept
        "core.up_block.up.conv.weight",
        "core.core.core.module.0.conv.weight",  # CoreModel.module
        "from_image_fade.conv.conv.weight",  # alias kept after createFixed
    ):
        assert needle in keys, needle


def test_paper_sized_model_has_the_published_parameter_count() -> None:
    model = net.CHRONNOS.at_stage(TrainParams(), 6, False)
    assert sum(p.numel() for p in model.parameters()) == 67_438_225


def test_eval_mode_is_deterministic_and_train_mode_uses_dropout() -> None:
    model = tiny_model()
    x = _x(32)
    with torch.no_grad():
        assert torch.equal(model(x), model(x))
        model.train()
        a, b = model(x), model(x)
    assert not torch.equal(a, b)
