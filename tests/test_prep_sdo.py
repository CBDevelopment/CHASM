"""prep.sdo: resolution pyramid and the model's input normalization (synthetic arrays)."""

import numpy as np
import pytest

from chasm.data.sdo import WAVELENGTHS
from chasm.prep import sdo


def test_reduce_resolution_block_mean_hw() -> None:
    arr = np.arange(16, dtype=np.float32).reshape(4, 4)
    out = sdo.reduce_resolution(arr, 2)
    assert out.shape == (2, 2)
    assert out.dtype == np.float32
    assert out[0, 0] == pytest.approx((0 + 1 + 4 + 5) / 4)
    assert out[1, 1] == pytest.approx((10 + 11 + 14 + 15) / 4)


def test_reduce_resolution_axis_conventions() -> None:
    rng = np.random.default_rng(1)
    hwc = rng.random((16, 16, 3), dtype=np.float32)
    chw = np.moveaxis(hwc, 2, 0)
    a = sdo.reduce_resolution(hwc, 4)
    b = sdo.reduce_resolution(chw, 4, axes=(1, 2))
    assert a.shape == (4, 4, 3) and b.shape == (3, 4, 4)
    np.testing.assert_allclose(np.moveaxis(b, 0, 2), a, rtol=1e-6)


def test_reduce_resolution_same_size_is_copy_and_bool_gives_fractions() -> None:
    mask = np.zeros((8, 8), dtype=bool)
    mask[:2, :2] = True
    assert sdo.reduce_resolution(mask, 8).tolist() == mask.astype(np.float32).tolist()
    assert sdo.reduce_resolution(mask, 4)[0, 0] == 1.0
    assert sdo.reduce_resolution(mask, 2)[0, 0] == pytest.approx(0.25)


@pytest.mark.parametrize("res", [0, 3, 5, 16])
def test_reduce_resolution_rejects_bad_sizes(res: int) -> None:
    with pytest.raises(ValueError):
        sdo.reduce_resolution(np.zeros((8, 8)), res)


def test_reduce_resolution_rejects_same_axis_twice() -> None:
    with pytest.raises(ValueError):
        sdo.reduce_resolution(np.zeros((8, 8)), 4, axes=(0, 0))


def test_norm_constants_match_the_old_code() -> None:
    vmax = {94: 445.5, 131: 981.3, 171: 6457.5, 193: 7757.31, 211: 6539.8, 304: 3756, 335: 915}
    assert {w: n.vmax for w, n in sdo.SDO_NORMS.items() if w != 6173} == vmax
    assert sdo.SDO_NORMS[6173] == sdo.Norm(-100.0, 100.0, False)
    assert tuple(sdo.SDO_NORMS) == WAVELENGTHS


def test_normalize_aia_endpoints_and_clipping() -> None:
    arr = np.array([-5.0, 0.0, 445.5, 1e6, np.nan])
    out = sdo.normalize_channel(arr, 94)
    assert out.dtype == np.float32
    assert out[0] == 0.0  # negative values clip to 0
    assert out[1] == 0.0
    assert out[2] == pytest.approx(1.0)
    assert out[3] == pytest.approx(1.0)
    assert out[4] == 0.0  # NaN is zeroed first
    assert np.isfinite(out).all()


def test_normalize_aia_asinh_formula() -> None:
    a = 0.005
    x = 0.25
    expected = np.arcsinh(x / a) / np.arcsinh(1 / a)
    out = sdo.normalize_channel(np.array([x * 981.3]), 131)
    assert out[0] == pytest.approx(expected, rel=1e-5)
    assert out[0] > x  # asinh lifts faint signal


def test_normalize_hmi_is_linear_with_nan_as_zero_field() -> None:
    out = sdo.normalize_channel(np.array([-300.0, -100.0, 0.0, 50.0, 100.0, 300.0, np.nan]), 6173)
    np.testing.assert_allclose(out, [0, 0, 0.5, 0.75, 1, 1, 0.5], atol=1e-6)


def test_normalize_matches_astropy() -> None:
    visualization = pytest.importorskip("astropy.visualization")
    x = np.random.default_rng(0).uniform(-50, 9000, (32, 32))
    for wl, norm in sdo.SDO_NORMS.items():
        stretch = visualization.AsinhStretch(0.005) if norm.asinh else visualization.LinearStretch()
        ref = visualization.ImageNormalize(
            vmin=norm.vmin, vmax=norm.vmax, stretch=stretch, clip=True
        )(x).data
        np.testing.assert_allclose(sdo.normalize_channel(x, wl), ref, atol=1e-6)


def test_normalize_unknown_wavelength() -> None:
    with pytest.raises(ValueError, match="unknown wavelength"):
        sdo.normalize_channel(np.zeros((2, 2)), 999)


def test_to_model_input_order_range_and_dtype() -> None:
    maps = {w: np.full((4, 4), float(i), dtype=np.float32) for i, w in enumerate(WAVELENGTHS)}
    cube = sdo.to_model_input(maps)
    assert cube.shape == (8, 4, 4) and cube.dtype == np.float32
    assert cube.min() >= -1.0 and cube.max() <= 1.0
    expected_0 = sdo.normalize_channel(maps[94], 94) * 2 - 1
    np.testing.assert_allclose(cube[0], expected_0)
    # a sequence in WAVELENGTHS order gives the same cube
    same = sdo.to_model_input([maps[w] for w in WAVELENGTHS])
    np.testing.assert_array_equal(cube, same)
    # zeros: AIA -> -1, HMI -> 0
    zero = sdo.to_model_input({w: np.zeros((2, 2)) for w in WAVELENGTHS})
    assert (zero[:7] == -1).all() and (zero[7] == 0).all()


def test_to_model_input_validates() -> None:
    with pytest.raises(ValueError, match="missing wavelengths"):
        sdo.to_model_input({94: np.zeros((2, 2))})
    with pytest.raises(ValueError, match="expected 8"):
        sdo.to_model_input([np.zeros((2, 2))] * 3)
    bad = [np.zeros((2, 2))] * 7 + [np.zeros((3, 3))]
    with pytest.raises(ValueError, match="same shape"):
        sdo.to_model_input(bad)


def test_training_mask_threshold_at_a_tenth() -> None:
    mask = np.zeros((16, 16), dtype=np.int16)
    mask[0, 0] = 1  # one of 16 pixels in a 4x4 block = 0.0625 < 0.1 -> dropped at res 4
    mask[8:10, 8:10] = 1  # 4 of 16 = 0.25 -> kept
    out = sdo.training_mask(mask, 4)
    assert out.dtype == np.float32 and out.shape == (4, 4)
    assert out[0, 0] == 0.0 and out[2, 2] == 1.0
    assert sdo.training_mask(mask, 16)[0, 0] == 1.0  # full resolution keeps every pixel


def test_training_mask_accepts_published_layout_and_rejects_others() -> None:
    mask = np.ones((8, 8, 1), dtype=np.int16)
    assert sdo.training_mask(mask, 2).shape == (2, 2)
    with pytest.raises(ValueError):
        sdo.training_mask(np.ones((8, 8, 3)), 2)


def test_prep_sdo_is_light() -> None:
    """The numpy-only core must not pull in typer, rich, torch, cv2 or astropy (lean pods)."""
    import subprocess
    import sys

    code = (
        "import sys, chasm.prep.sdo;"
        "heavy = ('typer', 'rich', 'torch', 'cv2', 'astropy', 'PIL');"
        "bad = [m for m in heavy if m in sys.modules];"
        "print(bad)"
    )
    run = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == "[]"
