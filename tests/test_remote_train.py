"""The remote training plan: which files a run needs, whether they fit, what the pod runs."""

from pathlib import Path
from typing import Any

import pytest

from chasm.compute import ComputeError, VolumeRef, remote_train
from chasm.compute.base import GpuOfferLike
from chasm.compute.runpod.api import GpuOffer
from chasm.data.sdo import WAVELENGTHS
from tests.train_data import DAYS, write_dates, write_fits, write_fits_day, write_mask

JOB = "20261209-0142-train-a1b2c3"


@pytest.fixture
def data(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    for i, day in enumerate(DAYS):
        write_mask(root, day, i)
        write_fits_day(root, day)
    for name in ("971", "1112", "1407"):
        write_dates(root, name, DAYS)
    return root


def keys(plan: remote_train.TrainPlan, kind: str | None = None) -> list[str]:
    return [i.key for i in plan.items if kind is None or i.kind == kind]


# ---- the upload plan ---------------------------------------------------------------------


def test_plan_has_exactly_the_files_of_the_train_days(data: Path) -> None:
    plan = remote_train.plan_training_upload(data, "1112")
    train = [d for d in DAYS if d[5:7] not in ("11", "12")]  # Jan-Oct: the paper's split
    assert list(plan.days) == train and len(train) == 4
    assert len(keys(plan, "fits")) == 8 * len(train) and len(keys(plan, "mask")) == len(train)
    assert keys(plan, "days") == [plan.days_key] and plan.days_key.startswith("data/train_days/")
    assert len(plan.items) == 9 * len(train) + 1
    # no test-split (Nov-Dec) day, no other wavelength, nothing outside the layout
    assert not any("2017-11-20" in k or "2017-12-01" in k for k in keys(plan))
    assert f"data/aia/2017/{WAVELENGTHS[0]}/2017-01-02.fits" in keys(plan)
    assert "data/chasm_swpc_1407_input_masks/512/2017-01-02.npy" in keys(plan)
    assert all(k.startswith("data/") for k in keys(plan))
    fits = [i for i in plan.items if i.kind == "fits"]
    assert all(i.local is not None and i.size == i.local.stat().st_size for i in fits)
    assert plan.total_bytes == sum(i.size for i in plan.items)


def test_limit_spreads_days_and_the_day_list_names_them(data: Path) -> None:
    plan = remote_train.plan_training_upload(data, "1112", limit=2)
    assert len(plan.days) == 2 and plan.days[0] == "2017-01-02" and plan.days[-1] == "2017-04-06"
    assert len(keys(plan, "fits")) == 16
    days = next(i for i in plan.items if i.kind == "days")
    assert days.content == ("\n".join(plan.days) + "\n").encode()
    other = remote_train.plan_training_upload(data, "1112", limit=3)
    assert other.days_key != plan.days_key  # the key names the content


def test_raw_days_are_left_out_and_replaced_by_the_overlay(tmp_path: Path, data: Path) -> None:
    for wl in WAVELENGTHS:  # make 2017-02-03 a raw 4096-like (here 1024 px) day
        write_fits(data / "aia" / "2017" / str(wl) / "2017-02-03.fits", size=1024)
    plan = remote_train.plan_training_upload(data, "1112")
    assert "2017-02-03" not in plan.days and plan.skipped[0].reason == "raw"
    overlay = tmp_path / "converted"
    write_fits_day(overlay, "2017-02-03")
    plan = remote_train.plan_training_upload(data, "1112", extra_aia_dirs=[overlay])
    assert "2017-02-03" in plan.days and plan.extra_overlay
    extra = keys(plan, "extra-fits")
    assert sorted(extra) == sorted(
        f"data_extra/aia/2017/{wl}/2017-02-03.fits" for wl in WAVELENGTHS
    )
    assert plan.bytes_by_kind()["extra-fits"] > 0
    cmd = remote_train.pod_command(plan, JOB)
    assert "--extra-aia-dir" in cmd and "/workspace/data_extra" in cmd


def test_cached_cubes_do_not_replace_the_fits(tmp_path: Path) -> None:
    """The pod reads FITS: a day that has only a local cube is not usable remotely."""
    root = tmp_path / "data"
    write_mask(root, "2017-01-02")
    write_dates(root, "1112", ["2017-01-02"])
    with pytest.raises(ComputeError, match="No usable training day"):
        remote_train.plan_training_upload(root, "1112")


def test_unknown_dataset_and_missing_dates_file_are_compute_errors(tmp_path: Path) -> None:
    with pytest.raises(ComputeError, match="Unknown dataset"):
        remote_train.plan_training_upload(tmp_path, "5")
    with pytest.raises(ComputeError, match="Cannot read"):
        remote_train.plan_training_upload(tmp_path, "1112")


def test_split_by_volume_skips_same_name_and_size_only(data: Path) -> None:
    plan = remote_train.plan_training_upload(data, "1112", limit=2)
    first, second = plan.items[0], plan.items[1]
    on_volume = {first.key: first.size, second.key: second.size + 1}
    todo, have = plan.split_by_volume(on_volume)
    assert have == [first] and second in todo and len(todo) == len(plan.items) - 1


class FakeUploader:
    def __init__(self, present: set[str] | None = None) -> None:
        self.present = present or set()
        self.uploaded: list[tuple[str, bytes]] = []

    def upload_file(self, local: Path, key: str, **kw: Any) -> str:
        if kw.get("on_progress"):
            kw["on_progress"](local.stat().st_size)
        if key in self.present:
            return "skipped"
        self.uploaded.append((key, local.read_bytes()))
        return "uploaded"

    def upload_dir(self, *a: Any, **k: Any) -> Any:
        raise AssertionError("training uploads file by file")

    def object_exists(self, key: str) -> bool:
        return key in self.present


def test_upload_sends_only_what_is_missing_and_writes_the_day_list(
    data: Path, tmp_path: Path
) -> None:
    plan = remote_train.plan_training_upload(data, "1112", limit=2)
    have = {i.key: i.size for i in plan.items if i.kind in ("mask", "days")}
    sent = FakeUploader()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    progress: list[int] = []
    up, skip = remote_train.upload_plan(
        sent, plan, have, on_progress=progress.append, scratch=scratch
    )
    assert (up, skip) == (16, 3) and sum(progress) == plan.total_bytes
    assert not any(k.endswith(".npy") or k.endswith(".txt") for k, _ in sent.uploaded)
    fresh = FakeUploader()
    remote_train.upload_plan(fresh, plan, None, scratch=scratch)
    days = dict(fresh.uploaded)[plan.days_key]
    assert days.decode().split() == list(plan.days)


# ---- the volume ---------------------------------------------------------------------------

GB = 1_000_000_000


def test_fit_counts_free_space_and_reuse(data: Path) -> None:
    plan = remote_train.plan_training_upload(data, "1112")
    held = {i.key: i.size for i in plan.items if i.kind == "mask"}  # masks already uploaded
    held["checkpoints/sam.pth"] = 2 * GB
    fit = remote_train.check_volume_fit(plan, held, 10)
    assert fit.capacity_bytes == 10 * GB and fit.measured
    assert fit.used_bytes == 2 * GB + sum(i.size for i in plan.items if i.kind == "mask")
    assert fit.reused_bytes == sum(i.size for i in plan.items if i.kind == "mask")
    assert fit.upload_bytes == plan.total_bytes - fit.reused_bytes
    assert fit.run_bytes == remote_train.run_bytes() > 1_800_000_000
    assert fit.needed_bytes == fit.upload_bytes + fit.run_bytes + fit.margin_bytes
    assert fit.fits and fit.shortfall_bytes == 0
    assert fit.largest[0] == ("checkpoints/sam.pth", 2 * GB)


def test_run_bytes_follow_the_measured_checkpoint_sizes() -> None:
    # 805 MB stage checkpoint (old one alive while the new is written) + 268 MB final model
    assert remote_train.run_bytes() >= 2 * 805_000_000 + 268_000_000


def test_a_run_that_does_not_fit_is_refused_with_options(data: Path) -> None:
    plan = remote_train.plan_training_upload(data, "1112")
    objects = {"checkpoints/sam_vit_h.pth": 8 * GB, "data/drawings/x.png": GB}
    fit = remote_train.check_volume_fit(plan, objects, 10)
    assert not fit.fits and fit.shortfall_bytes > 0
    message = remote_train.refusal_message(fit, plan, datacenter="EU-RO-1")
    assert "does not fit" in message and "Short by" in message
    assert "--limit" in message and "sam_vit_h.pth" in message  # smaller run, what to free
    assert "volume create" in message and "--size" in message and "EU-RO-1" in message
    assert "resizes and deletes nothing" in message
    # the --limit it suggests really is smaller than the plan, and 0 days is possible
    days = fit.max_days()
    assert days is not None and days < len(plan.days)


def test_unknown_capacity_never_counts_as_fitting(data: Path) -> None:
    plan = remote_train.plan_training_upload(data, "1112")
    fit = remote_train.check_volume_fit(plan, {}, None)
    assert fit.free_bytes is None and not fit.fits
    assert "Cannot tell how big the volume is" in remote_train.refusal_message(fit, plan)


def test_the_current_volume_holds_a_full_1112_run_on_paper() -> None:
    """10 GB volume, ~2.57 GB SAM checkpoint + 0.16 GB drawings + small files, the real 1112 data
    plan (807 days: 1.5 GB maps + 0.4 GB masks): it fits, with this much to spare."""
    used = sum(remote_train.ASSUMED_VOLUME_OBJECTS.values())
    assert 2.7 * GB < used < 2.8 * GB
    needed = 2_055_000_000 + remote_train.run_bytes() + remote_train.VOLUME_MARGIN_BYTES
    assert needed < 10 * GB - used


# ---- the pod command, the spec, prices ----------------------------------------------------


def test_pod_command_is_final_and_names_this_job(data: Path) -> None:
    plan = remote_train.plan_training_upload(data, "1112", limit=2)
    cmd = remote_train.pod_command(plan, JOB, max_resolution=64, seed=5, legacy_lr=False)
    assert cmd[:3] == ("python3", "-m", "chasm.train.remote")
    assert not any("{" in c for c in cmd)  # no placeholders left for the backend
    flat = " ".join(cmd)
    assert f"--run-dir /workspace/runs/{JOB}" in flat
    assert f"--out /workspace/jobs/{JOB}/outputs" in flat
    assert f"--days-file /workspace/{plan.days_key}" in flat
    assert "--seed 5" in flat and "--decayed-param-group-lr" in flat and "--limit 2" in flat
    plain = " ".join(remote_train.pod_command(plan, JOB))
    assert "--seed" not in plain and "--decayed" not in plain and "--extra-aia-dir" not in plain


def test_spec_is_the_lean_launch_the_sam_job_uses(data: Path) -> None:
    plan = remote_train.plan_training_upload(data, "1112", limit=2)
    spec = remote_train.make_spec(
        VolumeRef("vol", "EU-RO-1"),
        remote_train.pod_command(plan, JOB),
        ["NVIDIA RTX A5000"],
        requirement="chasm-2026[remote-train] @ file:///workspace/wheels/ab/x.whl",
        max_hours=0.5,
        job_id=JOB,
    )
    assert spec.name == "train" and spec.job_id == JOB and spec.max_hours == 0.5
    assert spec.requirements == ("numpy", "astropy") and spec.clean_volume_cache
    with pytest.raises(ValueError, match="job_id"):
        remote_train.make_spec(
            VolumeRef("v", "d"), ["x"], ["g"], requirement="r", max_hours=1, job_id="../x"
        )


def offer(
    id: str, gb: int, price: float | None, dc: str = "HIGH", avail: str | None = "HIGH"
) -> Any:
    return GpuOffer(id, id, gb, price, avail, {"EU-RO-1": dc} if dc else {})


def test_propose_gpu_picks_the_cheapest_rentable_24gb_class() -> None:
    offers: list[GpuOfferLike] = [
        offer("NVIDIA GeForce RTX 4090", 24, 0.69),
        offer("NVIDIA RTX A5000", 24, 0.27),
        offer("NVIDIA T4", 16, 0.1),  # too small
        offer("NVIDIA H100", 80, 1.0),  # too big
        offer("NVIDIA A40", 48, 0.2, dc="NONE"),  # not in the volume's datacenter
        offer("NVIDIA L4", 24, 0.1, avail="NONE"),  # not in stock
        offer("NVIDIA Free", 24, 0.0),  # placeholder price
        offer("NVIDIA NoPrice", 24, None),
    ]
    assert remote_train.propose_gpu(offers, "EU-RO-1") == "NVIDIA RTX A5000"
    assert remote_train.propose_gpu(offers[2:], "EU-RO-1") is None


def test_offline_prices_are_conservative_and_unknown_gpus_get_the_top_price() -> None:
    assert remote_train.default_price(remote_train.DEFAULT_GPU) == (0.5, True)
    price, known = remote_train.default_price("NVIDIA Something New")
    assert not known and price == max(remote_train.DEFAULT_GPU_PRICES.values())
    assert remote_train.DEFAULT_GPU in remote_train.DEFAULT_GPU_PRICES
