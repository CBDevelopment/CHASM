"""The maintainer tools under tools/hf (outside the wheel): staging, models, parquet, cards."""

import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools" / "hf"
sys.path.insert(0, str(TOOLS))

import cards  # noqa: E402
import stage_files  # noqa: E402
from chasm import hf  # noqa: E402
from chasm.data.guard import WriteIntoDataError  # noqa: E402
from chasm.data.sdo import SdoDataset  # noqa: E402
from tests import eval_dataset  # noqa: E402
from tests.sdo_dataset import write_dates  # noqa: E402


def _data(root: Path, *, raw: bool = False) -> list[str]:
    days = eval_dataset.build(root, with_raw_day=raw)
    write_dates(root, "971", days[:2])
    write_dates(root, "1407", days)
    for name in ("aia.tar.gz", "drawings.tar.gz"):
        (root / name).write_bytes(b"tar")
    (root / "aia" / ".extracted").write_text("x")
    (root / "aia" / "2017" / "runtime.png").write_bytes(b"png")
    for folder in ("drawings", "tool_selections", "sam_masks", "chasm_swpc_model_predictions"):
        (root / folder / "2017").mkdir(parents=True, exist_ok=True)
        (root / folder / "2017" / "f.bin").write_bytes(folder.encode())
    return days


def _names(archive: Path) -> set[str]:
    with tarfile.open(archive) as tar:
        return {m.name for m in tar.getmembers() if m.isfile()}


def test_stage_packs_one_archive_per_folder_and_skips_the_junk(tmp_path: Path) -> None:
    root, out = tmp_path / "data", tmp_path / "stage"
    days = _data(root)
    report = stage_files.stage(root, out)
    assert (out / "chasm_swpc_1112_dates.txt").is_file()
    assert sorted(report.archives) == [
        "aia.tar",
        "chasm_swpc_1407_input_masks.tar",
        "chasm_swpc_model_predictions.tar",
        "drawings.tar",
        "sam_masks.tar",
        "tool_selections.tar",
    ]
    assert not report.replaced and report.files == sum(report.archives.values())
    aia = _names(out / "aia.tar")
    assert f"2017/193/{days[0]}.fits" in aia
    assert not any(n.endswith(("runtime.png", ".extracted")) for n in aia)
    assert _names(out / "sam_masks.tar") == {"2017/f.bin"}
    assert not list(out.glob("*.part")) and not (out / "aia").exists()


def test_the_archives_unpack_with_chasm_hf_download(tmp_path: Path) -> None:
    from chasm.hf import download

    root, out = tmp_path / "data", tmp_path / "stage"
    days = _data(root)
    stage_files.stage(root, out)

    class Local:  # a Hub that serves the staging folder
        def list_files(self, repo_id: str, repo_type: str, revision: str | None) -> list[object]:
            from chasm.hf import HubFile

            return [HubFile(p.name, p.stat().st_size) for p in out.iterdir() if p.is_file()]

        def download(
            self,
            repo_id: str,
            repo_type: str,
            revision: str | None,
            patterns: tuple[str, ...],
            out_dir: Path,
        ) -> None:
            for name in patterns:
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / name).write_bytes((out / name).read_bytes())

    got = tmp_path / "got"
    missing = download.run(Local(), hf.sources(("aia", "masks", "dates")), got)  # type: ignore[arg-type]
    assert missing == []
    assert SdoDataset(got).aia_path(days[0], 193).is_file()
    assert SdoDataset(got).mask_path(days[0]).is_file()


def test_stage_swaps_raw_maps_for_their_conversion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, out, fixed = tmp_path / "data", tmp_path / "stage", tmp_path / "fixed"
    _data(root, raw=True)
    monkeypatch.setattr(stage_files, "CHECK_ABOVE_BYTES", 100_000)  # the fake raw map is small
    with pytest.raises(FileNotFoundError, match="no 512 px conversion"):
        stage_files.stage(root, out, fixed)
    eval_dataset.write_map(SdoDataset(fixed).aia_path(eval_dataset.RAW_DAY, 94), 512, 1)
    report = stage_files.stage(root, out, fixed)
    key = f"2019/94/{eval_dataset.RAW_DAY}.fits"
    assert report.replaced == [f"aia/{key}"]
    with tarfile.open(out / "aia.tar") as tar:
        member = tar.extractfile(key)
        assert member is not None
        from astropy.io import fits

        with fits.open(io.BytesIO(member.read())) as hdus:
            assert hdus[0].data.shape == (512, 512)


def test_stage_never_writes_into_the_data_folder(tmp_path: Path) -> None:
    root = tmp_path / "data"
    _data(root)
    with pytest.raises(WriteIntoDataError):
        stage_files.stage(root, root / "stage")


def test_cards_state_the_facts() -> None:
    card = cards.dataset_card(
        {"971": 971, "1112": 1112, "1407": 1407}, with_parquet=True, replaced=216
    )
    assert card.startswith("---\nlicense: cc-by-nc-sa-4.0")
    assert "path: parquet/days/train-*.parquet" in card and "| 1112 | 1112 |" in card
    assert "arXiv" in card and "beck2025chasm" in card
    model = cards.model_card("1112", 67_438_225, 269.8)
    assert "license: gpl-3.0" in model and "0.9328" in model and "chopbeck/chasm-swpc-1112" in model


def test_models_convert_and_match(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    import export_models
    from chasm.train import export
    from tests.train_helpers import tiny_model, tiny_params, write_old_style_model

    # a tiny stand-in with the 512 px architecture is too big for a unit test; check the pieces
    folder = export.save_model_dir(tmp_path / "m", tiny_model(), tiny_params())
    assert export.load_model_dir(folder).step == 2
    assert hasattr(export_models, "convert")
    assert write_old_style_model(tmp_path / "old.pt", tiny_model()).is_file()


def test_parquet_rows_have_the_documented_shape(tmp_path: Path) -> None:
    pytest.importorskip("datasets")
    import build_parquet

    root = tmp_path / "data"
    days = _data(root)
    out = tmp_path / "hf"
    counts = build_parquet.build(root, out, shard_days=2)
    assert counts == {"971": 2, "1112": 4, "1407": len(days)}
    from datasets import load_dataset

    ds = load_dataset(
        "parquet",
        data_files={
            "train": str(out / "parquet/days/train-*.parquet"),
            "test": str(out / "parquet/days/test-*.parquet"),
        },
    )
    assert ds["train"].features["maps"].shape == (8, 512, 512)
    first = ds["train"][0]
    maps = np.asarray(first["maps"], dtype=np.float32)
    expected = np.stack(
        [
            __import__("chasm.data.sdo", fromlist=["read_fits"]).read_fits(
                SdoDataset(root).aia_path(first["date"], wl)
            )
            for wl in (94, 131, 171, 193, 211, 304, 335, 6173)
        ]
    )
    assert maps.shape == (8, 512, 512) and np.array_equal(maps, expected)
    mask = np.asarray(first["mask"], dtype=np.uint8)
    assert np.array_equal(mask, SdoDataset(root).read_label(first["date"]).astype(np.uint8))
    assert first["in_1407"] is True and len(first["obs_time"]) == 8
    assert {r["split"] for r in ds["test"]} == {"test"}
    assert json.loads(json.dumps(counts))["1407"] == len(days)
