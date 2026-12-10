"""`chasm hf`: plan and download from a fake Hub (no network), archives, guard, token safety."""

import io
import json
import tarfile
from pathlib import Path

import pytest
from typer.testing import CliRunner

from chasm import hf
from chasm.cli import app
from chasm.commands import hf as hf_command
from chasm.hf import HubFile

runner = CliRunner()


def tar_bytes(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


AIA = tar_bytes({"2017/193/2017-01-01.fits": b"a" * 8, "2017/171/2017-01-01.fits": b"b" * 6})
DRAWINGS = tar_bytes({"2017/a.jpg": b"j" * 5})
REPO: dict[str, bytes] = {
    "README.md": b"card",
    "chasm_swpc_1112_dates.txt": b"2017-01-01\n",
    "aia.tar": AIA,
    "drawings.tar": DRAWINGS,
    "sam_masks.tar": tar_bytes({"2017/m.npz": b"s"}),
    "parquet/days/train-00000.parquet": b"p" * 1000,
    ".gitattributes": b"x",
}
MODEL: dict[str, bytes] = {"model.safetensors": b"1234", "config.json": b"{}", "README.md": b"m"}


class FakeHub:
    def __init__(self) -> None:
        self.downloads: list[tuple[str, tuple[str, ...], Path]] = []
        self.repos = {"dataset": REPO, "model": MODEL}

    def list_files(self, repo_id: str, repo_type: str, revision: str | None) -> list[HubFile]:
        if repo_id == "nobody/missing":
            raise hf.HubError("Cannot list nobody/missing: RepositoryNotFoundError")
        return [HubFile(path, len(data)) for path, data in self.repos[repo_type].items()]

    def download(
        self,
        repo_id: str,
        repo_type: str,
        revision: str | None,
        patterns: tuple[str, ...],
        out: Path,
    ) -> None:
        self.downloads.append((repo_id, patterns, out))
        for path in hf.matching(self.list_files(repo_id, repo_type, revision), patterns):
            target = out / path.path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(self.repos[repo_type][path.path])


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeHub:
    hub = FakeHub()
    monkeypatch.setattr(hf_command, "_make_hub", lambda: hub)
    return hub


def test_groups_name_archives_and_skip_parquet() -> None:
    srcs = hf.sources(("aia", "dates"))
    assert [s.repo_id for s in srcs] == ["chopbeck/chasm-swpc"]
    listing = [HubFile(p, len(d)) for p, d in REPO.items()]
    found = {f.path for f in hf.matching(listing, srcs[0].patterns)}
    assert found == {"README.md", "chasm_swpc_1112_dates.txt", "aia.tar"}
    everything = hf.sources(("dates", *hf.DATASET_GROUPS))[0].patterns
    assert not any(f.path.startswith("parquet/") for f in hf.matching(listing, everything))


def test_default_is_every_group_and_models_get_their_own_repos() -> None:
    srcs = hf.sources()
    assert [s.repo_id for s in srcs] == [
        "chopbeck/chasm-swpc",
        "chopbeck/chasm-swpc-971",
        "chopbeck/chasm-swpc-1112",
        "chopbeck/chasm-swpc-1407",
    ]
    assert srcs[2].subdir == "chasm_swpc_models/CHASM_SWPC_1112_model"


def test_unknown_group_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown group"):
        hf.sources(("nope",))


def test_group_of_paths() -> None:
    assert hf.group_of("aia.tar") == "aia"
    assert hf.group_of("chasm_swpc_971_dates.txt") == "dates"
    assert hf.group_of("sam_masks.tar") == "sam-masks"
    assert hf.group_of("parquet/x.parquet") is None


def test_dry_run_writes_nothing(fake: FakeHub, tmp_path: Path) -> None:
    out = tmp_path / "got"
    result = runner.invoke(
        app, ["hf", "download", "--only", "aia", "--out", str(out), "--dry-run", "--json"]
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)["data"]
    assert data["pendingFiles"] == 1 and data["pendingBytes"] == len(AIA)
    assert not out.exists() and fake.downloads == []


def test_download_unpacks_to_the_zenodo_layout_and_skips_what_is_done(
    fake: FakeHub, tmp_path: Path
) -> None:
    out = tmp_path / "got"
    args = ["hf", "download", "--only", "aia", "--out", str(out), "--yes", "--json"]
    first = runner.invoke(app, args)
    assert first.exit_code == 0, first.output
    assert (out / "aia/2017/193/2017-01-01.fits").read_bytes() == b"a" * 8
    assert not (out / "aia.tar").exists()  # unpacked, then removed
    assert not (out / "parquet").exists() and not (out / "drawings").exists()
    again = runner.invoke(app, args)
    assert json.loads(again.stdout)["data"]["pendingFiles"] == 0
    assert len(fake.downloads) == 1


def test_a_partly_unpacked_archive_is_fetched_again(fake: FakeHub, tmp_path: Path) -> None:
    (tmp_path / "aia").mkdir()  # folder without the marker: not trusted
    result = runner.invoke(
        app, ["hf", "download", "--only", "aia", "--out", str(tmp_path), "--yes"]
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "aia/2017/171/2017-01-01.fits").is_file()


def test_only_the_wanted_groups_are_fetched(fake: FakeHub, tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "hf",
            "download",
            "--only",
            "drawings",
            "--only",
            "dates",
            "--out",
            str(tmp_path),
            "--yes",
        ],
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "drawings/2017/a.jpg").is_file()
    assert (tmp_path / "chasm_swpc_1112_dates.txt").is_file()
    assert not (tmp_path / "aia").exists() and not (tmp_path / "sam_masks").exists()


def test_models_land_under_the_zenodo_models_folder(fake: FakeHub, tmp_path: Path) -> None:
    result = runner.invoke(
        app, ["hf", "download", "--only", "models", "--out", str(tmp_path), "--yes"]
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "chasm_swpc_models/CHASM_SWPC_1407_model/model.safetensors").is_file()


def test_a_broken_archive_fails_cleanly(
    fake: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(REPO, "drawings.tar", b"not a tar at all")
    result = runner.invoke(
        app, ["hf", "download", "--only", "drawings", "--out", str(tmp_path), "--yes"]
    )
    assert result.exit_code == 1 and "Cannot unpack drawings.tar" in result.output


def test_incomplete_download_exits_1(
    fake: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fake, "download", lambda *a, **k: None)
    result = runner.invoke(
        app, ["hf", "download", "--only", "dates", "--out", str(tmp_path), "--yes", "--json"]
    )
    assert result.exit_code == 1
    assert "chasm_swpc_1112_dates.txt" in json.loads(result.stdout)["data"]["failed"]


def test_missing_repo_and_bad_group(fake: FakeHub, tmp_path: Path) -> None:
    gone = runner.invoke(app, ["hf", "download", "--repo", "nobody/missing", "--yes"])
    assert gone.exit_code == 1 and "RepositoryNotFoundError" in gone.output
    bad = runner.invoke(app, ["hf", "download", "--only", "nope", "--yes"])
    assert bad.exit_code == 2


def test_list_groups(fake: FakeHub) -> None:
    result = runner.invoke(app, ["hf", "list", "--json"])
    assert result.exit_code == 0, result.output
    groups = {g["name"]: g for g in json.loads(result.stdout)["data"]["groups"]}
    assert groups["aia"]["files"] == 1 and groups["aia"]["sizeBytes"] == len(AIA)
    assert "other" in groups


def test_confirmation_is_needed_without_yes(fake: FakeHub, tmp_path: Path) -> None:
    result = runner.invoke(app, ["hf", "download", "--only", "aia", "--out", str(tmp_path)])
    assert result.exit_code != 0 and fake.downloads == []


def test_hf_token_never_reaches_the_output(
    fake: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    token = "hf_" + "A1b2C3d4E5" * 4
    monkeypatch.setenv("HF_TOKEN", token)

    def boom(*a: object, **k: object) -> None:
        raise hf.HubError(f"401 for Bearer {token} and {token}")

    monkeypatch.setattr(fake, "download", boom)
    result = runner.invoke(
        app, ["hf", "download", "--only", "aia", "--out", str(tmp_path), "--yes"]
    )
    assert result.exit_code == 1
    assert token not in result.output


def test_dry_run_warns_when_it_would_replace_a_folder(fake: FakeHub, tmp_path: Path) -> None:
    (tmp_path / "aia").mkdir()
    (tmp_path / "aia" / "x.fits").write_text("old")
    result = runner.invoke(
        app, ["hf", "download", "--only", "aia", "--dry-run", "--out", str(tmp_path)]
    )
    assert result.exit_code == 0
    assert "Replaces folders" in result.output
    assert "aia" in result.output


def test_explain_names_the_likely_cause_and_drops_the_request_id() -> None:
    from chasm.hf.hub import explain

    class RepositoryNotFoundError(Exception): ...

    msg = explain(
        "fetch model",
        "a/b",
        RepositoryNotFoundError("404 Client Error. (Request ID: Root=1-x)\n\nmore"),
    )
    assert "hf auth login" in msg and "Request ID" not in msg and "\n" not in msg
    assert (
        explain("list", "a/b", OSError("disk on fire\nmore"))
        == "Cannot list a/b: OSError: disk on fire"
    )
