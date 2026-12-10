import hashlib
import io
import os
import tarfile
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
import respx
from typer.testing import CliRunner

from chasm import zenodo
from chasm.cli import app
from chasm.zenodo import download as zenodo_download

runner = CliRunner()
RECORD = "123"
README = b"# hello\n"


def _tarball(members: dict[str, bytes] | None = None) -> bytes:
    members = members or {"inner/data.txt": b"payload"}
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, payload in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


TARBALL = _tarball()


def _entry(key: str, body: bytes) -> dict[str, object]:
    return {
        "key": key,
        "size": len(body),
        "checksum": "md5:" + hashlib.md5(body).hexdigest(),
        "links": {"self": f"{zenodo.API_BASE}/records/{RECORD}/files/{key}/content"},
    }


@pytest.fixture
def api() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False) as router:
        router.get(f"{zenodo.API_BASE}/records/{RECORD}").respond(
            json={
                "id": int(RECORD),
                "metadata": {"title": "Test record"},
                "files": [_entry("README.md", README), _entry("bundle.tar.gz", TARBALL)],
            }
        )
        router.get(f"{zenodo.API_BASE}/records/{RECORD}/files/README.md/content").respond(
            content=README
        )
        router.get(f"{zenodo.API_BASE}/records/{RECORD}/files/bundle.tar.gz/content").respond(
            content=TARBALL
        )
        yield router


def test_list(api: respx.MockRouter) -> None:
    result = runner.invoke(app, ["zenodo", "list", "-r", RECORD])
    assert result.exit_code == 0, result.output
    assert "README.md" in result.output
    assert "bundle.tar.gz" in result.output


def test_download_pattern_and_extract(api: respx.MockRouter, tmp_path: Path) -> None:
    result = runner.invoke(
        app, ["zenodo", "download", "*.tar.gz", "-r", RECORD, "-o", str(tmp_path)]
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "bundle.tar.gz").read_bytes() == TARBALL
    assert (tmp_path / "bundle" / "inner" / "data.txt").read_bytes() == b"payload"
    assert not (tmp_path / "README.md").exists()


def test_download_skips_existing(api: respx.MockRouter, tmp_path: Path) -> None:
    (tmp_path / "README.md").write_bytes(README)
    result = runner.invoke(
        app, ["zenodo", "download", "README.md", "-r", RECORD, "-o", str(tmp_path)]
    )
    assert result.exit_code == 0, result.output
    assert "already present" in result.output


def test_unknown_pattern_errors(api: respx.MockRouter, tmp_path: Path) -> None:
    result = runner.invoke(app, ["zenodo", "download", "nope*", "-r", RECORD, "-o", str(tmp_path)])
    assert result.exit_code == 1
    assert "No file matches" in result.output


def test_rerun_skips_extraction(api: respx.MockRouter, tmp_path: Path) -> None:
    args = ["zenodo", "download", "*.tar.gz", "-r", RECORD, "-o", str(tmp_path)]
    runner.invoke(app, args)
    (tmp_path / "bundle" / "inner" / "data.txt").unlink()
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "already extracted" in result.output
    assert not (tmp_path / "bundle" / "inner" / "data.txt").exists()


def test_no_extract(api: respx.MockRouter, tmp_path: Path) -> None:
    result = runner.invoke(
        app, ["zenodo", "download", "*.tar.gz", "--no-extract", "-r", RECORD, "-o", str(tmp_path)]
    )
    assert result.exit_code == 0, result.output
    assert not (tmp_path / "bundle").exists()


def test_all_files_asks_first(api: respx.MockRouter, tmp_path: Path, interactive: None) -> None:
    result = runner.invoke(
        app, ["zenodo", "download", "-r", RECORD, "-o", str(tmp_path)], input="n\n"
    )
    assert result.exit_code == 1
    assert "Download all 2 file(s)" in result.output
    assert not (tmp_path / "README.md").exists()


def test_all_files_with_yes(api: respx.MockRouter, tmp_path: Path) -> None:
    result = runner.invoke(app, ["zenodo", "download", "-y", "-r", RECORD, "-o", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "README.md").read_bytes() == README
    assert (tmp_path / "bundle" / "inner" / "data.txt").exists()


def test_resume_uses_range(tmp_path: Path) -> None:
    body = b"0123456789"
    rf = zenodo.RecordFile(
        "f.bin", len(body), "md5:" + hashlib.md5(body).hexdigest(), "https://x/f"
    )
    (tmp_path / "f.bin.part").write_bytes(body[:4])
    with respx.mock() as router:
        route = router.get("https://x/f").respond(206, content=body[4:])
        with httpx.Client() as client:
            path = zenodo.download_file(client, rf, tmp_path)
    assert route.calls.last.request.headers["Range"] == "bytes=4-"
    assert path.read_bytes() == body


def test_checksum_mismatch_removes_part(tmp_path: Path) -> None:
    rf = zenodo.RecordFile("f.bin", 3, "md5:" + "0" * 32, "https://x/f")
    with respx.mock() as router, httpx.Client() as client:
        router.get("https://x/f").respond(content=b"abc")
        with pytest.raises(zenodo.ZenodoError, match="Checksum mismatch"):
            zenodo.download_file(client, rf, tmp_path)
    assert not (tmp_path / "f.bin.part").exists()


def test_is_complete_uses_verified_marker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    body = b"hello"
    rf = zenodo.RecordFile(
        "f.bin", len(body), "md5:" + hashlib.md5(body).hexdigest(), "https://x/f"
    )
    path = tmp_path / "f.bin"
    path.write_bytes(body)
    assert zenodo.is_complete(path, rf)  # first check hashes and writes the marker

    calls: list[Path] = []
    real = zenodo.file_checksum

    def counting(p: Path, algorithm: str = "md5") -> str:
        calls.append(p)
        return real(p, algorithm)

    monkeypatch.setattr(zenodo_download, "file_checksum", counting)
    assert zenodo.is_complete(path, rf)
    assert calls == []  # unchanged file: no re-hash
    assert zenodo.is_complete(path, rf, recheck=True)
    assert calls == [path]  # forced re-hash


def test_modified_file_is_rehashed(tmp_path: Path) -> None:
    body = b"hello"
    rf = zenodo.RecordFile(
        "f.bin", len(body), "md5:" + hashlib.md5(body).hexdigest(), "https://x/f"
    )
    path = tmp_path / "f.bin"
    path.write_bytes(body)
    assert zenodo.is_complete(path, rf)
    path.write_bytes(b"HELLO")  # same size, different content, new mtime
    os.utime(path, ns=(0, path.stat().st_mtime_ns + 1_000_000))
    assert not zenodo.is_complete(path, rf)


def test_archives_with_same_paths_do_not_mix(tmp_path: Path) -> None:
    a = tmp_path / "aia.tar.gz"
    b = tmp_path / "drawings.tar.gz"
    a.write_bytes(_tarball({"2017/131/x.fits": b"a"}))
    b.write_bytes(_tarball({"2017/x.jpg": b"b"}))
    assert zenodo.extract(a) == tmp_path / "aia"
    assert zenodo.extract(b) == tmp_path / "drawings"
    assert (tmp_path / "aia" / "2017" / "131" / "x.fits").exists()
    assert (tmp_path / "drawings" / "2017" / "x.jpg").exists()
    assert not (tmp_path / "2017").exists()


def test_matching_single_top_folder_is_not_doubled(tmp_path: Path) -> None:
    a = tmp_path / "tool_selections.tar.gz"
    a.write_bytes(_tarball({"tool_selections/2017/x.npz": b"x"}))
    zenodo.extract(a)
    assert (tmp_path / "tool_selections" / "2017" / "x.npz").exists()
    assert not (tmp_path / "tool_selections" / "tool_selections").exists()


def test_other_single_top_folder_is_kept(tmp_path: Path) -> None:
    a = tmp_path / "chasm_swpc_1407_input_masks.tar.gz"
    a.write_bytes(_tarball({"512/x.npy": b"x"}))
    zenodo.extract(a)
    assert (tmp_path / "chasm_swpc_1407_input_masks" / "512" / "x.npy").exists()


def test_failed_extraction_leaves_nothing(tmp_path: Path) -> None:
    a = tmp_path / "broken.tar.gz"
    a.write_bytes(b"not an archive")
    with pytest.raises(zenodo.ZenodoError):
        zenodo.extract(a)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["broken.tar.gz"]


def test_old_marker_triggers_reextract(tmp_path: Path) -> None:
    a = tmp_path / "bundle.tar.gz"
    a.write_bytes(TARBALL)
    rf = zenodo.RecordFile("bundle.tar.gz", len(TARBALL), _entry("x", TARBALL)["checksum"], "u")  # type: ignore[arg-type]
    (tmp_path / ".bundle.tar.gz.extracted").write_text(rf.checksum)  # v1 marker format
    (tmp_path / "bundle").mkdir()
    assert not zenodo.is_extracted(a, rf)
    zenodo.extract(a, rf)
    assert zenodo.is_extracted(a, rf)


def test_tar_ending_in_npz_is_unpacked_as_tar(tmp_path: Path) -> None:
    """A tar whose last member is a .npz ends like a zip; it must still unpack as a tar."""
    import numpy as np

    inner = tmp_path / "src" / "2017"
    inner.mkdir(parents=True)
    for name in ("a.npz", "b.npz"):
        np.savez(inner / name, x=np.arange(4))
    archive = tmp_path / "sel.tar"
    with tarfile.open(archive, "w") as tf:
        tf.add(inner / "a.npz", "2017/a.npz")
        tf.add(inner / "b.npz", "2017/b.npz")
    target = zenodo.extract(archive)
    assert sorted(p.name for p in (target / "2017").iterdir()) == ["a.npz", "b.npz"]
