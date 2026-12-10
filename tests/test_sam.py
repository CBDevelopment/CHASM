from collections.abc import Iterator
from pathlib import Path

import pytest
import respx
from pytest import MonkeyPatch
from typer.testing import CliRunner

from chasm import sam
from chasm.cli import app
from chasm.commands import sam as sam_cmd

runner = CliRunner()
BODY = b"x" * 5000
README = f"""
- **`default` or `vit_h`: [ViT-H SAM model.]({sam.BASE_URL}/sam_vit_h_4b8939.pth)**
- `vit_l`: [ViT-L SAM model.]({sam.BASE_URL}/sam_vit_l_0b3195.pth)
- `vit_b`: [ViT-B SAM model.]({sam.BASE_URL}/sam_vit_b_01ec64.pth)
- unrelated [link](https://example.com/sam_vit_x_abc123.pth)
"""
CATALOG = sam.parse_catalog(README)
VIT_B = sam.find_checkpoint("vit_b", CATALOG)


@pytest.fixture
def api() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False) as router:
        router.get(sam.CATALOG_URL).respond(text=README)
        for c in CATALOG:
            router.head(c.url).respond(headers={"content-length": str(len(BODY))})
        router.get(VIT_B.url).respond(content=BODY)
        yield router


def test_parse_catalog_orders_and_ignores_foreign_links() -> None:
    assert [c.key for c in CATALOG] == ["vit_b", "vit_l", "vit_h"]
    assert VIT_B.filename == "sam_vit_b_01ec64.pth"
    assert VIT_B.description == "ViT-B SAM model"


def test_find_checkpoint_aliases() -> None:
    assert sam.find_checkpoint("b", CATALOG) is VIT_B
    assert sam.find_checkpoint("ViT-B", CATALOG) is VIT_B
    assert sam.find_checkpoint(VIT_B.filename, CATALOG) is VIT_B
    with pytest.raises(sam.SamError):
        sam.find_checkpoint("vit_x", CATALOG)


def test_catalog_is_scraped_not_hardcoded(api: respx.MockRouter) -> None:
    new = f"{sam.BASE_URL}/sam_vit_z_123abc.pth"
    api.get(sam.CATALOG_URL).respond(text=f"[New model]({new})")
    api.head(new).respond(headers={"content-length": "1"})
    result = runner.invoke(app, ["sam", "list"])
    assert result.exit_code == 0, result.output
    assert "sam_vit_z_123abc.pth" in result.output
    assert "sam_vit_b_01ec64.pth" not in result.output


def test_list_recommends(api: respx.MockRouter) -> None:
    result = runner.invoke(app, ["sam", "list"])
    assert result.exit_code == 0, result.output
    for c in CATALOG:
        assert c.filename in result.output
    assert "local" in result.output
    assert "otherwise" in result.output


def test_list_falls_back_when_catalog_unreachable() -> None:
    with respx.mock() as router:
        router.get(sam.CATALOG_URL).respond(status_code=500)
        for c in sam.FALLBACK_CHECKPOINTS:
            router.head(c.url).respond(status_code=500)
        result = runner.invoke(app, ["sam", "list"])
    assert result.exit_code == 0, result.output
    assert "Could not fetch" in result.output
    assert "sam_vit_b_01ec64.pth" in result.output


def test_download_and_skip(api: respx.MockRouter, tmp_path: Path) -> None:
    result = runner.invoke(app, ["sam", "download", "vit_b", "-o", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert (tmp_path / VIT_B.filename).read_bytes() == BODY
    assert not (tmp_path / f"{VIT_B.filename}.part").exists()

    gets_before = len(
        [c for c in api.calls if c.request.method == "GET" and c.request.url == VIT_B.url]
    )
    again = runner.invoke(app, ["sam", "download", "vit_b", "-o", str(tmp_path)])
    assert again.exit_code == 0
    assert "skip" in again.output
    assert (
        len([c for c in api.calls if c.request.method == "GET" and c.request.url == VIT_B.url])
        == gets_before
    )


def test_download_resumes(api: respx.MockRouter, tmp_path: Path) -> None:
    (tmp_path / f"{VIT_B.filename}.part").write_bytes(BODY[:2000])
    api.get(VIT_B.url).respond(status_code=206, content=BODY[2000:])
    result = runner.invoke(app, ["sam", "download", "vit_b", "-o", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert (tmp_path / VIT_B.filename).read_bytes() == BODY


def test_download_unknown_name(api: respx.MockRouter, tmp_path: Path) -> None:
    result = runner.invoke(app, ["sam", "download", "nope", "-o", str(tmp_path)])
    assert result.exit_code == 1


def test_download_without_name_non_interactive_fails(api: respx.MockRouter, tmp_path: Path) -> None:
    result = runner.invoke(app, ["sam", "download", "-o", str(tmp_path)])
    assert result.exit_code == 1
    assert "Name a checkpoint" in result.output


def test_download_menu_pick(
    api: respx.MockRouter, tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    seen: dict[str, int | None] = {}

    def fake_select(
        catalog: list[sam.Checkpoint], sizes: dict[str, int | None]
    ) -> sam.Checkpoint | None:
        seen.update(sizes)
        return next(c for c in catalog if c.key == "vit_b")

    monkeypatch.setattr(sam_cmd, "_is_interactive", lambda: True)
    monkeypatch.setattr(sam_cmd, "_select", fake_select)
    result = runner.invoke(app, ["sam", "download", "-o", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert seen["vit_h"] == len(BODY)
    assert (tmp_path / VIT_B.filename).read_bytes() == BODY


def test_download_menu_cancel(
    api: respx.MockRouter, tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    monkeypatch.setattr(sam_cmd, "_is_interactive", lambda: True)
    monkeypatch.setattr(sam_cmd, "_select", lambda catalog, sizes: None)
    result = runner.invoke(app, ["sam", "download", "-o", str(tmp_path)])
    assert result.exit_code == 1
    assert not list(tmp_path.iterdir())
