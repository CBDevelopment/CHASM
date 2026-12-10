"""`chasm swpc`: listing, resumable download, PDF -> JPG. All HTTP is mocked (respx)."""

import io
import json
import sys
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
import respx
from typer.testing import CliRunner

from chasm import swpc
from chasm.cli import app

runner = CliRunner()
JPG = b"\xff\xd8\xff\xe0" + b"jpeg-body" * 50
OTHER_JPG = b"\xff\xd8\xff\xe0" + b"other-body" * 40


def _page(*names: str, extra: str = "") -> str:
    links = "\n".join(f'<tr><td><a href="{n}">{n}</a></td></tr>' for n in names)
    return f"<html><body><h1>Index</h1><a href='../'>Parent</a>{links}{extra}</body></html>"


def _pdf_bytes() -> bytes:
    pdfium = pytest.importorskip("pypdfium2")
    doc = pdfium.PdfDocument.new()
    doc.new_page(200, 100)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


@pytest.fixture
def ngdc() -> Iterator[respx.MockRouter]:
    """January 2017 has three drawings (one only as PDF); every other month is a 404."""
    base = swpc.month_url(2017, 1)
    with respx.mock(assert_all_called=False) as router:
        router.get(base).respond(
            text=_page(
                "boul_neutl_fd_20170101_0330.jpg",
                "boul_neutl_fd_20170102_0445.pdf",
                "boul_neutl_fd_20170102_0445.jpg",  # same time as JPG and PDF: JPG wins
                "boul_neutl_fd_20170103_0555.pdf",
                "notes.txt",
                "boul_neutl_fd_20170199_0000.jpg",  # not a real date
                extra=(
                    '<a href="https://evil.example/boul_neutl_fd_20170105_0100.jpg">x</a>'
                    '<a href="../../boul_neutl_fd_20160101_0000.jpg">old</a>'
                ),
            )
        )
        router.get(f"{base}boul_neutl_fd_20170101_0330.jpg").respond(content=JPG)
        router.get(f"{base}boul_neutl_fd_20170102_0445.jpg").respond(content=OTHER_JPG)
        router.get(f"{base}boul_neutl_fd_20170103_0555.pdf").respond(content=b"placeholder")
        router.get(url__startswith=swpc.BASE_URL).respond(404)
        yield router


def _gets(router: respx.MockRouter, suffix: str = "") -> int:
    return sum(
        1 for c in router.calls if c.request.method == "GET" and str(c.request.url).endswith(suffix)
    )


def test_parse_listing_keeps_only_exact_drawing_links_and_prefers_jpg() -> None:
    page = swpc.month_url(2017, 1)
    html = _page(
        "boul_neutl_fd_20170102_0445.pdf",
        "boul_neutl_fd_20170102_0445.jpg",
        "boul_neutl_fd_20170101_0330.jpg?x=1",
        "x/boul_neutl_fd_20170104_0000.jpg",
        "boul_neutl_fd_20170104_0000.jpg.bak",
        "evilboul_neutl_fd_20170104_0000.jpg",
        extra='<a href="https://elsewhere.example/boul_neutl_fd_20170105_0100.jpg">f</a>',
    )
    found = swpc.parse_listing(html, page)
    assert [d.name for d in found] == [
        "boul_neutl_fd_20170101_0330.jpg",
        "boul_neutl_fd_20170102_0445.jpg",
        "boul_neutl_fd_20170104_0000.jpg",
    ]
    assert found[0].url == page + "boul_neutl_fd_20170101_0330.jpg"
    assert found[0].day == "2017-01-01"


def test_list_json_and_table(ngdc: respx.MockRouter) -> None:
    result = runner.invoke(app, ["swpc", "list", "--year", "2017", "--delay", "0", "--json"])
    assert result.exit_code == 0, result.output
    doc = json.loads(result.stdout)
    assert doc["command"] == "swpc list"
    assert doc["data"]["total"] == 3
    assert doc["data"]["months"] == [{"month": 1, "files": 3}]
    assert [f["kind"] for f in doc["data"]["files"]] == ["jpg", "jpg", "pdf"]

    human = runner.invoke(app, ["swpc", "list", "--year", "2017", "--delay", "0"])
    assert human.exit_code == 0, human.output
    assert "3 drawing(s) in 2017" in human.stdout
    assert "chasm swpc download --year 2017" in human.stdout


def test_requests_identify_the_tool_and_nobody_else(ngdc: respx.MockRouter) -> None:
    runner.invoke(app, ["swpc", "list", "--year", "2017", "--delay", "0"])
    agents = {c.request.headers["user-agent"] for c in ngdc.calls}
    assert len(agents) == 1
    agent = agents.pop()
    assert agent.startswith("chasm-cli/")
    assert "@" not in agent


def test_missing_pdf_extra_stops_before_any_file_is_fetched(
    ngdc: respx.MockRouter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "pypdfium2", None)  # the PDF-only day needs conversion
    args = ["swpc", "download", "--year", "2017", "-o", str(tmp_path), "--delay", "0", "--json"]
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert "pypdfium2" in result.stderr
    assert "uv sync --extra swpc" in result.stderr
    assert not (tmp_path / "2017").exists()
    assert _gets(ngdc, ".jpg") + _gets(ngdc, ".pdf") == 0  # nothing was fetched before the check


def test_download_and_rerun(ngdc: respx.MockRouter, tmp_path: Path) -> None:
    pdfium = pytest.importorskip("pypdfium2")
    assert pdfium
    ngdc.get(f"{swpc.month_url(2017, 1)}boul_neutl_fd_20170103_0555.pdf").respond(
        content=_pdf_bytes()
    )
    args = ["swpc", "download", "--year", "2017", "-o", str(tmp_path), "--delay", "0", "--json"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)["data"]
    assert (data["found"], data["downloaded"], data["skipped"], data["failed"]) == (3, 3, 0, 0)
    year = tmp_path / "2017"
    assert sorted(p.name for p in year.iterdir()) == [
        "boul_neutl_fd_20170101_0330.jpg",
        "boul_neutl_fd_20170102_0445.jpg",
        "boul_neutl_fd_20170103_0555.jpg",
    ]
    assert (year / "boul_neutl_fd_20170102_0445.jpg").read_bytes() == OTHER_JPG
    assert (year / "boul_neutl_fd_20170103_0555.jpg").read_bytes()[:2] == b"\xff\xd8"
    assert not list(year.glob("*.pdf")) and not list(year.glob("*.part"))

    before = _gets(ngdc, ".jpg") + _gets(ngdc, ".pdf")
    again = runner.invoke(app, args)
    assert again.exit_code == 0, again.output
    data = json.loads(again.stdout)["data"]
    assert (data["downloaded"], data["skipped"]) == (0, 3)
    assert _gets(ngdc, ".jpg") + _gets(ngdc, ".pdf") == before  # no file was requested again


def test_no_convert_keeps_the_pdf(ngdc: respx.MockRouter, tmp_path: Path) -> None:
    ngdc.get(f"{swpc.month_url(2017, 1)}boul_neutl_fd_20170103_0555.pdf").respond(
        content=b"%PDF-1.4 tiny"
    )
    result = runner.invoke(
        app,
        ["swpc", "download", "--year", "2017", "-o", str(tmp_path), "--delay", "0", "--no-convert"],
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "2017" / "boul_neutl_fd_20170103_0555.pdf").read_bytes() == b"%PDF-1.4 tiny"


def test_dry_run_reads_the_listing_but_fetches_no_file(
    ngdc: respx.MockRouter, tmp_path: Path
) -> None:
    result = runner.invoke(
        app,
        ["swpc", "download", "--year", "2017", "-o", str(tmp_path), "--delay", "0", "-n", "--json"],
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)["data"]
    assert data["dryRun"] is True and data["toDownload"] == 3 and data["downloaded"] == 0
    assert {i["status"] for i in data["items"]} == {"planned"}
    assert _gets(ngdc, ".jpg") + _gets(ngdc, ".pdf") == 0
    assert not tmp_path.joinpath("2017").exists()


def test_limit_takes_the_first_drawings(ngdc: respx.MockRouter, tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        ["swpc", "download", "--year", "2017", "-o", str(tmp_path), "--delay", "0", "--limit", "1"],
    )
    assert result.exit_code == 0, result.output
    assert [p.name for p in (tmp_path / "2017").iterdir()] == ["boul_neutl_fd_20170101_0330.jpg"]


def test_resume_uses_a_range_request(ngdc: respx.MockRouter, tmp_path: Path) -> None:
    year = tmp_path / "2017"
    year.mkdir()
    (year / "boul_neutl_fd_20170101_0330.jpg.part").write_bytes(JPG[:100])
    url = f"{swpc.month_url(2017, 1)}boul_neutl_fd_20170101_0330.jpg"
    seen: list[str | None] = []

    def partial(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("range"))
        return httpx.Response(
            206,
            content=JPG[100:],
            headers={"content-range": f"bytes 100-{len(JPG) - 1}/{len(JPG)}"},
        )

    ngdc.get(url).mock(side_effect=partial)
    result = runner.invoke(
        app,
        ["swpc", "download", "--year", "2017", "-o", str(tmp_path), "--delay", "0", "--limit", "1"],
    )
    assert result.exit_code == 0, result.output
    assert seen == ["bytes=100-"]
    assert (year / "boul_neutl_fd_20170101_0330.jpg").read_bytes() == JPG


def test_a_server_that_ignores_range_restarts_the_file(
    ngdc: respx.MockRouter, tmp_path: Path
) -> None:
    year = tmp_path / "2017"
    year.mkdir()
    (year / "boul_neutl_fd_20170101_0330.jpg.part").write_bytes(b"stale-garbage")
    result = runner.invoke(
        app,
        ["swpc", "download", "--year", "2017", "-o", str(tmp_path), "--delay", "0", "--limit", "1"],
    )
    assert result.exit_code == 0, result.output
    assert (year / "boul_neutl_fd_20170101_0330.jpg").read_bytes() == JPG


def test_a_failed_file_is_reported_and_the_rest_continue(
    ngdc: respx.MockRouter, tmp_path: Path
) -> None:
    base = swpc.month_url(2017, 1)
    ngdc.get(f"{base}boul_neutl_fd_20170101_0330.jpg").respond(500)
    result = runner.invoke(
        app,
        [
            "swpc", "download", "--year", "2017", "-o", str(tmp_path), "--delay", "0",
            "--limit", "2", "--json",
        ],
    )  # fmt: skip
    assert result.exit_code == 1
    data = json.loads(result.stdout)["data"]  # stdout still one document
    assert (data["downloaded"], data["failed"]) == (1, 1)
    assert "failed: boul_neutl_fd_20170101_0330.jpg" in result.stderr
    assert (tmp_path / "2017" / "boul_neutl_fd_20170102_0445.jpg").is_file()
    assert not list((tmp_path / "2017").glob("*0330*"))


def test_truncated_and_non_image_bodies_are_not_kept(tmp_path: Path) -> None:
    url = "https://files.example/boul_neutl_fd_20170101_0330.jpg"
    with respx.mock() as router:
        router.get(url).respond(content=JPG, headers={"content-length": str(len(JPG) + 10)})
        with swpc.make_client() as client, pytest.raises(swpc.SwpcError, match="Incomplete"):
            swpc.download.fetch_file(client, url, tmp_path / "a.jpg", kind="jpg")
    with respx.mock() as router:
        router.get(url).respond(content=b"<html>Service unavailable</html>")
        with swpc.make_client() as client, pytest.raises(swpc.SwpcError, match="not a JPG"):
            swpc.download.fetch_file(client, url, tmp_path / "b.jpg", kind="jpg")
    assert not list(tmp_path.iterdir())


def test_416_discards_the_stale_part_and_refetches(tmp_path: Path) -> None:
    url = "https://files.example/boul_neutl_fd_20170101_0330.jpg"
    dest = tmp_path / "a.jpg"
    (tmp_path / "a.jpg.part").write_bytes(b"x" * 5000)
    with respx.mock() as router:
        route = router.get(url)
        route.side_effect = [httpx.Response(416), httpx.Response(200, content=JPG)]
        with swpc.make_client() as client:
            swpc.download.fetch_file(client, url, dest, kind="jpg")
    assert dest.read_bytes() == JPG


def test_throttle_spaces_requests() -> None:
    now = [100.0]
    slept: list[float] = []

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    throttle = swpc.Throttle(2.0, sleep=sleep, clock=lambda: now[0])
    throttle.wait()  # the first request is not delayed
    now[0] += 0.5
    throttle.wait()
    assert slept == [pytest.approx(1.5)]
    throttle.wait()
    assert slept == [pytest.approx(1.5), pytest.approx(2.0)]


def test_a_month_page_error_fails_the_command_on_stderr(tmp_path: Path) -> None:
    with respx.mock(assert_all_called=False) as router:
        router.get(url__startswith=swpc.BASE_URL).respond(503)
        result = runner.invoke(
            app, ["swpc", "download", "--year", "2017", "-o", str(tmp_path), "--delay", "0"]
        )
    assert result.exit_code == 1
    assert "Could not list" in result.stderr
    assert result.stdout.strip() == ""


def test_convert_pdf_renders_a_jpg(tmp_path: Path) -> None:
    pdf = tmp_path / "d.pdf"
    pdf.write_bytes(_pdf_bytes())
    jpg = swpc.convert_pdf(pdf, tmp_path / "d.jpg")
    assert jpg.read_bytes()[:2] == b"\xff\xd8"
    assert not list(tmp_path.glob("*.part"))
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF-1.4 not really")
    with pytest.raises(swpc.SwpcError):
        swpc.convert_pdf(bad, tmp_path / "bad.jpg")
    assert not (tmp_path / "bad.jpg").exists()


def test_groups_are_help_when_bare() -> None:
    result = runner.invoke(app, ["swpc"])
    assert result.exit_code == 0 and "download" in result.stdout
