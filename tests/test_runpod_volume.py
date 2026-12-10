# ruff: noqa: N803  (the fake mirrors boto3's CamelCase keyword arguments)
import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("boto3")

from botocore.exceptions import (
    ClientError,
    EndpointConnectionError,
    NoCredentialsError,
)

from chasm.compute import ComputeError, JobState
from chasm.compute.runpod import volume
from chasm.compute.runpod.volume import VolumeStore, make_s3_client

VOLUME = "vol123"
JOB = "20261209-0142-sam-a1b2c3"


def client_error(code: str, operation: str = "GetObject") -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": "boom"}}, operation)


class FakeBody:
    def __init__(self, data: bytes) -> None:
        self._data = data
        self.closed = False

    def read(self) -> bytes:
        return self._data

    def iter_chunks(self, chunk_size: int) -> Any:
        for i in range(0, len(self._data), chunk_size):
            yield self._data[i : i + chunk_size]

    def close(self) -> None:
        self.closed = True


class FakeS3:
    """Just enough of the boto3 S3 client: list/head/get over an in-memory bucket."""

    def __init__(
        self,
        objects: dict[str, bytes],
        *,
        page_size: int = 1000,
        honor_delimiter: bool = True,
        honor_range: bool = True,
        lie_about_size: bool = False,
    ) -> None:
        self.objects = objects
        self.page_size = page_size
        self.honor_delimiter = honor_delimiter
        self.honor_range = honor_range
        self.lie_about_size = lie_about_size
        self.gets: list[tuple[str, str | None]] = []
        self.list_calls = 0

    def _check_bucket(self, bucket: str) -> None:
        if bucket != VOLUME:
            raise client_error("NoSuchBucket", "ListObjectsV2")

    def list_objects_v2(self, **kw: Any) -> dict[str, Any]:
        self._check_bucket(kw["Bucket"])
        self.list_calls += 1
        prefix, delimiter = kw["Prefix"], kw.get("Delimiter")
        entries: list[tuple[str, str]] = []  # (kind, name)
        seen: set[str] = set()
        for key in sorted(self.objects):
            if not key.startswith(prefix):
                continue
            rest = key[len(prefix) :]
            if delimiter and self.honor_delimiter and delimiter in rest:
                common = prefix + rest.split(delimiter)[0] + delimiter
                if common not in seen:
                    seen.add(common)
                    entries.append(("prefix", common))
            else:
                entries.append(("key", key))
        start = int(kw.get("ContinuationToken", 0))
        page = entries[start : start + self.page_size]
        resp: dict[str, Any] = {
            "CommonPrefixes": [{"Prefix": n} for kind, n in page if kind == "prefix"],
            "Contents": [
                {"Key": n, "Size": len(self.objects[n])} for kind, n in page if kind == "key"
            ],
            "IsTruncated": start + self.page_size < len(entries),
        }
        if resp["IsTruncated"]:
            resp["NextContinuationToken"] = str(start + self.page_size)
        return resp

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        self._check_bucket(Bucket)
        if Key not in self.objects:
            raise client_error("404", "HeadObject")
        return {"ContentLength": len(self.objects[Key])}

    def get_object(self, *, Bucket: str, Key: str, Range: str | None = None) -> dict[str, Any]:
        self._check_bucket(Bucket)
        self.gets.append((Key, Range))
        if Key not in self.objects:
            raise client_error("NoSuchKey")
        data = self.objects[Key]
        resp: dict[str, Any] = {}
        if Range and self.honor_range:
            lo, hi = Range.removeprefix("bytes=").split("-")
            data = data[int(lo) : int(hi) + 1]
            resp["ContentRange"] = f"bytes {lo}-{hi}/{len(self.objects[Key])}"
        if self.lie_about_size:
            data = data[: len(data) // 2]
        resp["Body"] = FakeBody(data)
        return resp


def status_body(state: str = "running", **extra: Any) -> bytes:
    payload = {
        "job_id": JOB,
        "state": state,
        "command": "chasm sam process-swpc",
        "exit_code": None,
        "started_at": "2026-12-09T01:42:00+00:00",
        "finished_at": None,
        "detail": None,
        **extra,
    }
    return json.dumps(payload).encode()


def job_objects() -> dict[str, bytes]:
    return {
        f"jobs/{JOB}/status.json": status_body("succeeded", exit_code=0),
        f"jobs/{JOB}/log.txt": b"line1\nline2\n",
        f"jobs/{JOB}/outputs/2017/a-SAM_masks.npz": b"A" * 10,
        f"jobs/{JOB}/outputs/b-SAM_masks.npz": b"B" * 3_000_000,
    }


def store(fake: FakeS3) -> VolumeStore:
    return VolumeStore(fake, VOLUME)


# ---- client ---------------------------------------------------------------------------


def test_make_s3_client_uses_lowercase_endpoint_and_path_style() -> None:
    client = make_s3_client("EU-RO-1", "user_x", "rps_y")
    assert client.meta.endpoint_url == "https://s3api-eu-ro-1.runpod.io/"
    assert client.meta.region_name == "EU-RO-1"
    assert client.meta.config.s3["addressing_style"] == "path"


# ---- status ---------------------------------------------------------------------------


def test_read_status_missing_returns_none() -> None:
    assert store(FakeS3({})).read_status(JOB) is None


def test_read_status_parses() -> None:
    st = store(FakeS3(job_objects())).read_status(JOB)
    assert st is not None
    assert st.state is JobState.SUCCEEDED
    assert st.exit_code == 0
    assert st.started_at is not None


def test_read_status_malformed_raises() -> None:
    fake = FakeS3({f"jobs/{JOB}/status.json": b"not json"})
    with pytest.raises(ComputeError, match="Malformed"):
        store(fake).read_status(JOB)


# ---- log ------------------------------------------------------------------------------


def test_read_log_full_and_missing() -> None:
    assert store(FakeS3(job_objects())).read_log(JOB) == "line1\nline2\n"
    assert store(FakeS3({})).read_log(JOB) == ""
    assert store(FakeS3({})).read_log(JOB, tail=5) == ""


def test_read_log_tail_small_file() -> None:
    fake = FakeS3({f"jobs/{JOB}/log.txt": b"a\nb\nc\nd\n"})
    assert store(fake).read_log(JOB, tail=2) == "c\nd\n"
    assert store(fake).read_log(JOB, tail=50) == "a\nb\nc\nd\n"


def test_read_log_tail_big_file_fetches_only_last_chunk() -> None:
    lines = [f"line {i:06d}" for i in range(200_000)]  # ~2.6 MB
    body = ("\n".join(lines) + "\n").encode()
    fake = FakeS3({f"jobs/{JOB}/log.txt": body})
    out = store(fake).read_log(JOB, tail=3)
    assert out == "line 199997\nline 199998\nline 199999\n"
    (_, rng) = fake.gets[-1]
    assert rng is not None
    lo, hi = rng.removeprefix("bytes=").split("-")
    assert int(hi) - int(lo) + 1 <= volume.TAIL_CHUNK  # didn't download the whole log


def test_read_log_tail_grows_window_when_lines_are_long() -> None:
    long_line = "x" * (volume.TAIL_CHUNK + 10)
    body = f"first\n{long_line}\nlast\n".encode()
    fake = FakeS3({f"jobs/{JOB}/log.txt": body})
    out = store(fake).read_log(JOB, tail=2)
    assert out == f"{long_line}\nlast\n"


def test_read_log_tail_when_server_ignores_range() -> None:
    body = ("\n".join(f"l{i}" for i in range(500_000)) + "\n").encode()
    fake = FakeS3({f"jobs/{JOB}/log.txt": body}, honor_range=False)
    assert store(fake).read_log(JOB, tail=2) == "l499998\nl499999\n"


# ---- listing --------------------------------------------------------------------------


def _many_jobs(n: int) -> dict[str, bytes]:
    objs = {f"jobs/2026120{i}-0000-sam-aaaaaa/status.json": b"{}" for i in range(1, n + 1)}
    objs["other/readme.txt"] = b"x"
    objs["data/drawings/x.png"] = b"x"
    return objs


def test_list_job_ids_paginates_newest_first() -> None:
    fake = FakeS3(_many_jobs(5), page_size=2)
    ids = store(fake).list_job_ids()
    assert ids == [f"2026120{i}-0000-sam-aaaaaa" for i in range(5, 0, -1)]
    assert fake.list_calls >= 3


def test_list_job_ids_without_delimiter_support() -> None:
    fake = FakeS3(_many_jobs(3), honor_delimiter=False, page_size=2)
    assert store(fake).list_job_ids() == [f"2026120{i}-0000-sam-aaaaaa" for i in (3, 2, 1)]


def test_list_artifacts_only_outputs() -> None:
    objs = job_objects()
    objs[f"jobs/{JOB}/outputs/"] = b""  # directory placeholder
    objs["jobs/other-job/outputs/z.npz"] = b"zzz"
    arts = store(FakeS3(objs, page_size=1)).list_artifacts(JOB)
    assert arts == [
        (f"jobs/{JOB}/outputs/2017/a-SAM_masks.npz", 10),
        (f"jobs/{JOB}/outputs/b-SAM_masks.npz", 3_000_000),
    ]


# ---- download -------------------------------------------------------------------------


def test_download_job_writes_everything(tmp_path: Path) -> None:
    fake = FakeS3(job_objects())
    progress: list[int] = []
    paths = store(fake).download_job(JOB, tmp_path, progress.append)

    root = tmp_path / JOB
    assert (root / "outputs" / "2017" / "a-SAM_masks.npz").read_bytes() == b"A" * 10
    assert (root / "outputs" / "b-SAM_masks.npz").read_bytes() == b"B" * 3_000_000
    assert (root / "log.txt").read_text() == "line1\nline2\n"
    assert json.loads((root / "status.json").read_text())["state"] == "succeeded"
    assert not list(root.rglob("*.part"))
    assert sorted(paths) == sorted(p for p in root.rglob("*") if p.is_file())
    assert sum(progress) == sum(len(v) for v in job_objects().values())


def test_download_job_skips_complete_artifacts_but_refreshes_status(tmp_path: Path) -> None:
    objs = job_objects()
    store(FakeS3(objs)).download_job(JOB, tmp_path)

    objs[f"jobs/{JOB}/log.txt"] = b"line1\nline2\nline3\n"  # job kept logging
    fake = FakeS3(objs)
    progress: list[int] = []
    store(fake).download_job(JOB, tmp_path, progress.append)

    fetched = {key for key, _ in fake.gets}
    assert f"jobs/{JOB}/outputs/b-SAM_masks.npz" not in fetched  # unchanged: skipped
    assert f"jobs/{JOB}/log.txt" in fetched
    assert (tmp_path / JOB / "log.txt").read_text().endswith("line3\n")
    assert sum(progress) == sum(len(v) for v in objs.values())  # skipped bytes still counted


def test_download_job_replaces_artifact_with_wrong_size(tmp_path: Path) -> None:
    objs = job_objects()
    stale = tmp_path / JOB / "outputs" / "b-SAM_masks.npz"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"truncated")
    (tmp_path / JOB / "outputs" / "b-SAM_masks.npz.part").write_bytes(b"junk")

    store(FakeS3(objs)).download_job(JOB, tmp_path)
    assert stale.read_bytes() == b"B" * 3_000_000
    assert not stale.with_name(stale.name + ".part").exists()


def test_download_job_rejects_path_traversal(tmp_path: Path) -> None:
    objs = job_objects()
    objs[f"jobs/{JOB}/outputs/../../evil.txt"] = b"pwned"
    dest = tmp_path / "dl"
    with pytest.raises(ComputeError, match="unsafe"):
        store(FakeS3(objs)).download_job(JOB, dest)
    assert not (tmp_path / "evil.txt").exists()
    assert not (dest / "evil.txt").exists()


@pytest.mark.parametrize("name", ["outputs/..\\evil.txt", "outputs//abs.txt", "outputs/C:/x.txt"])
def test_download_job_rejects_other_unsafe_names(tmp_path: Path, name: str) -> None:
    objs = {f"jobs/{JOB}/{name}": b"x"}
    with pytest.raises(ComputeError, match="unsafe"):
        store(FakeS3(objs)).download_job(JOB, tmp_path)


def test_download_job_detects_truncated_transfer(tmp_path: Path) -> None:
    fake = FakeS3(job_objects(), lie_about_size=True)
    with pytest.raises(ComputeError, match="Incomplete download"):
        store(fake).download_job(JOB, tmp_path)
    root = tmp_path / JOB
    assert not list(root.rglob("*.part"))


def test_download_job_unknown_job(tmp_path: Path) -> None:
    with pytest.raises(ComputeError, match="No files found"):
        store(FakeS3(job_objects())).download_job("nope", tmp_path)


# ---- error mapping --------------------------------------------------------------------


class RaisingS3:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    def get_object(self, **_: Any) -> Any:
        raise self.exc

    list_objects_v2 = head_object = get_object


def test_no_credentials_points_at_console() -> None:
    with pytest.raises(ComputeError, match=r"(?i)s3 api keys.*user_"):
        VolumeStore(RaisingS3(NoCredentialsError()), VOLUME).read_status(JOB)


@pytest.mark.parametrize("code", ["InvalidAccessKeyId", "SignatureDoesNotMatch", "AccessDenied"])
def test_rejected_credentials_hint(code: str) -> None:
    with pytest.raises(ComputeError, match="not RUNPOD_API_KEY"):
        VolumeStore(RaisingS3(client_error(code)), VOLUME).list_job_ids()


def test_no_such_bucket_hints_volume_and_datacenter() -> None:
    with pytest.raises(ComputeError, match=r"'wrong'.*datacenter"):
        VolumeStore(FakeS3({}), "wrong").list_job_ids()


def test_endpoint_unreachable_hints_datacenter() -> None:
    exc = EndpointConnectionError(endpoint_url="https://s3api-xx-1.runpod.io/")
    with pytest.raises(ComputeError, match="datacenter"):
        VolumeStore(RaisingS3(exc), VOLUME).read_status(JOB)


def test_other_client_error_keeps_code() -> None:
    with pytest.raises(ComputeError, match="SlowDown"):
        VolumeStore(RaisingS3(client_error("SlowDown")), VOLUME).read_status(JOB)


# ---- upload ---------------------------------------------------------------------------


class UploadS3(FakeS3):
    """FakeS3 plus `upload_file`, recording the transfer config like boto3 would receive."""

    def __init__(self, objects: dict[str, bytes] | None = None, *, truncate: bool = False) -> None:
        super().__init__(objects or {})
        self.uploads: list[str] = []
        self.configs: list[Any] = []
        self.truncate = truncate

    def upload_file(
        self, *, Filename: str, Bucket: str, Key: str, Config: Any = None, Callback: Any = None
    ) -> None:
        self._check_bucket(Bucket)
        data = Path(Filename).read_bytes()
        self.uploads.append(Key)
        self.configs.append(Config)
        if Callback:
            Callback(len(data))
        self.objects[Key] = data[: len(data) // 2] if self.truncate else data


def uploader(objects: dict[str, bytes] | None = None, **kw: Any) -> tuple[VolumeStore, UploadS3]:
    fake = UploadS3(objects, **kw)
    return VolumeStore(fake, VOLUME), fake


def test_transfer_config_respects_runpod_limits() -> None:
    cfg = volume.transfer_config()
    assert cfg.multipart_chunksize <= volume.MAX_PART_SIZE  # parts must be <= 500 MB
    assert cfg.multipart_threshold < volume.MAX_PART_SIZE  # PutObject is only for < 500 MB
    assert cfg.multipart_threshold == cfg.multipart_chunksize == 64 * 1024 * 1024


def test_upload_file_uploads_and_reports_progress(tmp_path: Path) -> None:
    f = tmp_path / "a.jpg"
    f.write_bytes(b"x" * 1000)
    seen: list[int] = []
    store, fake = uploader()
    assert store.upload_file(f, "data/drawings/2017/a.jpg", on_progress=seen.append) == "uploaded"
    assert fake.objects["data/drawings/2017/a.jpg"] == b"x" * 1000
    assert sum(seen) == 1000
    assert fake.configs[0].multipart_chunksize == volume.MULTIPART_CHUNK


def test_upload_file_skips_same_size_and_reports_it(tmp_path: Path) -> None:
    f = tmp_path / "a.jpg"
    f.write_bytes(b"x" * 10)
    seen: list[int] = []
    store, fake = uploader({"k/a.jpg": b"y" * 10})  # same size, different content
    assert store.upload_file(f, "k/a.jpg", on_progress=seen.append) == "skipped"
    assert fake.uploads == [] and seen == [10]
    assert fake.objects["k/a.jpg"] == b"y" * 10  # untouched: the check is size, not content


def test_upload_file_replaces_a_different_size_and_force_overrides(tmp_path: Path) -> None:
    f = tmp_path / "a.jpg"
    f.write_bytes(b"x" * 10)
    store, fake = uploader({"k/a.jpg": b"old"})
    assert store.upload_file(f, "k/a.jpg") == "uploaded"
    assert fake.objects["k/a.jpg"] == b"x" * 10
    assert store.upload_file(f, "k/a.jpg") == "skipped"
    assert store.upload_file(f, "k/a.jpg", force=True) == "uploaded"
    assert fake.uploads == ["k/a.jpg", "k/a.jpg"]


@pytest.mark.parametrize(
    "key", ["", "/abs/a", "../a", "a/../b", "a//b", "a/./b", "dir/", "a\\b", "..", "a/.."]
)
def test_upload_rejects_unsafe_keys(tmp_path: Path, key: str) -> None:
    f = tmp_path / "a.jpg"
    f.write_bytes(b"x")
    store, fake = uploader()
    with pytest.raises(ComputeError, match="unsafe volume path"):
        store.upload_file(f, key)
    assert fake.uploads == []


def test_upload_missing_local_file(tmp_path: Path) -> None:
    store, _ = uploader()
    with pytest.raises(ComputeError, match="not a file"):
        store.upload_file(tmp_path / "nope", "k/a")


def test_upload_detects_incomplete_object(tmp_path: Path) -> None:
    f = tmp_path / "a.bin"
    f.write_bytes(b"x" * 100)
    store, _ = uploader(truncate=True)
    with pytest.raises(ComputeError, match="incomplete"):
        store.upload_file(f, "k/a.bin")


def test_upload_dir_counts_prefix_include_and_rerun(tmp_path: Path) -> None:
    root = tmp_path / "2017"
    (root / "sub").mkdir(parents=True)
    (root / "a.jpg").write_bytes(b"aa")
    (root / "sub" / "b.jpg").write_bytes(b"bbb")
    (root / "notes.txt").write_bytes(b"skip me")
    store, fake = uploader()
    only_jpg = lambda p: p.suffix == ".jpg"  # noqa: E731
    first = store.upload_dir(root, "data/drawings/2017/", include=only_jpg)
    assert sorted(fake.objects) == ["data/drawings/2017/a.jpg", "data/drawings/2017/sub/b.jpg"]
    assert (first.uploaded, first.skipped, first.bytes_uploaded) == (2, 0, 5)
    again = store.upload_dir(root, "data/drawings/2017", include=only_jpg)
    assert (again.uploaded, again.skipped, again.bytes_skipped, again.files) == (0, 2, 5, 2)
    assert again.total_bytes == 5


def test_upload_dir_requires_a_directory(tmp_path: Path) -> None:
    store, _ = uploader()
    with pytest.raises(ComputeError, match="not a directory"):
        store.upload_dir(tmp_path / "nope", "x")


def test_exists(tmp_path: Path) -> None:
    store, _ = uploader({"wheels/ab/x.whl": b"1"})
    assert store.exists("wheels/ab/x.whl") and not store.exists("wheels/zz/x.whl")


# ---- listing: Runpod's duplicate-token quirk ---------------------------------------------


class DuplicateTokenS3(FakeS3):
    """Answers the first continuation request with the token it was sent (or an error)."""

    def __init__(self, objects: dict[str, bytes], *, mode: str, times: int = 1) -> None:
        super().__init__(objects, page_size=1)
        self.mode, self.times = mode, times

    def list_objects_v2(self, **kw: Any) -> dict[str, Any]:
        if "ContinuationToken" in kw and self.times > 0:
            self.times -= 1
            if self.mode == "error":
                raise _list_error("same next token received twice")
            page = super().list_objects_v2(**kw)
            page["NextContinuationToken"] = kw["ContinuationToken"]
            page["IsTruncated"] = True
            return page
        return super().list_objects_v2(**kw)


def _list_error(message: str) -> ClientError:
    return ClientError({"Error": {"Code": "InternalError", "Message": message}}, "ListObjectsV2")


@pytest.mark.parametrize("mode", ["echo", "error"])
def test_listing_retries_once_on_duplicate_token(mode: str) -> None:
    objs = {f"jobs/{i}/outputs/f": b"1" for i in range(3)}
    fake = DuplicateTokenS3(objs, mode=mode, times=1)
    keys = [k for k, _ in VolumeStore(fake, VOLUME).list_artifacts("1")] + [
        k for k, _ in VolumeStore(fake, VOLUME).list_artifacts("2")
    ]
    assert keys == ["jobs/1/outputs/f", "jobs/2/outputs/f"]


@pytest.mark.parametrize("mode", ["echo", "error"])
def test_listing_gives_up_after_a_second_duplicate(mode: str) -> None:
    objs = {f"jobs/a/outputs/{i}": b"1" for i in range(4)}
    fake = DuplicateTokenS3(objs, mode=mode, times=5)
    with pytest.raises(ComputeError, match="next token"):
        VolumeStore(fake, VOLUME).list_artifacts("a")
