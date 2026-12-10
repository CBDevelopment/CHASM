"""Runpod's S3 API only exists in some datacenters; chasm must say so before anyone uploads."""

import pytest

pytest.importorskip("boto3")

from chasm.compute import ComputeError
from chasm.compute.runpod import backend as backend_mod
from chasm.compute.runpod.config import (
    S3_DATACENTERS,
    S3_DOC_URL,
    RunpodConfig,
    s3_supported,
    s3_unsupported_message,
)

DOC_LIST = [
    "EU-CZ-1",
    "EU-RO-1",
    "EUR-IS-1",
    "EUR-NO-1",
    "US-CA-2",
    "US-GA-2",
    "US-IL-1",
    "US-KS-2",
    "US-MD-1",
    "US-MO-1",
    "US-MO-2",
    "US-NC-1",
    "US-NC-2",
    "US-NE-1",
    "US-WA-1",
]


def test_supported_list_matches_the_runpod_docs() -> None:
    assert sorted(S3_DATACENTERS) == sorted(DOC_LIST)
    assert S3_DOC_URL == "https://docs.runpod.io/storage/s3-api"


@pytest.mark.parametrize("dc", [*DOC_LIST, "eu-ro-1", " US-KS-2 "])
def test_supported(dc: str) -> None:
    assert s3_supported(dc)


@pytest.mark.parametrize("dc", ["CA-MTL-1", "EU-SE-1", "", "nowhere"])
def test_unsupported(dc: str) -> None:
    assert not s3_supported(dc)


def test_message_names_the_datacenter_the_consequence_and_the_alternatives() -> None:
    msg = s3_unsupported_message("CA-MTL-1")
    assert "CA-MTL-1" in msg and "upload" in msg and "pull" in msg
    assert all(dc in msg for dc in DOC_LIST) and S3_DOC_URL in msg


def _config(dc: str, keys: bool = True) -> RunpodConfig:
    return RunpodConfig(
        volume_id="vol",
        datacenter=dc,
        s3_access_key="user_x" if keys else None,
        s3_secret_key="rps_x" if keys else None,
    )


def test_require_s3_datacenter() -> None:
    _config("EU-RO-1").require_s3_datacenter()
    with pytest.raises(ComputeError, match="not available in EU-SE-1"):
        _config("EU-SE-1").require_s3_datacenter()


def test_make_backend_refuses_s3_keys_for_an_unsupported_datacenter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RUNPOD_API_KEY", "k")
    with pytest.raises(ComputeError, match="not available in CA-MTL-1"):
        backend_mod.make_backend(_config("CA-MTL-1"))


def test_make_backend_still_works_without_s3_keys_there(monkeypatch: pytest.MonkeyPatch) -> None:
    """Submitting a job needs no S3: only upload/status/logs/pull do (and they say so)."""
    monkeypatch.setenv("RUNPOD_API_KEY", "k")
    backend = backend_mod.make_backend(_config("CA-MTL-1", keys=False))
    with pytest.raises(ComputeError, match="S3 keys"):
        backend.pull("job", __import__("pathlib").Path("."))


def test_make_backend_supported_datacenter_builds_a_store(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RUNPOD_API_KEY", "k")
    assert backend_mod.make_backend(_config("US-KS-2"))._store is not None
