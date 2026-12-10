"""Runpod credentials and settings, resolved from the environment (never from code)."""

import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from chasm.compute.base import ComputeError
from chasm.compute.spec import DEFAULT_MOUNT, VolumeRef

# Official Runpod PyTorch image, verified end to end in the Runpod skill's golden path:
# skills/runpod/golden-paths/06-dev-pod.md ("runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404").
DEFAULT_IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"

ENV_API_KEY = "RUNPOD_API_KEY"
ENV_VOLUME_ID = "CHASM_RUNPOD_VOLUME_ID"
ENV_DATACENTER = "CHASM_RUNPOD_DATACENTER"
ENV_S3_ACCESS_KEY = "CHASM_RUNPOD_S3_ACCESS_KEY"
ENV_S3_SECRET_KEY = "CHASM_RUNPOD_S3_SECRET_KEY"
ENV_IMAGE = "CHASM_RUNPOD_IMAGE"

# Datacenters whose network volumes have the S3-compatible API (upload, status, logs, pull).
# Source: https://docs.runpod.io/storage/s3-api, read 2026-12-09. Volumes elsewhere (e.g. CA-MTL-1,
# EU-SE-1) can still be mounted by pods but chasm could not upload to them or read results back.
S3_DOC_URL = "https://docs.runpod.io/storage/s3-api"
S3_DATACENTERS = frozenset(
    {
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
    }
)

CLI_CONFIG_PATH = Path("~/.runpod/config.toml")  # written by `runpodctl doctor` / `flash login`


def s3_supported(datacenter: str) -> bool:
    """True if volumes in `datacenter` have the S3-compatible API (case-insensitive)."""
    return datacenter.strip().upper() in S3_DATACENTERS


def s3_unsupported_message(datacenter: str) -> str:
    """Why a datacenter can't be used with chasm's volume features, and what to use instead."""
    return (
        f"Runpod's S3 API is not available in {datacenter}, so chasm could not upload data to a "
        "volume there or pull results back. Use a volume in one of: "
        f"{', '.join(sorted(S3_DATACENTERS))} (see {S3_DOC_URL})."
    )


def load_api_key(env: Mapping[str, str] | None = None, config_path: Path | None = None) -> str:
    """`RUNPOD_API_KEY` env var first, then `apikey` in ~/.runpod/config.toml.

    The same order runpodctl uses, so one login serves both. The key is returned, never logged.
    """
    env = os.environ if env is None else env
    if key := env.get(ENV_API_KEY, "").strip():
        return key

    path = (config_path or CLI_CONFIG_PATH).expanduser()
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        data = {}
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ComputeError(
            f"Could not read the Runpod config at {path}: {type(exc).__name__}"
        ) from exc
    stored = data.get("apikey")
    if isinstance(stored, str) and stored.strip():
        return stored.strip()
    raise ComputeError(
        f"No Runpod API key found. Set {ENV_API_KEY} or run `runpodctl doctor` "
        f"(saves one to {CLI_CONFIG_PATH}). Create a key at https://console.runpod.io/user/settings"
    )


@dataclass(frozen=True)
class RunpodConfig:
    """Where jobs live. The S3 keys are only needed to read the volume (status, pull)."""

    volume_id: str
    datacenter: str
    image: str = DEFAULT_IMAGE
    s3_access_key: str | None = field(default=None, repr=False)
    s3_secret_key: str | None = field(default=None, repr=False)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "RunpodConfig":
        env = os.environ if env is None else env
        volume_id = env.get(ENV_VOLUME_ID, "").strip()
        datacenter = env.get(ENV_DATACENTER, "").strip()
        missing = [
            name
            for name, value in ((ENV_VOLUME_ID, volume_id), (ENV_DATACENTER, datacenter))
            if not value
        ]
        if missing:
            raise ComputeError(
                f"Set {' and '.join(missing)} (the network volume's id and data center, "
                "both shown in the Runpod console under Storage)."
            )
        return cls(
            volume_id=volume_id,
            datacenter=datacenter,
            image=env.get(ENV_IMAGE, "").strip() or DEFAULT_IMAGE,
            s3_access_key=env.get(ENV_S3_ACCESS_KEY, "").strip() or None,
            s3_secret_key=env.get(ENV_S3_SECRET_KEY, "").strip() or None,
        )

    def require_s3_datacenter(self) -> None:
        """Raise `ComputeError` if this volume's datacenter has no S3 API."""
        if not s3_supported(self.datacenter):
            raise ComputeError(s3_unsupported_message(self.datacenter))

    def volume_ref(self, mount_path: str = DEFAULT_MOUNT) -> VolumeRef:
        return VolumeRef(id=self.volume_id, datacenter=self.datacenter, mount_path=mount_path)
