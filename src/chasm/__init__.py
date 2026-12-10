"""CHASM 2026 research utilities."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("chasm-2026")
except PackageNotFoundError:  # running from a source tree without install
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
