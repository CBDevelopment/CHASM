"""Errors raised by the data layer."""


class DataError(Exception):
    """A data file is missing, malformed, or an annotation is invalid."""


class UnsafePickleError(DataError):
    """An .npz contained a pickle that references something outside the allowlist."""
