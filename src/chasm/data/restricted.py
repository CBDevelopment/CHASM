"""A pickle `Unpickler` whose globals all go through a caller-supplied resolver.

This is the one place outside `chasm.data.npz` that touches the `pickle` module. The resolver
returns the object a `(module, name)` global may stand for, or raises to refuse it; nothing is
imported or called unless the resolver hands it out.
"""

import pickle
from collections.abc import Callable
from typing import Any


def allowlist_unpickler(resolve: Callable[[str, str], Any]) -> type[pickle.Unpickler]:
    """An `Unpickler` class that resolves every global with `resolve(module, name)`."""

    class _AllowlistUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> Any:
            return resolve(module, name)

    return _AllowlistUnpickler
