"""
Keras 3 backend selection (shared utility).

``KERAS_BACKEND`` defaults to ``"tensorflow"`` unless the environment
already set it (or an explicit backend name is passed to ``use_backend``).
The pin must happen before the first ``import keras``, so every caller
runs ``use_backend()`` at import time, before importing ``keras``.
"""

from __future__ import annotations

import os

DEFAULT_BACKEND = "tensorflow"


def use_backend(backend: str | None = None) -> str:
    """
    Pin ``KERAS_BACKEND`` and return the resolved backend name.

    Parameters:
    -----------
    backend : str or None
        Explicit backend name (e.g. ``"tensorflow"``, ``"torch"``,
        ``"jax"``).  If ``None``, the environment's ``KERAS_BACKEND`` wins;
        if that is unset too, ``DEFAULT_BACKEND`` (``"tensorflow"``) is
        used.

    Returns:
    --------
    str
        The resolved backend name.
    """

    if backend:
        os.environ["KERAS_BACKEND"] = backend
    os.environ.setdefault("KERAS_BACKEND", DEFAULT_BACKEND)
    return os.environ["KERAS_BACKEND"]


__all__ = ["DEFAULT_BACKEND", "use_backend"]
