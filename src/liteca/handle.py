# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Idempotent cleanup handle independent of integration."""

from collections.abc import Callable


class PatchHandle:
    def __init__(self, cleanup: Callable[[], None]):
        self._cleanup = cleanup
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        if not self._closed:
            self._cleanup()
            self._closed = True

    def __enter__(self) -> "PatchHandle":
        if self._closed:
            raise RuntimeError("cannot enter a closed handle")
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
