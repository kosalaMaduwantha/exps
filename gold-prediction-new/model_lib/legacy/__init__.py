"""Deprecated container for the retired five-horizon training stack.

Moved verbatim from ``model_lib`` during the LSTM-first refactor. See
``model_lib/legacy/README.md`` for the deprecation intent and the temporary
shim policy. This container itself raises no warning: active library modules
import from it directly, and the historical import paths warn instead.
"""

from __future__ import annotations
