"""qua_strategy — Python port of the QML / MPL institutional Pine strategy.

Provenance: ported from ``qml_strategy.pine`` (GitHub ``nefnofap/qua``), 2026-06-09.
See ``strategy.py`` for the port and the documented differences from Pine.
"""

from . import smc  # noqa: F401
from .strategy import QMLParams, QMLTrade, backtest  # noqa: F401
