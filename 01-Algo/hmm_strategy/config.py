"""Configuration schema and loading."""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class Config:
    """Strategy and backtest parameters."""

    # --- data ---
    ticker: str = "BTC-USD"
    period: str = "730d"
    interval: str = "1h"

    # --- model ---
    n_states: int = 7
    n_iter_fit: int = 200
    n_iter_warm: int = 50
    tol: float = 1e-4
    reg_covar: float = 1e-3
    init_seed: int = 42
    min_train: int = 2000
    window: int = 3000
    refit_every: int = 500

    # --- signal ---
    confidence_gate: float = 0.875
    dead_zone_frac: float = 0.05

    # --- sizing ---
    risk_pct_per_session: float = 0.0015  # 0.15% per session
    atr_period: int = 14
    atr_multiplier: float = 1.5

    # --- output ---
    output_dir: Optional[str] = None  # None -> cwd
    save_plot: bool = True
    plot_filename: str = "equity_curve.png"

    @classmethod
    def from_json(cls, path: str | Path) -> "Config":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        # filter to known fields
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in known})

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(asdict(self), indent=2), encoding="utf-8"
        )
