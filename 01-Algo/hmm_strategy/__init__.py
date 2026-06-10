"""
hmm_strategy — Causal HMM regime-based trading strategy package.

A self-contained package for:

    * Hidden Markov Model regime detection (pure-numpy, no hmmlearn)
    * Causal filtered-posterior signal generation
    * ATR-based position sizing with risk limits
    * Walk-forward backtesting with honest metrics

Usage:
    python -m hmm_strategy --config config.json
"""

__version__ = "1.0.0"
__all__ = []
