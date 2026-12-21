"""Blackhole-accelerated simulation evaluation utilities wrapping unmodified ``lerobot-eval``."""

from .eval_cli import evaluate_policy_on_blackhole

__all__ = ["evaluate_policy_on_blackhole"]
