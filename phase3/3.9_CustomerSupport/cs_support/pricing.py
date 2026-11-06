"""Bảng giá token → cost USD. Model không có giá thì cost=None (không biết ≠ miễn phí).

Giá Claude: bảng giá first-party Anthropic (cache 2026-10-06), USD / 1M token.
Model tự host (Qwen2.5-3B qua vLLM) không có giá token: chi phí là giờ GPU, tính riêng trong báo cáo.
Muốn quy ra giá token thì khai báo qua CS_PRICES_FILE (JSON):

    {"cs-sft": {"input": 0.05, "output": 0.1}}
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    cache_read: float | None = None   # None → 10% giá input (quy ước của Anthropic)
    cache_write: float | None = None  # None → 1.25× giá input (TTL 5 phút)


BUILTIN_PRICES: dict[str, Price] = {
    'claude-opus-5-5': Price(4.00, 20.00, cache_read=0.20),
    'claude-sonnet-5-5': Price(2.00, 10.00, cache_read=0.20),
    'claude-haiku-5-5': Price(0.10, 0.50),  # prompt ≤100K token
}


def load_prices() -> dict[str, Price]:
    prices = dict(BUILTIN_PRICES)
    path = os.getenv('CS_PRICES_FILE')
    if path:
        for model, value in json.loads(Path(path).read_text(encoding='utf-8')).items():
            price = Price(**value)
            if min(price.input, price.output) < 0:
                raise ValueError(f'Giá âm cho {model}')
            prices[model] = price
    return prices


_PRICES = load_prices()


def cost_usd(model: str, input_tokens: int | None, output_tokens: int | None,
             cache_read_tokens: int = 0, cache_write_tokens: int = 0) -> float | None:
    """`input_tokens` là token chưa cache (như usage.input_tokens của Anthropic)."""
    price = _PRICES.get(model)
    if price is None or input_tokens is None or output_tokens is None:
        return None
    cache_read = price.cache_read if price.cache_read is not None else price.input * 0.1
    cache_write = price.cache_write if price.cache_write is not None else price.input * 1.25
    total = (input_tokens * price.input + output_tokens * price.output
             + cache_read_tokens * cache_read + cache_write_tokens * cache_write)
    return total / 1_000_000
