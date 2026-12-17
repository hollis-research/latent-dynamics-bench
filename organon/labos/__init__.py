"""Reusable Phase B Lab OS primitives (lazy-loaded to prevent transitive legacy imports)."""

from __future__ import annotations

import importlib
from typing import Any


_EXPORT_MAP: dict[str, tuple[str, str]] = {
    "CharterError": (".charter", "CharterError"),
    "CompactionManager": (".charter", "CompactionManager"),
    "CompactionPolicy": (".charter", "CompactionPolicy"),
    "CompactionResult": (".charter", "CompactionResult"),
    "TwoLayerCharter": (".charter", "TwoLayerCharter"),
    "CheckpointEndpoint": (".checkpoint", "CheckpointEndpoint"),
    "CheckpointError": (".checkpoint", "CheckpointError"),
    "CheckpointResult": (".checkpoint", "CheckpointResult"),
    "PredictorDSLError": (".checkpoint", "PredictorDSLError"),
    "RestrictedPredictor": (".checkpoint", "RestrictedPredictor"),
    "ANALYSIS_CATEGORY": (".credits", "ANALYSIS_CATEGORY"),
    "EXPERIMENT_CATEGORY": (".credits", "EXPERIMENT_CATEGORY"),
    "INSTRUMENT_CATEGORY": (".credits", "INSTRUMENT_CATEGORY"),
    "TOKEN_CATEGORY": (".credits", "TOKEN_CATEGORY"),
    "CreditCharge": (".credits", "CreditCharge"),
    "CreditError": (".credits", "CreditError"),
    "CreditMeter": (".credits", "CreditMeter"),
    "CreditPrices": (".credits", "CreditPrices"),
    "CreditReservation": (".credits", "CreditReservation"),
    "InsufficientCredits": (".credits", "InsufficientCredits"),
    "decimal_credit": (".credits", "decimal_credit"),
    "ChatResult": (".lmstudio", "ChatResult"),
    "LMStudioClient": (".lmstudio", "LMStudioClient"),
    "LMStudioError": (".lmstudio", "LMStudioError"),
    "LMStudioHTTPError": (".lmstudio", "LMStudioHTTPError"),
    "LMStudioModel": (".lmstudio", "LMStudioModel"),
    "LMStudioProtocolError": (".lmstudio", "LMStudioProtocolError"),
    "LMStudioUnavailable": (".lmstudio", "LMStudioUnavailable"),
    "ModelDiscoveryError": (".lmstudio", "ModelDiscoveryError"),
    "TokenUsage": (".lmstudio", "TokenUsage"),
    "ToolCall": (".lmstudio", "ToolCall"),
    "API_KEY_ENVIRONMENT_VARIABLE": (".openrouter", "API_KEY_ENVIRONMENT_VARIABLE"),
    "DEFAULT_CONTEXT_CAP": (".openrouter", "DEFAULT_CONTEXT_CAP"),
    "CachePolicy": (".openrouter", "CachePolicy"),
    "CostReport": (".openrouter", "CostReport"),
    "LocalResponseCache": (".openrouter", "LocalResponseCache"),
    "OpenRouterChatResult": (".openrouter", "OpenRouterChatResult"),
    "OpenRouterClient": (".openrouter", "OpenRouterClient"),
    "OpenRouterError": (".openrouter", "OpenRouterError"),
    "OpenRouterHTTPError": (".openrouter", "OpenRouterHTTPError"),
    "OpenRouterModel": (".openrouter", "OpenRouterModel"),
    "OpenRouterProtocolError": (".openrouter", "OpenRouterProtocolError"),
    "OpenRouterSettings": (".openrouter", "OpenRouterSettings"),
    "OpenRouterSpendLimitExceeded": (".openrouter", "OpenRouterSpendLimitExceeded"),
    "OpenRouterUnavailable": (".openrouter", "OpenRouterUnavailable"),
    "OpenRouterUsage": (".openrouter", "OpenRouterUsage"),
    "MEASURED_TOKENS_PER_CREDIT": (".openrouter", "MEASURED_TOKENS_PER_CREDIT"),
    "MIN_OBSERVED_TOKENS_PER_CREDIT": (".openrouter", "MIN_OBSERVED_TOKENS_PER_CREDIT"),
    "WORST_OBSERVED_TOKENS_PER_CREDIT": (".openrouter", "WORST_OBSERVED_TOKENS_PER_CREDIT"),
    "estimate_campaign_cost_usd": (".openrouter", "estimate_campaign_cost_usd"),
}

__all__ = sorted(_EXPORT_MAP)


def __getattr__(name: str) -> Any:
    target = _EXPORT_MAP.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    rel_mod, attr = target
    mod = importlib.import_module(rel_mod, __name__)
    val = getattr(mod, attr)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
