"""Reusable Phase B Lab OS primitives (lazy-loaded to prevent transitive legacy imports)."""

from __future__ import annotations

import importlib
from typing import Any


_EXPORT_MAP: dict[str, tuple[str, str]] = {
    "Board": (".board", "Board"),
    "BoardError": (".board", "BoardError"),
    "BoardPost": (".board", "BoardPost"),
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
    "LedgerError": (".ledger", "LedgerError"),
    "LedgerIntegrityError": (".ledger", "LedgerIntegrityError"),
    "LedgerVerification": (".ledger", "LedgerVerification"),
    "ProvenanceLedger": (".ledger", "ProvenanceLedger"),
    "CONSTANT_AT_OWN_MEAN_NMSE": (".self_score", "CONSTANT_AT_OWN_MEAN_NMSE"),
    "RecordScore": (".self_score", "RecordScore"),
    "score_against_record": (".self_score", "score_against_record"),
    "COMPARISONS": (".predictions", "COMPARISONS"),
    "STATISTICS": (".predictions", "STATISTICS"),
    "Prediction": (".predictions", "Prediction"),
    "PredictionError": (".predictions", "PredictionError"),
    "evaluate_statistic": (".predictions", "evaluate_statistic"),
    "readout_statistics": (".predictions", "readout_statistics"),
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
    "BATCH_PRICE_MULTIPLIER": (".openrouter_batch", "BATCH_PRICE_MULTIPLIER"),
    "BatchCoordinator": (".openrouter_batch", "BatchCoordinator"),
    "BatchError": (".openrouter_batch", "BatchError"),
    "BatchStats": (".openrouter_batch", "BatchStats"),
    "standard_slug": (".openrouter_batch", "standard_slug"),
    "CalculatorError": (".calculator", "CalculatorError"),
    "ComputeResult": (".calculator", "ComputeResult"),
    "compute": (".calculator", "compute"),
    "evaluate_expression": (".calculator", "evaluate_expression"),
    "function_names": (".calculator", "function_names"),
    "CSVSlice": (".sandbox", "CSVSlice"),
    "CSVSummary": (".sandbox", "CSVSummary"),
    "CampaignSandbox": (".sandbox", "CampaignSandbox"),
    "SandboxError": (".sandbox", "SandboxError"),
    "SandboxPathError": (".sandbox", "SandboxPathError"),
    "BudgetScheduler": (".scheduler", "BudgetScheduler"),
    "ScheduleError": (".scheduler", "ScheduleError"),
    "ScheduledEvent": (".scheduler", "ScheduledEvent"),
    "AgentSpec": (".spawner", "AgentSpec"),
    "DirectorSpawner": (".spawner", "DirectorSpawner"),
    "SpawnBudgetExceeded": (".spawner", "SpawnBudgetExceeded"),
    "SpawnError": (".spawner", "SpawnError"),
    "SpawnLimitExceeded": (".spawner", "SpawnLimitExceeded"),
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
