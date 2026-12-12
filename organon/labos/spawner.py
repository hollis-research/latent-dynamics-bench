"""Director-controlled, same-model subagent metadata and budget allocation."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from threading import RLock
from typing import Any, Callable, Mapping, Sequence

from .credits import CreditError, decimal_credit


class SpawnError(RuntimeError):
    """Base class for spawner errors."""


class SpawnLimitExceeded(SpawnError):
    """Raised after the director has created the configured number of agents."""


class SpawnBudgetExceeded(SpawnError):
    """Raised when subagent allocations exceed the director's allocation."""


@dataclass(frozen=True)
class AgentSpec:
    agent_id: str
    parent_id: str
    model: str
    role_prompt: str
    credit_budget: Decimal
    ordinal: int
    metadata: Mapping[str, Any] = field(default_factory=dict)
    initial_messages: tuple[Mapping[str, str], ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "parent_id": self.parent_id,
            "model": self.model,
            "role_prompt": self.role_prompt,
            "credit_budget": str(self.credit_budget),
            "ordinal": self.ordinal,
            "metadata": dict(self.metadata),
            "initial_messages": [dict(message) for message in self.initial_messages],
        }


class DirectorSpawner:
    """Create at most three same-model subagents with explicit sub-budgets."""

    def __init__(
        self,
        *,
        director_id: str,
        model: str,
        director_budget: Decimal | int | str,
        max_subagents: int = 3,
        context_factory: Callable[[str], Sequence[Mapping[str, str]]] | None = None,
    ) -> None:
        if not director_id or not model:
            raise SpawnError("director_id and model are required")
        if max_subagents < 0 or max_subagents > 3:
            raise SpawnError("v0 max_subagents must be between zero and three")
        try:
            budget = decimal_credit(director_budget)
        except CreditError as exc:
            raise SpawnError(str(exc)) from exc
        if budget < 0:
            raise SpawnError("director budget cannot be negative")
        self.director_id = director_id
        self.model = model
        self.director_budget = budget
        self.max_subagents = max_subagents
        self._context_factory = context_factory
        self._agents: list[AgentSpec] = []
        self._allocated = Decimal("0")
        self._lock = RLock()

    @property
    def agents(self) -> tuple[AgentSpec, ...]:
        with self._lock:
            return tuple(self._agents)

    @property
    def allocated(self) -> Decimal:
        with self._lock:
            return self._allocated

    @property
    def remaining_allocatable(self) -> Decimal:
        with self._lock:
            return self.director_budget - self._allocated

    def spawn(
        self,
        *,
        role_prompt: str,
        credit_budget: Decimal | int | str,
        metadata: Mapping[str, Any] | None = None,
    ) -> AgentSpec:
        if not isinstance(role_prompt, str) or not role_prompt.strip():
            raise SpawnError("role_prompt must be non-empty text")
        try:
            budget = decimal_credit(credit_budget)
        except CreditError as exc:
            raise SpawnError(str(exc)) from exc
        if budget < 0:
            raise SpawnError("subagent budget cannot be negative")

        with self._lock:
            if len(self._agents) >= self.max_subagents:
                raise SpawnLimitExceeded(
                    f"director may spawn at most {self.max_subagents} subagents"
                )
            if self._allocated + budget > self.director_budget:
                raise SpawnBudgetExceeded(
                    f"allocation {budget} exceeds remaining sub-budget "
                    f"{self.director_budget - self._allocated}"
                )
            ordinal = len(self._agents) + 1
            agent_id = f"{self.director_id}.subagent-{ordinal}"
            initial_messages: tuple[Mapping[str, str], ...] = ()
            if self._context_factory is not None:
                initial_messages = tuple(self._context_factory(agent_id))
            spec = AgentSpec(
                agent_id=agent_id,
                parent_id=self.director_id,
                model=self.model,
                role_prompt=role_prompt.strip(),
                credit_budget=budget,
                ordinal=ordinal,
                metadata=dict(metadata or {}),
                initial_messages=initial_messages,
            )
            self._agents.append(spec)
            self._allocated += budget
            return spec
