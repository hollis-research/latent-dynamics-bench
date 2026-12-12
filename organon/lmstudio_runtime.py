"""Safe, non-interactive LM Studio model lifecycle and queue planning."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import subprocess
import time
from typing import Any, Iterable


GIB = 1024**3
DEFAULT_TOTAL_MEMORY_BYTES = 48 * GIB
DEFAULT_RESERVED_MEMORY_BYTES = 8 * GIB
DEFAULT_MEMORY_MULTIPLIER = 1.5
DEFAULT_COMMAND_TIMEOUT_SECONDS = 300.0
DEFAULT_LOAD_POLL_TIMEOUT_SECONDS = 30.0
DEFAULT_LOAD_POLL_INTERVAL_SECONDS = 0.25
CHAT_MODEL_TYPES = frozenset({"llm", "vlm"})
ACTIVE_INSTANCE_STATUSES = frozenset(
    {"idle", "processingPrompt", "generating", "computingEmbedding"}
)


@dataclass(frozen=True)
class FitEstimate:
    """Conservative memory projection for adding one model instance."""

    model_key: str
    total_memory_bytes: int
    reserved_memory_bytes: int
    usable_memory_bytes: int
    loaded_estimated_bytes: int
    candidate_estimated_bytes: int
    projected_estimated_bytes: int
    available_bytes: int
    fits: bool
    unknown_loaded_model_keys: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LMStudioRuntime:
    """Wrap ``lms`` while retaining ownership of instances this object loads.

    The runtime never uses ``lms unload --all`` and refuses to unload an
    identifier it did not itself load. This keeps unrelated LM Studio sessions
    outside the scheduler's authority.
    """

    def __init__(
        self,
        *,
        executable: str = "lms",
        total_memory_bytes: int = DEFAULT_TOTAL_MEMORY_BYTES,
        reserved_memory_bytes: int = DEFAULT_RESERVED_MEMORY_BYTES,
        memory_multiplier: float = DEFAULT_MEMORY_MULTIPLIER,
        command_timeout_seconds: float = DEFAULT_COMMAND_TIMEOUT_SECONDS,
        load_poll_timeout_seconds: float = DEFAULT_LOAD_POLL_TIMEOUT_SECONDS,
        load_poll_interval_seconds: float = DEFAULT_LOAD_POLL_INTERVAL_SECONDS,
    ) -> None:
        if not isinstance(executable, str) or not executable.strip():
            raise ValueError("executable must be a non-empty string")
        if (
            isinstance(total_memory_bytes, bool)
            or not isinstance(total_memory_bytes, int)
            or total_memory_bytes < 1
        ):
            raise ValueError("total_memory_bytes must be a positive integer")
        if (
            isinstance(reserved_memory_bytes, bool)
            or not isinstance(reserved_memory_bytes, int)
            or reserved_memory_bytes < 0
            or reserved_memory_bytes >= total_memory_bytes
        ):
            raise ValueError(
                "reserved_memory_bytes must be non-negative and below total memory"
            )
        if (
            isinstance(memory_multiplier, bool)
            or not isinstance(memory_multiplier, (int, float))
            or not math.isfinite(memory_multiplier)
            or memory_multiplier < 1
        ):
            raise ValueError("memory_multiplier must be a finite number of at least 1")
        command_timeout_seconds = _finite_seconds(
            command_timeout_seconds,
            "command_timeout_seconds",
            allow_zero=False,
        )
        load_poll_timeout_seconds = _finite_seconds(
            load_poll_timeout_seconds,
            "load_poll_timeout_seconds",
            allow_zero=True,
        )
        load_poll_interval_seconds = _finite_seconds(
            load_poll_interval_seconds,
            "load_poll_interval_seconds",
            allow_zero=True,
        )
        self.executable = executable.strip()
        self.total_memory_bytes = total_memory_bytes
        self.reserved_memory_bytes = reserved_memory_bytes
        self.memory_multiplier = float(memory_multiplier)
        self.command_timeout_seconds = command_timeout_seconds
        self.load_poll_timeout_seconds = load_poll_timeout_seconds
        self.load_poll_interval_seconds = load_poll_interval_seconds
        self._managed_instances: dict[str, str] = {}

    @property
    def managed_instances(self) -> dict[str, str]:
        """Return ``identifier -> model key`` for instances owned by this object."""

        return dict(self._managed_instances)

    def _run(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        command = [self.executable, *arguments]
        try:
            return subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                timeout=self.command_timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            rendered = " ".join(command)
            raise RuntimeError(
                f"{rendered} timed out after {self.command_timeout_seconds:g} seconds"
            ) from exc

    def _run_json_list(self, *arguments: str) -> list[dict[str, Any]]:
        result = self._run(*arguments)
        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            command = " ".join((self.executable, *arguments))
            raise RuntimeError(f"{command} returned invalid JSON") from exc
        if not isinstance(payload, list) or not all(
            isinstance(item, dict) for item in payload
        ):
            command = " ".join((self.executable, *arguments))
            raise RuntimeError(f"{command} did not return a JSON list of objects")
        return payload

    def list_models(self) -> list[dict[str, Any]]:
        """Return the on-disk LM Studio inventory from ``lms ls --json``."""

        return self._run_json_list("ls", "--json")

    def loaded_models(self) -> list[dict[str, Any]]:
        """Return loaded instances from ``lms ps --json``."""

        return self._run_json_list("ps", "--json")

    def load_model(
        self,
        model_key: str,
        *,
        identifier: str,
        context_length: int,
        parallel: int = 4,
        ttl_seconds: int = 600,
    ) -> dict[str, Any]:
        """Exclusively load and verify one exact LM Studio instance.

        ``lms load`` accepting a configuration does not prove that the runtime
        used it verbatim. The authoritative context and parallel values come
        from the exact post-load ``lms ps --json`` record and both requested and
        actual values are returned for benchmark telemetry.
        """

        model_key = _command_value(model_key, "model_key")
        identifier = _command_value(identifier, "identifier")
        context_length = _positive_int(context_length, "context_length")
        parallel = _positive_int(parallel, "parallel")
        ttl_seconds = _positive_int(ttl_seconds, "ttl_seconds")

        loaded = self.loaded_models()
        identifiers = {item.get("identifier") for item in loaded}
        if identifier in identifiers:
            raise RuntimeError(f"LM Studio identifier {identifier!r} is already loaded")
        if loaded:
            loaded_names = ", ".join(
                str(item.get("identifier") or item.get("modelKey") or "unknown")
                for item in loaded
            )
            raise RuntimeError(
                "exclusive scheduler load refused while instances are resident: "
                f"{loaded_names}"
            )

        try:
            self._run(
                "load",
                model_key,
                "--identifier",
                identifier,
                "--context-length",
                str(context_length),
                "--parallel",
                str(parallel),
                "--ttl",
                str(ttl_seconds),
                "--yes",
            )
        except BaseException as exc:
            # A signal or CLI failure can arrive after LM Studio accepted the
            # request. Reconcile only the previously absent, exact identifier
            # and expected model key before propagating the original failure.
            self._attempt_reconciliation_cleanup(identifier, model_key, exc)
            raise

        # The command succeeded and the identifier was proven absent before it
        # ran, so this runtime owns the newly requested identifier even while
        # LM Studio is still reporting transitional state.
        self._managed_instances[identifier] = model_key
        try:
            instance = self._wait_for_loaded_instance(
                model_key=model_key,
                identifier=identifier,
            )
            actual_context_length = _positive_int(
                instance.get("contextLength"), "loaded contextLength"
            )
            actual_parallel = _positive_int(
                instance.get("parallel"), "loaded parallel"
            )
            status = str(instance["status"])
            mismatches: dict[str, dict[str, int]] = {}
            if actual_context_length != context_length:
                mismatches["context_length"] = {
                    "requested": context_length,
                    "actual": actual_context_length,
                }
            if actual_parallel != parallel:
                mismatches["parallel"] = {
                    "requested": parallel,
                    "actual": actual_parallel,
                }
        except BaseException as exc:
            self._attempt_failed_load_cleanup(identifier, exc)
            raise
        return {
            "model_key": model_key,
            "identifier": identifier,
            "status": status,
            "context_length": actual_context_length,
            "parallel": actual_parallel,
            "ttl_seconds": ttl_seconds,
            "requested_context_length": context_length,
            "requested_parallel": parallel,
            "requested_ttl_seconds": ttl_seconds,
            "configuration_mismatches": mismatches,
        }

    def _attempt_reconciliation_cleanup(
        self,
        identifier: str,
        expected_model_key: str,
        original_error: BaseException,
    ) -> None:
        """Best-effort cleanup when the load command itself did not return."""

        try:
            self.reconcile_managed_instance(identifier, expected_model_key)
        except Exception as cleanup_error:
            original_error.add_note(
                "LM Studio cleanup after interrupted load command failed: "
                f"{type(cleanup_error).__name__}: {cleanup_error}"
            )

    def _attempt_failed_load_cleanup(
        self,
        identifier: str,
        original_error: BaseException,
    ) -> None:
        """Best-effort cleanup of an identifier created by a successful load."""

        try:
            self._unload_newly_requested_instance(identifier)
        except Exception as cleanup_error:
            original_error.add_note(
                "LM Studio cleanup after load verification failed: "
                f"{type(cleanup_error).__name__}: {cleanup_error}"
            )

    def _unload_newly_requested_instance(self, identifier: str) -> bool:
        """Unload the exact fresh identifier after post-load verification fails.

        The identifier was absent during the exclusive preflight and the load
        command returned successfully. That provenance makes the exact
        identifier ours even if LM Studio reports malformed or mismatched model
        metadata. Other resident identifiers are never touched.
        """

        if identifier not in self._managed_instances:
            raise PermissionError(
                f"refusing to clean up unmanaged LM Studio identifier {identifier!r}"
            )
        exact_matches = [
            item for item in self.loaded_models() if item.get("identifier") == identifier
        ]
        if not exact_matches:
            self._managed_instances.pop(identifier, None)
            return False
        if len(exact_matches) != 1:
            raise RuntimeError(
                f"LM Studio reported duplicate identifier {identifier!r}; not unloading"
            )
        self._run("unload", identifier)
        self._managed_instances.pop(identifier, None)
        return True

    def _wait_for_loaded_instance(
        self,
        *,
        model_key: str,
        identifier: str,
    ) -> dict[str, Any]:
        """Poll until the exact requested instance is active and fully described."""

        deadline = time.monotonic() + self.load_poll_timeout_seconds
        last_problem = "the identifier did not appear"
        while True:
            loaded = self.loaded_models()
            matches = [item for item in loaded if item.get("identifier") == identifier]
            if len(matches) > 1:
                raise RuntimeError(
                    f"LM Studio reported duplicate identifier {identifier!r} after load"
                )
            if matches:
                instance = matches[0]
                actual_model_key = instance.get("modelKey")
                if actual_model_key != model_key:
                    raise RuntimeError(
                        f"LM Studio identifier {identifier!r} resolved to model "
                        f"{actual_model_key!r}, expected {model_key!r}"
                    )
                status = instance.get("status")
                context = instance.get("contextLength")
                parallel = instance.get("parallel")
                if status not in ACTIVE_INSTANCE_STATUSES:
                    last_problem = f"status was {status!r}"
                elif not _is_positive_int(context):
                    last_problem = "contextLength was missing or invalid"
                elif not _is_positive_int(parallel):
                    last_problem = "parallel was missing or invalid"
                else:
                    unexpected = [
                        item
                        for item in loaded
                        if item.get("identifier") != identifier
                    ]
                    if unexpected:
                        names = ", ".join(
                            str(
                                item.get("identifier")
                                or item.get("modelKey")
                                or "unknown"
                            )
                            for item in unexpected
                        )
                        raise RuntimeError(
                            "exclusive scheduler load observed unrelated resident "
                            f"instances: {names}"
                        )
                    return dict(instance)
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"LM Studio instance {identifier!r} did not become ready within "
                    f"{self.load_poll_timeout_seconds:g} seconds: {last_problem}"
                )
            time.sleep(self.load_poll_interval_seconds)

    def unload_model(self, identifier: str) -> bool:
        """Unload one exact managed instance, returning false if it already expired."""

        identifier = _command_value(identifier, "identifier")
        expected_model_key = self._managed_instances.get(identifier)
        if expected_model_key is None:
            raise PermissionError(
                f"refusing to unload unmanaged LM Studio identifier {identifier!r}"
            )

        exact_matches = [
            item for item in self.loaded_models() if item.get("identifier") == identifier
        ]
        if not exact_matches:
            self._managed_instances.pop(identifier, None)
            return False
        if len(exact_matches) != 1:
            raise RuntimeError(
                f"LM Studio reported duplicate identifier {identifier!r}; not unloading"
            )
        actual_model_key = exact_matches[0].get("modelKey")
        if actual_model_key != expected_model_key:
            raise RuntimeError(
                f"managed identifier {identifier!r} now refers to a different model"
            )

        self._run("unload", identifier)
        self._managed_instances.pop(identifier, None)
        return True

    def reconcile_managed_instance(
        self,
        identifier: str,
        expected_model_key: str,
    ) -> bool:
        """Recover and unload one exact deterministic instance from an earlier run.

        This method is intentionally narrower than general adoption: an absent
        identifier returns false, while duplicate identifiers or a model-key
        mismatch fail closed. A verified match is marked managed and then goes
        through the normal exact-instance unload checks.
        """

        identifier = _command_value(identifier, "identifier")
        expected_model_key = _command_value(expected_model_key, "expected_model_key")
        managed_model_key = self._managed_instances.get(identifier)
        if (
            managed_model_key is not None
            and managed_model_key != expected_model_key
        ):
            raise RuntimeError(
                f"managed identifier {identifier!r} belongs to model "
                f"{managed_model_key!r}, not {expected_model_key!r}"
            )

        exact_matches = [
            item for item in self.loaded_models() if item.get("identifier") == identifier
        ]
        if not exact_matches:
            self._managed_instances.pop(identifier, None)
            return False
        if len(exact_matches) != 1:
            raise RuntimeError(
                f"LM Studio reported duplicate identifier {identifier!r}; not reconciling"
            )
        actual_model_key = exact_matches[0].get("modelKey")
        if actual_model_key != expected_model_key:
            raise RuntimeError(
                f"LM Studio identifier {identifier!r} refers to model "
                f"{actual_model_key!r}, expected {expected_model_key!r}"
            )

        self._managed_instances[identifier] = expected_model_key
        return self.unload_model(identifier)

    def estimate_fit(
        self,
        model_key: str,
        *,
        models: Iterable[dict[str, Any]] | None = None,
        loaded: Iterable[dict[str, Any]] | None = None,
    ) -> FitEstimate:
        """Estimate whether one additional instance fits the configured machine.

        On-disk quantized model size is multiplied by a conservative factor to
        reserve room for runtime state, KV caches, and estimate uncertainty. The
        default also withholds 8 GiB from a 48 GiB host for the OS and other apps.
        """

        model_key = _command_value(model_key, "model_key")
        inventory = list(self.list_models() if models is None else models)
        loaded_models = list(self.loaded_models() if loaded is None else loaded)
        inventory_by_key = {
            item.get("modelKey"): item
            for item in inventory
            if isinstance(item.get("modelKey"), str)
        }
        candidate = inventory_by_key.get(model_key)
        if candidate is None:
            raise KeyError(f"model {model_key!r} is not present in the LM Studio inventory")
        candidate_size = _model_size(candidate, model_key)
        candidate_estimate = self._estimated_runtime_bytes(candidate_size)

        loaded_estimate = 0
        unknown_loaded: list[str] = []
        for item in loaded_models:
            loaded_key = str(item.get("modelKey") or "unknown")
            size = item.get("sizeBytes")
            if not _is_non_negative_int(size):
                inventory_record = inventory_by_key.get(item.get("modelKey"))
                size = inventory_record.get("sizeBytes") if inventory_record else None
            if not _is_non_negative_int(size):
                unknown_loaded.append(loaded_key)
                continue
            loaded_estimate += self._estimated_runtime_bytes(size)

        usable = self.total_memory_bytes - self.reserved_memory_bytes
        projected = loaded_estimate + candidate_estimate
        fits = not unknown_loaded and projected <= usable
        return FitEstimate(
            model_key=model_key,
            total_memory_bytes=self.total_memory_bytes,
            reserved_memory_bytes=self.reserved_memory_bytes,
            usable_memory_bytes=usable,
            loaded_estimated_bytes=loaded_estimate,
            candidate_estimated_bytes=candidate_estimate,
            projected_estimated_bytes=projected,
            available_bytes=max(usable - loaded_estimate, 0),
            fits=fits,
            unknown_loaded_model_keys=tuple(unknown_loaded),
        )

    def sequential_chat_queue(
        self,
        *,
        models: Iterable[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Plan every chat-capable local model as an exclusive sequential queue."""

        inventory = list(self.list_models() if models is None else models)
        chat_models = [
            model for model in inventory if model.get("type") in CHAT_MODEL_TYPES
        ]
        queue: list[dict[str, Any]] = []
        for position, model in enumerate(chat_models, start=1):
            model_key = model.get("modelKey")
            if not isinstance(model_key, str) or not model_key:
                raise ValueError("chat model inventory record is missing modelKey")
            estimate = self.estimate_fit(model_key, models=inventory, loaded=())
            queue.append(
                {
                    "position": position,
                    "model_key": model_key,
                    "display_name": model.get("displayName", model_key),
                    "estimated_required_bytes": estimate.candidate_estimated_bytes,
                    "fits_when_loaded_alone": estimate.fits,
                    "load_policy": "exclusive",
                    "unload_before_next": True,
                }
            )
        return queue

    def _estimated_runtime_bytes(self, model_size_bytes: int) -> int:
        return math.ceil(model_size_bytes * self.memory_multiplier)


def _command_value(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    normalized = value.strip()
    if normalized.startswith("-") or "\x00" in normalized:
        raise ValueError(f"{name} is not a safe command value")
    return normalized


def _positive_int(value: Any, name: str) -> int:
    if not _is_positive_int(value):
        raise ValueError(f"{name} must be a positive integer")
    return value


def _is_positive_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value >= 1


def _is_non_negative_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value >= 0


def _model_size(model: dict[str, Any], model_key: str) -> int:
    size = model.get("sizeBytes")
    if not _is_non_negative_int(size):
        raise ValueError(f"model {model_key!r} has no valid sizeBytes estimate")
    return size


def _finite_seconds(value: Any, name: str, *, allow_zero: bool) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
        or (not allow_zero and value == 0)
    ):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a {qualifier} finite number")
    return float(value)


__all__ = [
    "DEFAULT_COMMAND_TIMEOUT_SECONDS",
    "DEFAULT_LOAD_POLL_INTERVAL_SECONDS",
    "DEFAULT_LOAD_POLL_TIMEOUT_SECONDS",
    "DEFAULT_MEMORY_MULTIPLIER",
    "DEFAULT_RESERVED_MEMORY_BYTES",
    "DEFAULT_TOTAL_MEMORY_BYTES",
    "FitEstimate",
    "LMStudioRuntime",
]
