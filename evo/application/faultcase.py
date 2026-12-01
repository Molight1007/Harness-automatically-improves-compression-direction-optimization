from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Mapping, Sequence

from evo.application.diagnose import (
    CATEGORIES,
    DiagnosisCase,
    DiagnosisComponent,
)
from evo.contracts.v4 import FrozenCase


class FaultCaseError(ValueError):
    """A failing trial cannot be turned into a diagnosis case."""


class FrozenCaseError(ValueError):
    """A frozen case cannot be created, stored or replayed."""


@dataclass(frozen=True)
class TrialFailure:
    trial_id: str
    task_id: str
    status: str
    reward: float | None
    trace: str

    @property
    def failed(self) -> bool:
        return self.status != "completed" or self.reward is None or self.reward < 1.0

    def as_dict(self) -> dict[str, object]:
        return {
            "trial_id": self.trial_id,
            "task_id": self.task_id,
            "status": self.status,
            "reward": self.reward,
            "trace": self.trace,
        }


def _read_json(path: Path, name: str) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FaultCaseError(f"{name} is missing: {path}") from exc
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FaultCaseError(f"{name} cannot be read: {path}: {exc}") from exc


def _reward(payload: dict[str, object]) -> float | None:
    verifier = payload.get("verifier_result")
    if not isinstance(verifier, dict):
        return None
    rewards = verifier.get("rewards")
    value = rewards.get("reward") if isinstance(rewards, dict) else verifier.get("reward")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FaultCaseError(f"verifier reward must be a number: {value!r}")
    return float(value)


def read_failure(
    trial_dir: str | Path,
    *,
    max_steps: int = 10,
    max_chars: int = 8_000,
    verifier_chars: int = 1_500,
    step_chars: int = 1_200,
) -> TrialFailure:
    for name, value in (
        ("max_steps", max_steps),
        ("max_chars", max_chars),
        ("verifier_chars", verifier_chars),
        ("step_chars", step_chars),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise FaultCaseError(f"{name} must be a positive integer: {value!r}")
    base = Path(trial_dir)
    if not base.is_dir():
        raise FaultCaseError(f"trial directory is not a directory: {trial_dir}")

    result = _read_json(base / "result.json", "result.json")
    if not isinstance(result, dict):
        raise FaultCaseError(f"result.json must be a JSON object: {trial_dir}")
    task_id = result.get("task_name")
    trial_id = result.get("trial_name")
    if not isinstance(task_id, str) or not task_id.strip():
        raise FaultCaseError(f"result.json has no task_name: {base}")
    if not isinstance(trial_id, str) or not trial_id.strip():
        raise FaultCaseError(f"result.json has no trial_name: {base}")
    reward = _reward(result)
    exception = result.get("exception_info")
    if exception is None:
        status = "completed" if reward is not None else "agent_error"
    elif isinstance(exception, dict):
        status = str(exception.get("exception_type") or "error")
    else:
        status = "error"

    trajectory_path = base / "agent" / "trajectory.json"
    if not trajectory_path.is_file():
        raise FaultCaseError(f"trajectory is missing: {trajectory_path}")
    trajectory = _read_json(trajectory_path, "trajectory")
    steps = trajectory.get("steps") if isinstance(trajectory, dict) else None
    if not isinstance(steps, list) or not steps:
        raise FaultCaseError(f"trajectory has no steps: {trajectory_path}")

    lines = [
        f"trial {trial_id} | task {task_id} | status {status} | reward {reward}",
        "",
    ]
    for step in steps[-max_steps:]:
        if not isinstance(step, dict):
            raise FaultCaseError(f"trajectory has a malformed step: {trajectory_path}")
        message = str(step.get("message") or "")
        if len(message) > step_chars:
            message = message[:step_chars] + " ...[step truncated]"
        lines.append(f"[{step.get('source') or 'unknown'}] {message}")
    verifier_path = base / "verifier" / "test-stdout.txt"
    if verifier_path.is_file():
        try:
            output = verifier_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            raise FaultCaseError(f"cannot read {verifier_path}: {exc}") from exc
        lines += ["", "--- verifier ---", output[-verifier_chars:].rstrip()]
    trace = "\n".join(lines).rstrip() + "\n"
    if len(trace) > max_chars:
        trace = "...[truncated]\n" + trace[-(max_chars):]
    return TrialFailure(
        trial_id=trial_id,
        task_id=task_id,
        status=status,
        reward=reward,
        trace=trace,
    )


def build_case(
    case_id: str,
    failure: TrialFailure,
    *,
    culprit: str,
    components: Sequence[DiagnosisComponent],
    category: str = "harness",
) -> DiagnosisCase:
    if not isinstance(failure, TrialFailure):
        raise FaultCaseError(f"failure must be a TrialFailure: {failure!r}")
    if not failure.failed:
        raise FaultCaseError(
            f"trial {failure.trial_id!r} did not fail; a fault case needs a failing run"
        )
    if category not in CATEGORIES:
        raise FaultCaseError(
            f"category must be one of {', '.join(CATEGORIES)}: {category!r}"
        )
    ids = [component.id for component in components]
    if culprit not in ids:
        raise FaultCaseError(f"culprit {culprit!r} is not in the component list")
    return DiagnosisCase(
        case_id=case_id,
        failure=failure.trace,
        components=tuple(components),
        culprit=culprit,
        category=category,
    )


def cases_payload(cases: Sequence[DiagnosisCase]) -> dict[str, object]:
    return {"schema": 1, "cases": [case.as_dict() for case in cases]}


def _case_id(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise FrozenCaseError("case_id must be a non-empty string")
    if "/" in value or "\\" in value or value in (".", ".."):
        raise FrozenCaseError(f"case_id must be a plain name: {value!r}")
    return value


def create_frozen_case(
    case_id: str,
    failure: TrialFailure,
    *,
    model: str,
    prompt_hash: str,
    retrieval_hash: str,
    tool_returns_hash: str,
    env_image: str,
    expect: Mapping[str, object],
) -> FrozenCase:
    """Create a broken FrozenCase; replay promotes it to frozen or drifted."""
    if not isinstance(failure, TrialFailure):
        raise FrozenCaseError("failure must be a TrialFailure")
    if not failure.failed:
        raise FrozenCaseError("a frozen case needs a failing run")
    if not isinstance(expect, Mapping) or not expect:
        raise FrozenCaseError("expect must be a non-empty mapping")
    for name, value in (
        ("model", model),
        ("prompt_hash", prompt_hash),
        ("retrieval_hash", retrieval_hash),
        ("tool_returns_hash", tool_returns_hash),
        ("env_image", env_image),
    ):
        if not isinstance(value, str) or not value.strip():
            raise FrozenCaseError(f"{name} must be a non-empty string")
    return FrozenCase(
        case_id=_case_id(case_id),
        task_id=failure.task_id,
        model=model,
        prompt_hash=prompt_hash,
        retrieval_hash=retrieval_hash,
        tool_returns_hash=tool_returns_hash,
        env_image=env_image,
        expect=dict(expect),
    )


def write_frozen_case(root: str | Path, case: FrozenCase) -> Path:
    if not isinstance(case, FrozenCase):
        raise FrozenCaseError("case must be a FrozenCase")
    target = Path(root).resolve() / "frozen_cases" / _case_id(case.case_id) / "case.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(case.as_dict(), ensure_ascii=False, indent=1, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return target


def read_frozen_case(root: str | Path, case_id: str) -> FrozenCase:
    target = (
        Path(root).resolve()
        / "frozen_cases"
        / _case_id(case_id)
        / "case.json"
    )
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FrozenCaseError(f"frozen case is missing: {target}") from exc
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FrozenCaseError(f"frozen case cannot be read: {target}: {exc}") from exc
    if not isinstance(payload, dict):
        raise FrozenCaseError(f"frozen case must be a JSON object: {target}")
    expect = payload.get("expect")
    if not isinstance(expect, dict) or not expect:
        raise FrozenCaseError(f"frozen case has no expect: {target}")
    return FrozenCase(
        case_id=_case_id(str(payload.get("case_id"))),
        task_id=str(payload.get("task_id") or ""),
        model=str(payload.get("model") or ""),
        prompt_hash=str(payload.get("prompt_hash") or ""),
        retrieval_hash=str(payload.get("retrieval_hash") or ""),
        tool_returns_hash=str(payload.get("tool_returns_hash") or ""),
        env_image=str(payload.get("env_image") or ""),
        expect=expect,
        replay_status=str(payload.get("replay_status") or "broken"),
        replay_10of10=bool(payload.get("replay_10of10") is True),
        trace_path=str(payload.get("trace_path") or ""),
    )


def replay_frozen_case(
    case: FrozenCase,
    runner: Callable[[FrozenCase], bool],
    *,
    k: int = 10,
) -> FrozenCase:
    """Replay k times; frozen only when all k runs reproduce the failure."""
    if not isinstance(case, FrozenCase):
        raise FrozenCaseError("case must be a FrozenCase")
    if not callable(runner):
        raise FrozenCaseError("runner must be callable")
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise FrozenCaseError("k must be a positive integer")
    reproduced = 0
    try:
        for _ in range(k):
            if bool(runner(case)):
                reproduced += 1
    except Exception:  # noqa: BLE001 - a broken replay is not a content verdict
        return replace(case, replay_status="broken", replay_10of10=False)
    ten_of_ten = k == 10 and reproduced == k
    return replace(
        case,
        replay_status="frozen" if ten_of_ten else "drifted",
        replay_10of10=ten_of_ten,
    )
