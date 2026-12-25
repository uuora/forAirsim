"""Public, offline wrapper for the frozen G4 planner.

This module does not connect to AirSim. It packages the existing G4Planning
implementation and keeps mode selection, fallback handling, and replay checks
in one small interface.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping

from trajectory_research.g4_ablation import safe
from trajectory_research.g4_braking import G4Planning


MODES = ("ab", "pace", "abc")
REQUIRED_REFERENCES = ("g2", "ab", "abc", "pace")


class G4PackageError(ValueError):
    """Raised when a G4 package or selection cannot be used safely."""


@dataclass(frozen=True)
class G4Selection:
    """Selected reference together with the requested mode and fallback state."""

    requested_mode: str
    selected_mode: str
    reference: Mapping[str, Any]
    used_fallback: bool


@dataclass
class G4Package:
    """Result of one offline G4 planning call."""

    seed: int
    references: dict[str, dict[str, Any]]
    wall: dict[str, float]
    log: list[dict[str, Any]]

    def select(self, mode: str = "ab", *, allow_fallback: bool = True) -> G4Selection:
        return select_reference(self, mode, allow_fallback=allow_fallback)


def _check_mode(mode: str) -> str:
    if mode not in MODES:
        raise G4PackageError(f"Unknown G4 mode {mode!r}. Choose one of {MODES!r}.")
    return mode


def _usable(reference: Mapping[str, Any]) -> bool:
    return reference.get("preflight_status") == "ready" and safe(reference)


def select_reference(package: G4Package, mode: str = "ab", *,
                     allow_fallback: bool = True) -> G4Selection:
    """Return an executable G4 reference, following an explicit stored fallback."""

    mode = _check_mode(mode)
    if mode not in package.references:
        raise G4PackageError(f"G4 package has no {mode!r} reference.")
    requested = package.references[mode]
    if _usable(requested):
        return G4Selection(mode, mode, requested, False)
    if not allow_fallback:
        raise G4PackageError(
            f"G4 mode {mode!r} is not ready: {requested.get('preflight_status', 'unknown')}"
        )
    fallback = requested.get("fallback")
    if not fallback or fallback == mode or fallback not in package.references:
        raise G4PackageError(
            f"G4 mode {mode!r} is not ready and has no usable stored fallback."
        )
    selected = package.references[fallback]
    if not _usable(selected):
        raise G4PackageError(
            f"G4 mode {mode!r} fallback {fallback!r} is not ready: "
            f"{selected.get('preflight_status', 'unknown')}"
        )
    return G4Selection(mode, fallback, selected, True)


def validate_package(package: G4Package) -> None:
    """Check the structural invariants needed by the public wrapper."""

    missing = [key for key in REQUIRED_REFERENCES if key not in package.references]
    if missing:
        raise G4PackageError(f"G4 package is missing references: {missing}")
    for key, reference in package.references.items():
        if not isinstance(reference, Mapping):
            raise G4PackageError(f"G4 reference {key!r} is not a mapping.")
        for field in ("plan", "predicted", "field", "duration_s"):
            if field not in reference:
                raise G4PackageError(f"G4 reference {key!r} is missing {field!r}.")


def load_g4_parent(path: str | Path) -> dict[str, Any]:
    """Load a frozen G4 parent record from JSON."""

    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_g4_response(folder: str | Path) -> Any:
    """Load the formal G4 response object using the repository's model loader."""

    from run_g4_b import load_model

    return load_model(Path(folder))


def plan_g4(parent: Mapping[str, Any], response: Any, seed: int,
            *, reserve_m: float = 0.0) -> G4Package:
    """Run the existing G4 planner and return a packaged result.

    ``parent`` and ``response`` are the same frozen parent/model records used by
    ``run_g4_formal.py``. Planning is offline and does not call AirSim.
    """

    if not isinstance(seed, int):
        raise G4PackageError("G4 seed must be an integer.")
    planner = G4Planning(parent, response, reserve_m)
    references = planner.plan(seed)
    package = G4Package(seed=seed, references=references,
                        wall=dict(planner.wall), log=list(planner.log))
    validate_package(package)
    return package


def replay_check(parent: Mapping[str, Any], response: Any,
                 package: G4Package, *, reserve_m: float = 0.0) -> dict[str, Any]:
    """Reforecast all packaged references and fail if a frozen result changes."""

    validate_package(package)
    planner = G4Planning(parent, response, reserve_m)
    checked = []
    for mode, reference in package.references.items():
        replay = planner.reforecast(reference)
        if replay.get("predicted") != reference.get("predicted"):
            raise G4PackageError(f"G4 replay changed predicted metrics for {mode!r}.")
        if replay.get("field") != reference.get("field"):
            raise G4PackageError(f"G4 replay changed field checks for {mode!r}.")
        checked.append(mode)
    return {"ok": True, "checked_modes": checked}

