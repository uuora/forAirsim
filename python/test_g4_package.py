"""Offline tests for the public G4 wrapper."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from g4_package import G4Package, G4PackageError, select_reference, validate_package


def _reference(*, ready=True, fallback=None):
    return {
        "plan": {"timed_segments": []},
        "predicted": {"ordered": True, "end_passed": True, "observed": True,
                      "limited_ticks": False, "confirm_s": 1.0, "p95_m": 0.1,
                      "reexit": False},
        "field": {"accepted": True},
        "duration_s": 1.0,
        "preflight_status": "ready" if ready else "forecast_rejected",
        "fallback": fallback,
    }


class G4PackageTests(unittest.TestCase):
    def test_validate_requires_formal_modes(self):
        package = G4Package(1, {"g2": _reference()}, {}, [])
        with self.assertRaises(G4PackageError):
            validate_package(package)

    def test_select_ready_mode(self):
        refs = {key: _reference() for key in ("g2", "ab", "abc", "pace")}
        package = G4Package(1, refs, {}, [])
        selection = select_reference(package, "ab")
        self.assertEqual(selection.selected_mode, "ab")
        self.assertFalse(selection.used_fallback)

    def test_select_explicit_fallback(self):
        refs = {key: _reference() for key in ("g2", "ab", "abc", "pace")}
        refs["pace"] = _reference(ready=False, fallback="g2")
        package = G4Package(1, refs, {}, [])
        selection = select_reference(package, "pace")
        self.assertEqual(selection.selected_mode, "g2")
        self.assertTrue(selection.used_fallback)

    def test_unknown_mode_fails_closed(self):
        refs = {key: _reference() for key in ("g2", "ab", "abc", "pace")}
        package = G4Package(1, refs, {}, [])
        with self.assertRaises(G4PackageError):
            select_reference(package, "unknown")


if __name__ == "__main__":
    unittest.main()
