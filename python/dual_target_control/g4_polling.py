"""Headless G4 batch polling. Flight, preparation, deadlines and cleanup are inherited."""
from copy import deepcopy
from pathlib import Path
from time import perf_counter, sleep

from .g4_startup import CompactStart


class BatchStatus(CompactStart):
    """Avoid copying polynomial coefficients, model witnesses and the trail at 20 Hz."""

    additional_source_paths = CompactStart.additional_source_paths + [Path(__file__).resolve()]
    fields = ("connected", "status", "running", "result_ready", "message", "run_dir")

    def batch_status(self):
        begin = perf_counter()
        with self._lock:
            acquired = perf_counter()
            data = {key: self._snap[key] for key in self.fields if key in self._snap}
            if data["status"] == "READY" and data["connected"]:
                data["dynamics"] = deepcopy(self._snap.get("dynamics"))
        end = perf_counter()
        costs = getattr(self, "poll_metrics", None)
        if costs is None:
            self.poll_metrics = costs = dict(reads=0, wait_s=0., hold_s=0., max_wait_s=0., max_hold_s=0.)
        costs["reads"] += 1
        for key, value in (("wait_s", acquired-begin), ("hold_s", end-acquired)):
            costs[key] += value
            costs["max_"+key] = max(costs["max_"+key], value)
        return data


def wait_for_status(runtime, predicate, timeout):
    """Same polling interval, errors, timeout and predicates as the original batch."""
    deadline = perf_counter() + timeout
    while perf_counter() < deadline:
        state = runtime.batch_status()
        if predicate(state):
            return state
        if state["status"] == "ERROR" and not state["running"]:
            raise RuntimeError(state["message"])
        sleep(.05)
    raise TimeoutError(runtime.batch_status()["message"])
