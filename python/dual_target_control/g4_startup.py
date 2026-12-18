"""G4-only display preparation and monotonic timing of the first tracking sample."""
from copy import deepcopy
from pathlib import Path
from threading import get_ident
from time import perf_counter

import numpy as np

from .g4_observation import HoldAcceptedHeading
from .route_curve import RouteCurve


class PreviewCurve(RouteCurve):
    """Use the frozen display polyline only for the identical display query."""

    def __init__(self, curve):
        super().__init__(curve.segments, curve.waypoint_times, curve.spec)
        self.display_grid = np.linspace(0., self.duration_s, 180)
        self.display = super().sample(self.display_grid)
        self.display_hits = 0

    def sample(self, t, derivative=0):
        if (derivative == 0 and isinstance(t, np.ndarray) and t.shape == self.display_grid.shape
                and np.array_equal(t, self.display_grid)):
            self.display_hits += 1
            return self.display.copy()
        return super().sample(t, derivative)


class InstrumentedStart(HoldAcceptedHeading):
    additional_source_paths = HoldAcceptedHeading.additional_source_paths + [Path(__file__).resolve()]
    cache_preview = False

    def _decode_reference(self, plan, factor):
        curve = super()._decode_reference(plan, factor)
        return PreviewCurve(curve) if self.cache_preview else curve

    def _start(self):
        self.transition = dict(cached=self.cache_preview)
        super()._start()
        self.transition["after_start_s"] = perf_counter()

    def _rise(self, height):
        super()._rise(height)
        self.transition["settled_s"] = perf_counter()

    def _read_state(self):
        timing = getattr(self, "transition", None)
        if not timing or "settled_s" not in timing or "first_sample_s" in timing:
            return super()._read_state()
        begin = perf_counter()
        result = super()._read_state()
        timing.setdefault("reads", []).append([begin, perf_counter()])
        return result

    def _tracking_sample(self, p, v, yaw, stamp, observed):
        if self.live_previous_stamp is None:
            self.transition.update(first_sample_s=perf_counter(),
                                   last_hold_s=self.preparation_rows[-1]["host_monotonic_s"],
                                   last_stamp_ns=int(self.preparation_rows[-1]["sim_timestamp_ns"]),
                                   first_stamp_ns=int(stamp),
                                   cache_hits=getattr(self.live_curve, "display_hits", 0))
        return super()._tracking_sample(p, v, yaw, stamp, observed)


class PrecomputedStart(InstrumentedStart):
    cache_preview = True


class CompactStart(PrecomputedStart):
    """The control thread needs only the current state and targets during handoff."""

    def _settle(self, goal, stage, timeout, *, yaw_target=None):
        self._handoff_thread = get_ident()
        self.transition.update(snapshot_reads=0, snapshot_s=0.)
        return super()._settle(goal, stage, timeout, yaw_target=yaw_target)

    def snapshot(self):
        if get_ident() != getattr(self, "_handoff_thread", None):
            return super().snapshot()
        begin = perf_counter()
        with self._lock:
            state = {field: deepcopy(self._snap[field]) for field in
                     ("position", "velocity", "yaw", "targets")}
        self.transition["snapshot_reads"] += 1
        self.transition["snapshot_s"] += perf_counter()-begin
        return state

    def _start(self):
        try:
            super()._start()
        finally:
            self._handoff_thread = None
