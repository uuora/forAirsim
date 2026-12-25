"""Opt-in host timing around the SmallField state read and tracking tick."""
from collections import deque
import json
from pathlib import Path
from time import perf_counter

from .g4_polling import BatchStatus


class SampleTiming(BatchStatus):
    additional_source_paths = BatchStatus.additional_source_paths + [Path(__file__).resolve()]

    def _start(self):
        self._recent_ticks = deque(maxlen=16)
        super()._start()

    def _tick(self, dt):
        self._timed_tick = dict(start_s=perf_counter())
        try:
            return super()._tick(dt)
        finally:
            self._timed_tick["end_s"] = perf_counter()
            self._recent_ticks.append(self._timed_tick)
            self._timed_tick = None

    def _read_state(self):
        tick = getattr(self, "_timed_tick", None)
        if tick is None:
            return super()._read_state()
        tick["read_start_s"] = perf_counter()
        try:
            return super()._read_state()
        finally:
            tick["read_end_s"] = perf_counter()

    def _tracking_sample(self, p, v, yaw, stamp, observed):
        tick = self._timed_tick
        tick["sim_timestamp_ns"] = stamp
        try:
            return super()._tracking_sample(p, v, yaw, stamp, observed)
        except RuntimeError:
            if self.tracking_fault is not None:
                tick["fault_detected_s"] = perf_counter()
                evidence = dict(clock="perf_counter seconds", ticks=[*self._recent_ticks, tick],
                                fault=self.tracking_fault)
                (self._run_dir / "sample_timing_fault.json").write_text(
                    json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            raise
