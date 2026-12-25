"""Extra endpoint observation for the G4-C SmallField campaign only."""
from pathlib import Path
from time import perf_counter

from .small_field_live import SmallFieldRuntime


class SettlingRuntime(SmallFieldRuntime):
    additional_source_paths = SmallFieldRuntime.additional_source_paths + [
        Path(__file__), Path(__file__).resolve().parents[2] / "configs/small_field_routes.json",
    ]
    landed_at = None

    def start(self):
        self.issued_at = perf_counter()
        self.end_stamp = None
        super().start()

    def _finish_tracking(self, t, duration, p, v):
        if self.end_stamp is not None:
            elapsed_ns = self.live_states[-1]["sim_timestamp_ns"] - self.end_stamp
            if elapsed_ns < self.config["settling_observation"]["extra_ns"]:
                return
        super()._finish_tracking(t, duration, p, v)

    def _complete_tracking(self):
        # The parent reaches this hook only after the original first-frame
        # acceptance. A failure still stops the flight immediately.
        if self.end_stamp is None:
            self.end_stamp = self.live_states[-1]["sim_timestamp_ns"]
            return
        super()._complete_tracking()

    def _compute_metrics(self, config):
        result = super()._compute_metrics(config)
        result["accepted_frame_ns"] = self.end_stamp
        result["start_to_tracking_wall_s"] = self.live_started_host_s - self.issued_at
        return result

    def _land(self):
        owned = self._flight_owned
        super()._land()
        if owned and not self._flight_owned:
            self.landed_at = perf_counter()
