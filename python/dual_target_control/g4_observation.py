"""Isolated G4 observation variant. Original tracking is unchanged through acceptance."""
from pathlib import Path

from .settling_live import SettlingRuntime


class HoldAcceptedHeading(SettlingRuntime):
    additional_source_paths = SettlingRuntime.additional_source_paths + [Path(__file__).resolve()]

    def _desired_heading(self, p, reference_velocity):
        if self.end_stamp is not None:
            return self.live_yaw
        return super()._desired_heading(p, reference_velocity)
