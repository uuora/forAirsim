"""Apply the predicted field constraint to G4 search and final selection."""
from dual_target_control.route_curve import decode_route

from .g4_attitude_plan import AttitudePlanning
from .g4_field_guard import clearances, field_guard


class FieldConstrainedPlanning(AttitudePlanning):
    def __init__(self, parent, response, reserve_m, *, solver_options=None):
        field_guard([0.] * 6, reserve_m)
        super().__init__(parent, response, solver_options=solver_options)
        self.reserve_m = reserve_m

    def reforecast(self, ref):
        curve = decode_route(ref["plan"])
        prediction, state, _ = self.forecast.predict(curve, return_states=True)
        position = state[:, :3] * [1., 1., -1.]
        bounds = curve.spec["small_field"]["bounds_zup_m"]
        faces = clearances(position.min(axis=0), position.max(axis=0), bounds)
        return dict(ref, translational_prediction=ref["predicted"], predicted=prediction,
                    field=dict(field_guard(faces, self.reserve_m), clearances_m=faces))

    def reference(self, label, clock):
        ref = super().reference(label, clock)
        field = ref["field"]
        self.log[-1]["field"] = field
        if not field["accepted"]:
            raise ValueError(f'Predicted field clearance at {field["face"]}: {field["residual_m"]:+.6f} m')
        return ref

    def guarded(self, refs):
        # Exclude inherited candidates from the parent's quality selector.
        eligible = dict(refs)
        for label in ("rapid", "balanced"):
            ref = refs[label]
            if not ref["field"]["accepted"]:
                eligible[label] = dict(ref, predicted=dict(ref["predicted"], ordered=False))
        return super().guarded(eligible)

    def plan(self):
        refs = super().plan()
        return {label: dict(ref, preflight_status="ready" if ref["field"]["accepted"] else "field_rejected")
                for label, ref in refs.items()}
