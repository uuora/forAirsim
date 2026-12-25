"""Offline SmallField center-position screening from a fixed attitude forecast.

This check does not change the reference, controller or measured acceptance.
Positive clearances at the forecast ticks do not certify continuous containment.
"""
from math import isfinite


FACES = ("x_min","y_min","z_min","x_max","y_max","z_max")
BOUNDS = ((0.,0.,0.),(8.,8.,2.5))
ROUNDOFF = 1e-9


def clearances(lower, upper, bounds=BOUNDS):
    if (len(lower)!=3 or len(upper)!=3 or len(bounds)!=2 or any(len(x)!=3 for x in bounds)
            or not all(isfinite(x) for a in (lower,upper,*bounds) for x in a)
            or any(a>b for a,b in zip(lower,upper)) or any(a>=b for a,b in zip(*bounds))):
        raise ValueError("Expected finite, ordered three-dimensional bounds")
    return tuple(float(a-b) for a,b in zip(lower,bounds[0]))+tuple(float(a-b) for a,b in zip(bounds[1],upper))


def field_guard(distances, reserve=0.):
    """Return the most constrained face and residual clearance. A zero reserve includes equality."""
    if (not isfinite(reserve) or reserve<0. or len(distances)!=6 or not all(map(isfinite,distances))):
        raise ValueError("Invalid screen parameters")
    face = min(range(6),key=distances.__getitem__)
    margin = distances[face]-reserve
    return dict(face=FACES[face],minimum_m=distances[face],reserve_m=reserve,
                residual_m=margin,accepted=margin>=-ROUNDOFF)


def reserve_from_development(samples):
    """Worst one-sided face clearance overestimate on completed development trajectories."""
    observed = []
    for predicted,measured in samples:
        field_guard(predicted)
        field_guard(measured)
        observed.append(max(p-q for p,q in zip(predicted,measured)))
    if not observed:
        raise ValueError("No complete development trajectories")
    return max(0.,max(observed))


def forecast_clearances(model, curve, expected):
    """Use the unmodified roll-out, including the post-end holding interval."""
    result,state,_ = model.predict(curve,return_states=True)
    if result != expected:
        raise ValueError("Recomputed forecast disagrees with the frozen prediction")
    pos = state[:,:3]*[1.,1.,-1.]
    bounds = curve.spec["small_field"]["bounds_zup_m"]
    if tuple(map(tuple,bounds)) != BOUNDS:
        raise ValueError("Different SmallField bounds")
    return clearances(pos.min(axis=0),pos.max(axis=0),bounds)
