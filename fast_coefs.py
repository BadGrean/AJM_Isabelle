"Opcjonalne przyspieszenie modelu"

import numpy as np
from scipy.interpolate import PchipInterpolator

import model

_NODES_DEG = np.linspace(-180.0, 180.0, 73)
_HULL_NODES = np.linspace(0.0, 6.0, 13)


def _wrap(attack):
    # identycznie jak w model.py
    if attack > np.pi:
        attack = np.mod(attack + np.pi, 2 * np.pi) - np.pi
    elif attack < -np.pi:
        attack = np.mod(attack - np.pi, -2 * np.pi) + np.pi
    return attack


def _make_coef(original):
    values = [original(np.deg2rad(a)) for a in _NODES_DEG]
    cl = PchipInterpolator(_NODES_DEG, [v[0] for v in values])
    cd = PchipInterpolator(_NODES_DEG, [v[1] for v in values])

    def coef(attack):
        a = np.rad2deg(_wrap(attack))
        return cl(a), cd(a)
    return coef


def install():
    if getattr(model, "_fast_installed", False):
        return
    model.sailcoef = _make_coef(model.sailcoef)
    model.ruddercoef = _make_coef(model.ruddercoef)
    model.keelcoef = _make_coef(model.keelcoef)
    hull = PchipInterpolator(_HULL_NODES, [model.resistancehull(v) for v in _HULL_NODES],
                             extrapolate=True)
    model.resistancehull = lambda v: hull(v)
    model._fast_installed = True
