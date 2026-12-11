import numpy as np

from cfdr.phase_protocol import is_catch, sat_T, tau_const

DEFAULTS = dict(
    koff0=0.1, dx_off=0.5, kon0=0.02, dx_on=0.2, lambda0=0.0, lambda1=0.08, lambda2=0.08, N=5
)
GRID = {
    "const": np.array([0.0, 2.0, 5.0, 10.0, 20.0, 60.0]),
    "sat": np.array([2.0, 5.0, 10.0, 20.0, 60.0]),
    "ramp": np.geomspace(0.03, 10, 4),
}


def test_catch_default_in_all_protocols_and_slip_without_lambda1():
    for proto, grid in GRID.items():
        assert is_catch(proto, DEFAULTS, grid)[0]
        assert not is_catch(proto, dict(DEFAULTS, lambda1=0.0), grid)[0]


def test_regression_values():
    # sat_T from the exact ODE; tau_const(10 pN) agrees with cfdr.mfpt
    assert abs(sat_T(10.0, DEFAULTS, 5, 5) - 30.59) < 0.2
    assert abs(tau_const(10.0, DEFAULTS, 5, 5) - 29.46) < 0.1
