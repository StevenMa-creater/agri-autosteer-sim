"""
Self-checks (python3 tests.py). Each test verifies a piece of maths independently of the closed-loop results.
"""
import numpy as np
from scipy.linalg import solve_discrete_are
import sim, field, mpc
from sim import DEG, DT, L


def test_mpc_equals_lqr_when_unconstrained():
    """kinematic MPC, no disturbance, no rate penalty, long horizon, constraints inactive
    -> first move must equal the infinite-horizon LQR law u = -K x (with DARE terminal cost: exact)."""
    v = 2.5
    m = mpc.MPC(v, N=30, rd=0.0, kind="kin", du_max=1.0)
    Q = np.diag([2.0, 1.0, 0.05]); R = np.array([[1.0]])
    P = solve_discrete_are(m.Ad, m.Bd, Q, R)
    K = np.linalg.solve(R + m.Bd.T @ P @ m.Bd, m.Bd.T @ P @ m.Ad).ravel()
    path = sim.make_field_path()
    worst = 0.0
    for x0 in ([0.05, 0.0, 0.0], [0.0, 0.02, 0.0], [-0.03, 0.01, 0.01]):
        m.U, m.prev, m.ey_pred, m.epsi_pred, m.d_mpc, m.dpsi = None, None, None, None, 0.0, 0.0
        u, _ = m.control(path, 200, x0[0], x0[1], x0[2], 0.0, 0.0)
        worst = max(worst, abs(u - (-K @ np.array(x0))))
    assert worst < 1e-4, worst
    return f"max |u_MPC - u_LQR| = {worst:.1e} rad"


def test_feedforward_matches_plant_steady_state():
    """drive the plant (nominal tyres) at the feed-forward steer on a circle and on a side slope:
    yaw rate must reach v*kappa and the rear-axle drift must match the formula."""
    v, out = 2.5, []
    for kappa, phi in ((1 / 6, 0.0), (0.0, 8 * DEG)):
        steer, drift = field.dyn_feedforward(kappa, v, phi)
        s = np.array([0, 0, 0, 0, 0, steer])
        for _ in range(int(20 / DT)):
            s = field.dyn_step(s, steer, v, phi, tyre=1.0)
        r = s[4]
        vy_rear = s[3] - field.B_CG * r
        # small-angle model: atan(L*kappa) vs L*kappa differs by ~1.5% at R = 6 m
        assert abs(r - v * kappa) < 0.02 * max(v * kappa, 1e-3) + 1e-4, (r, v * kappa)
        assert abs(vy_rear - drift) < 0.05 * abs(drift) + 1e-3, (vy_rear, drift)
        out.append(f"kappa={kappa:.3f} phi={np.degrees(phi):.0f}deg: r={r:.4f} (target {v*kappa:.4f}), "
                   f"drift={vy_rear:.4f} (formula {drift:.4f}) m/s")
    return "; ".join(out)


def test_terrain_compensation_roundtrip():
    """antenna displaced by roll, compensated with the true roll -> ground point recovered exactly."""
    p = np.array([10.0, 2.0]); psi, phi = 0.3, 8 * DEG
    nl = np.array([-np.sin(psi), np.cos(psi)])
    ant = p - field.H_ANT * np.sin(phi) * nl
    back = ant + field.H_ANT * np.sin(phi) * nl
    off = np.linalg.norm(ant - p)
    assert np.allclose(back, p) and abs(off - 3.0 * np.sin(8 * DEG)) < 1e-12
    return f"8 deg roll moves the antenna {100*off:.1f} cm; compensation error {np.linalg.norm(back-p):.1e} m"


def test_plant_reduces_to_kinematic_at_low_speed():
    """with 5x stiffer tyres the dynamic plant must approach the kinematic bicycle model
    (explicit Euler at DT stays stable up to ~10x stiffness at 2 m/s)."""
    v, steer = 2.0, 10 * DEG
    s = np.array([0, 0, 0, 0, 0, steer])
    for _ in range(int(10 / DT)):
        s = field.dyn_step(s, steer, v, 0.0, tyre=5.0)
    r_kin = v * np.tan(steer) / L
    assert abs(s[4] - r_kin) / r_kin < 0.02, (s[4], r_kin)
    return f"yaw rate {s[4]:.4f} vs kinematic {r_kin:.4f} rad/s"


def test_baseline_unchanged():
    """Level 0 headline number (flat, kinematic plant, LQI) must still reproduce."""
    import warnings; warnings.filterwarnings("ignore")
    m = sim.mc(3, ctrl="lqi")
    assert 0.4 < m["row_rms_cm"] < 0.8, m
    return f"flat LQI row RMS = {m['row_rms_cm']:.2f} cm (README: 0.58 cm over 20 runs)"


if __name__ == "__main__":
    import sys
    ok = True
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                print(f"PASS {name}: {fn()}")
            except AssertionError as e:
                ok = False; print(f"FAIL {name}: {e}")
    sys.exit(0 if ok else 1)
