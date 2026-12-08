"""
Level 1 — 坡地作业场景：轮胎动力学 + 侧坡重力滑移 + 天线横滚补偿 + 滑移扰动观测器

Plant   : dynamic bicycle model (linear tyres, m=5 t tractor) with the gravity component of a side slope.
          On a side slope the tractor "crabs" downhill; the drift direction flips on the return pass.
Terrain : field slopes down towards -y; slope ramps 0 -> 8 deg -> 0 along the rows (x = 40..130 m).
          Vehicle roll phi = theta(x) * cos(psi)  (right side down = positive).
Antenna : RTK antenna 3.0 m above the ground. A roll phi moves it h*sin(phi) sideways
          (8 deg -> 0.42 m!). Terrain compensation uses the IMU roll angle (0.1 deg noise, 0.2 deg bias).
DOB     : 2-state Kalman filter on [e_y, d] with e_y' = v*sin(e_psi) + d estimates the lateral drift
          velocity d (slip). LQI then holds a crab angle e_psi* = -asin(d/v) instead of waiting for the
          integrator; the integrator keeps handling the steering zero offset.
"""
import numpy as np
import sim
from sim import DEG, L, TAU, RATE, DMAX, DT, DT_C, wrap

# ---- tractor parameters (mid-size 2WD tractor, rear tyres stiffer)
M, IZ = 5000.0, 10000.0          # mass [kg], yaw inertia [kg m^2]
A_CG, B_CG = 1.2, 1.3             # CG to front / rear axle [m]  (A_CG + B_CG = L)
CF, CR = 60000.0, 100000.0        # cornering stiffness front / rear [N/rad]
G = 9.81
H_ANT = 3.0                       # antenna height [m]
TYRE_SCALE = 0.75                 # plant tyre stiffness / controller nominal (soft soil: controller does not know)
SLOPE_MAX = 8 * DEG
assert abs(A_CG + B_CG - L) < 1e-9
K_US = M / L * (B_CG / CF - A_CG / CR)     # understeer gradient [rad / (m/s^2)]


def dyn_feedforward(kappa, v, phi=0.0):
    """steady state from the linear-tyre model. The tyres must supply m*(v^2*kappa + g*sin(phi)):
    steer = atan(L*kappa) + K_us*a ;  rear-axle drift velocity = v*alpha_r, alpha_r = -m*a_cg*a/(L*C_r)"""
    ay = v * v * kappa + G * np.sin(phi)
    return np.arctan(L * kappa) + K_US * ay, v * (-M * A_CG * ay / (L * CR))


def slope(x):
    """terrain side-slope angle (down towards -y) as a function of field x [m]"""
    return SLOPE_MAX * np.interp(x, [40, 60, 110, 130], [0, 1, 1, 0])


def roll(x, psi):
    return slope(x) * np.cos(psi)


def dyn_step(s, u_delta, v, phi, tyre=TYRE_SCALE):
    """s = [X, Y, psi, vy, r, delta_actual]; explicit Euler at DT (stable: tyre pole ~ -13..-21 1/s)"""
    X, Y, psi, vy, r, d = s
    af = d - np.arctan((vy + A_CG * r) / v)      # exact velocity angles: zero slip <=> tan(delta) = L*kappa
    ar = -np.arctan((vy - B_CG * r) / v)
    Fyf, Fyr = tyre * CF * af, tyre * CR * ar
    Fg = -M * G * np.sin(phi)                     # right side down -> pushed to the right (-y body)
    vy_dot = (Fyf * np.cos(d) + Fyr + Fg) / M - v * r
    r_dot = (A_CG * Fyf * np.cos(d) - B_CG * Fyr) / IZ
    d_dot = np.clip((np.clip(u_delta, -DMAX, DMAX) - d) / TAU, -RATE, RATE)
    return np.array([X + (v * np.cos(psi) - vy * np.sin(psi)) * DT,
                     Y + (v * np.sin(psi) + vy * np.cos(psi)) * DT,
                     wrap(psi + r * DT),
                     vy + vy_dot * DT,
                     r + r_dot * DT,
                     np.clip(d + d_dot * DT, -DMAX, DMAX)])


class DriftObserver:
    """Kalman filter on x = [e_y, d]:  e_y(k+1) = e_y + DT_C*(v*sin(e_psi) + d),  d random walk."""

    def __init__(self):
        self.x = np.zeros(2)
        self.P = np.diag([0.1, 0.05])
        self.Q = np.diag([1e-5, 5e-6])             # slow on purpose: a fast drift estimate forms an oscillating loop with LQI above ~3 m/s
        self.R = 0.02 ** 2

    def step(self, e_y_meas, e_psi, v, d_known=0.0):
        F = np.array([[1, DT_C], [0, 1]])
        self.x = F @ self.x + np.array([DT_C * (v * np.sin(e_psi) + d_known), 0])
        self.P = F @ self.P @ F.T + self.Q
        Hm = np.array([1.0, 0.0])
        S = Hm @ self.P @ Hm + self.R
        K = self.P @ Hm / S
        self.x = self.x + K * (e_y_meas - self.x[0])
        self.P = (np.eye(2) - np.outer(K, Hm)) @ self.P
        self.x[1] = np.clip(self.x[1], -0.4, 0.4)
        return self.x[1]


def rear_axle(s):
    """control / antenna reference point: rear-axle centre (no lateral velocity without tyre slip)"""
    return s[:2] - B_CG * np.array([np.cos(s[2]), np.sin(s[2])])


def run(ctrl="lqi", v=2.5, seed=0, bias_deg=1.0, loss=0.02, roll_comp=True, dob=True, slope_on=True,
        log=True, mpc=None, dyn_ff=True, slope_ff=True, tyre=TYRE_SCALE):
    rng = np.random.default_rng(seed)
    path = sim.make_field_path()
    s = np.array([-5.0 + B_CG * np.cos(10 * DEG), 1.0 + B_CG * np.sin(10 * DEG), 10 * DEG, 0.0, 0.0, 0.0])
    gyro_b, roll_b = 0.5 * DEG, 0.2 * DEG
    ekf = sim.EKF([-5.0, 1.0, s[2], 0.0])
    K = sim.lqr_gain(v, integral=True) if ctrl == "lqi" else None
    obs = DriftObserver()
    i_near, integ, d_hat = 0, 0.0, 0.0
    u_act, u_cmd, last_cnt, counter = 0.0, 0.0, None, 0
    rec, solve_ms = [], []
    t, k, n_ctrl = 0.0, 0, int(round(DT_C / DT))
    end_idx = len(path["x"]) - 1
    while i_near < end_idx - 20 and t < 400:
        pr = rear_axle(s)
        phi = roll(pr[0], s[2]) if slope_on else 0.0
        if k % n_ctrl == 0:
            # --- RTK antenna position is displaced sideways by roll
            nl = np.array([-np.sin(s[2]), np.cos(s[2])])         # body-left unit vector
            ant = pr - H_ANT * np.sin(phi) * nl                  # antenna mounted above the rear axle
            z = np.r_[ant + rng.normal(0, 0.02, 2), wrap(s[2] + rng.normal(0, 0.2 * DEG))]
            phi_m = 0.0
            if roll_comp:                                         # terrain compensation with IMU roll
                phi_m = phi + roll_b + rng.normal(0, 0.1 * DEG)
                z[:2] = z[:2] + H_ANT * np.sin(phi_m) * np.array([-np.sin(z[2]), np.cos(z[2])])
            ekf.update(z)
            est = ekf.x[:3]
            i_near, e_y = sim.project(path, est[0], est[1], i_near)
            e_psi = wrap(est[2] - path["th"][i_near])
            j = min(end_idx, i_near + int(sim.PREVIEW_T * v / path["ds"]))
            if dyn_ff:
                phi_ff = phi_m if slope_ff else 0.0            # slope feed-forward from IMU roll
                ff, d_ff = dyn_feedforward(path["k"][j], v, phi_ff)
                _, d_ff_now = dyn_feedforward(path["k"][i_near], v, phi_ff)
            else:
                ff, d_ff, d_ff_now = np.arctan(L * path["k"][j]), 0.0, 0.0
            if dob:                       # observer estimates the residual drift (slope, model error)
                d_hat = obs.step(e_y, e_psi, v, d_ff_now)
            if ctrl == "lqi":
                if path["seg"][i_near] != 1 and abs(e_y) < 0.15 and abs(s[5]) < DMAX - 2 * DEG:
                    integ = np.clip(integ + e_y * DT_C, -0.15, 0.15)
                crab = np.arcsin(np.clip((d_hat + d_ff) / v, -0.5, 0.5))   # heading that cancels the drift
                zst = np.array([np.clip(e_y, -sim.EY_SAT, sim.EY_SAT), e_psi + crab, s[5] - ff, integ])
                u = ff - K @ zst
            else:                                                 # ctrl == "mpc" (level 2)
                r_meas = s[4] + gyro_b + rng.normal(0, 0.02 * DEG) - ekf.x[3]       # gyro minus estimated bias
                u, ms = mpc.control(path, i_near, e_y, e_psi, s[5], d_hat, u_cmd, r_meas,
                                    phi_m if slope_ff else 0.0)
                solve_ms.append(ms)
            u_cmd = float(np.clip(u, -DMAX, DMAX))
            cid, frame = sim.can_encode(u_cmd, v, counter); counter = (counter + 1) % 16
            if rng.random() >= loss:
                msg = sim.can_decode(cid, frame, last_cnt)
                if msg is not None:
                    u_act, last_cnt = msg["delta"], msg["counter"]
            if log:
                ti, ey_true = sim.project(path, pr[0], pr[1], i_near)
                rec.append((t, pr[0], pr[1], ey_true, e_y, np.degrees(s[5]), path["seg"][ti],
                            np.degrees(phi), d_hat, s[3] - B_CG * s[4]))
        r_meas = s[4] + gyro_b + rng.normal(0, 0.02 * DEG)
        ekf.predict(v, r_meas, DT)
        s = dyn_step(s, u_act + bias_deg * DEG, v, phi, tyre)
        t += DT; k += 1
    return np.array(rec), np.array(solve_ms)


def metrics(rec):
    t, x, ey, seg = rec[:, 0], rec[:, 1], rec[:, 3], rec[:, 6]
    turn_end = t[seg == 1].max()
    rows = (seg != 1) & (t > 20) & ~((t > turn_end) & (t < turn_end + 10))
    slope_zone = rows & (x > 40) & (x < 130)                 # slope ramps in/out + 8 deg plateau
    tu = seg == 1
    return dict(row_rms_cm=100 * np.sqrt(np.mean(ey[rows] ** 2)),
                row_max_cm=100 * np.max(np.abs(ey[rows])),
                slope_max_cm=100 * np.max(np.abs(ey[slope_zone])),
                turn_rms_cm=100 * np.sqrt(np.mean(ey[tu] ** 2)),
                turn_max_cm=100 * np.max(np.abs(ey[tu])))


def mc(n=10, **kw):
    ms = [metrics(run(seed=s, **kw)[0]) for s in range(n)]
    return {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}


if __name__ == "__main__":
    import json, warnings; warnings.filterwarnings("ignore")
    # all cases: 2.5 m/s, 1 deg steering zero offset, 2% CAN loss, plant tyres 25% softer than nominal
    cases = {
        "flat | kinematic feed-forward": dict(slope_on=False, dob=False, dyn_ff=False),
        "flat | + tyre-model feed-forward": dict(slope_on=False, dob=False),
        "8deg slope | no terrain compensation": dict(roll_comp=False, dob=False, slope_ff=False),
        "8deg slope | + terrain compensation": dict(dob=False, slope_ff=False),
        "8deg slope | + slope feed-forward (IMU roll)": dict(dob=False),
        "8deg slope | + drift observer (full LQI)": dict(),
    }
    R = {k_: mc(**kw) for k_, kw in cases.items()}
    for k_, m in R.items():
        print(f"{k_:48s}", {a: round(b, 2) for a, b in m.items()})
    json.dump(R, open("results_field.json", "w"), indent=1)
