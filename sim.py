"""
agri-autosteer-sim
农机自动导航路径跟踪控制仿真：车辆运动学 + 转向执行器 + GNSS/IMU 融合 + CAN 指令链路 + 四种规控算法对比

Vehicle : kinematic bicycle model (tractor, wheelbase L), steering actuator = 1st-order lag + rate/angle limits
          + mechanical zero offset (installation error)
Sensing : RTK-GNSS 10 Hz (pos sigma 2 cm, dual-antenna heading sigma 0.2 deg), gyro 100 Hz (bias + noise)
          -> EKF [x, y, psi, b_gyro]
Control : 10 Hz, Pure Pursuit / Stanley / LQR (LQI: lateral+heading+steer states + integral, curvature feed-forward)
Comms   : steering command sent as J1939-style CAN frame (int16, 0.01 deg, rolling counter, checksum),
          random frame loss -> actuator holds last valid command
"""
import numpy as np
from scipy.linalg import expm, solve_discrete_are
import json

DEG = np.pi / 180
L = 2.5            # wheelbase [m]
TAU = 0.15         # steering actuator time constant [s]
RATE = 30 * DEG    # steering rate limit [rad/s]
DMAX = 35 * DEG    # steering angle limit [rad]
DT = 0.01          # plant step [s]
DT_C = 0.1         # control / GNSS period [s]
PREVIEW_T = 0.5    # curvature preview time [s]
EY_SAT = 0.5       # lateral-error saturation for line acquisition [m]


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ---------------------------------------------------------------- path
def make_field_path(straight=150.0, radius=6.0, ds=0.05):
    """AB line east -> headland U-turn (left, radius r) -> AB line west."""
    pts = []
    s1 = np.arange(0, straight, ds)
    pts += [(x, 0.0, 0.0, 0.0) for x in s1]
    th = np.arange(0, np.pi, ds / radius)
    pts += [(straight + radius * np.sin(t), radius - radius * np.cos(t), t, 1 / radius) for t in th]
    s2 = np.arange(0, straight, ds)
    pts += [(straight - x, 2 * radius, np.pi, 0.0) for x in s2]
    p = np.array(pts)
    seg = np.r_[np.zeros(len(s1)), np.ones(len(th)), 2 * np.ones(len(s2))]
    return dict(x=p[:, 0], y=p[:, 1], th=p[:, 2], k=p[:, 3], seg=seg, ds=ds)


def project(path, x, y, i0, win=200):
    lo, hi = max(0, i0 - 20), min(len(path["x"]), i0 + win)
    d2 = (path["x"][lo:hi] - x) ** 2 + (path["y"][lo:hi] - y) ** 2
    i = lo + int(np.argmin(d2))
    dx, dy = x - path["x"][i], y - path["y"][i]
    th = path["th"][i]
    e_y = -np.sin(th) * dx + np.cos(th) * dy
    return i, e_y


# ---------------------------------------------------------------- CAN codec (mirrors cpp/autosteer.hpp)
CAN_ID_STEER = 0x0CAD2A27   # 29-bit, priority 3, PGN 0xAD00 (proprietary), SA 0x27


def can_encode(delta_rad, speed_mps, counter):
    a = int(np.clip(round(delta_rad / DEG * 100), -32768, 32767))
    v = int(np.clip(round(speed_mps * 100), 0, 65535))
    b = [a & 0xFF, (a >> 8) & 0xFF, v & 0xFF, (v >> 8) & 0xFF, 0x01, 0xFF, counter & 0x0F]
    b.append(sum(b) & 0xFF)
    return CAN_ID_STEER, bytes(b)


def can_decode(cid, data, last_counter):
    if cid != CAN_ID_STEER or len(data) != 8:
        return None
    if (sum(data[:7]) & 0xFF) != data[7]:
        return None
    a = data[0] | (data[1] << 8)
    a = a - 65536 if a >= 32768 else a
    cnt = data[6] & 0x0F
    return dict(delta=a / 100 * DEG, speed=(data[2] | data[3] << 8) / 100, counter=cnt,
                lost=(cnt - last_counter - 1) % 16 if last_counter is not None else 0)


# ---------------------------------------------------------------- controllers
def pure_pursuit(path, est, i_near, v):
    Ld = max(3.0, 1.2 * v)
    j = min(len(path["x"]) - 1, i_near + int(Ld / path["ds"]))
    alpha = wrap(np.arctan2(path["y"][j] - est[1], path["x"][j] - est[0]) - est[2])
    return np.arctan(2 * L * np.sin(alpha) / Ld)


def stanley(path, est, v, i_hint, k=1.2):
    fx, fy = est[0] + L * np.cos(est[2]), est[1] + L * np.sin(est[2])
    i, e_f = project(path, fx, fy, i_hint)
    e_psi = wrap(est[2] - path["th"][i])
    return -e_psi - np.arctan2(k * e_f, v + 0.5)


def lqr_gain(v, integral=True, q=(2.0, 1.0, 0.05, 0.08), r=4.0):
    """Discrete LQ(I) gain for error dynamics, ZOH at DT_C.
    states: [e_y, e_psi, delta~, int e_y]; input u~ (steer cmd minus curvature feed-forward)"""
    A = np.array([[0, v, 0, 0],
                  [0, 0, v / L, 0],
                  [0, 0, -1 / TAU, 0],
                  [1, 0, 0, 0]], float)
    B = np.array([[0], [0], [1 / TAU], [0]], float)
    n = 4 if integral else 3
    A, B = A[:n, :n], B[:n]
    M = expm(np.block([[A, B], [np.zeros((1, n + 1))]]) * DT_C)
    Ad, Bd = M[:n, :n], M[:n, n:]
    Q = np.diag(q[:n]); R = np.array([[r]])
    P = solve_discrete_are(Ad, Bd, Q, R)
    return np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad).ravel()


# ---------------------------------------------------------------- EKF
class EKF:
    def __init__(self, x0):
        self.x = np.array(x0, float)               # x, y, psi, b_gyro
        self.P = np.diag([1, 1, (5 * DEG) ** 2, (1 * DEG) ** 2])
        self.Q = np.diag([1e-4, 1e-4, (0.05 * DEG) ** 2, (0.002 * DEG) ** 2])
        self.R = np.diag([0.02 ** 2, 0.02 ** 2, (0.2 * DEG) ** 2])

    def predict(self, v, r_meas, dt):
        x, y, psi, b = self.x
        self.x = np.array([x + v * np.cos(psi) * dt, y + v * np.sin(psi) * dt, wrap(psi + (r_meas - b) * dt), b])
        F = np.eye(4); F[0, 2] = -v * np.sin(psi) * dt; F[1, 2] = v * np.cos(psi) * dt; F[2, 3] = -dt
        self.P = F @ self.P @ F.T + self.Q

    def update(self, z):
        H = np.zeros((3, 4)); H[0, 0] = H[1, 1] = H[2, 2] = 1
        yk = z - self.x[:3]; yk[2] = wrap(yk[2])
        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ yk; self.x[2] = wrap(self.x[2])
        self.P = (np.eye(4) - K @ H) @ self.P


# ---------------------------------------------------------------- simulation
def run(ctrl="lqi", v=2.5, seed=0, bias_deg=1.0, loss=0.02, use_ekf=True, log=False, preview=True):
    rng = np.random.default_rng(seed)
    path = make_field_path()
    truth = np.array([-5.0, 1.0, 10 * DEG])          # start 1 m off line, 10 deg heading error
    delta = 0.0
    gyro_b = 0.5 * DEG
    ekf = EKF([*truth, 0.0])
    K = lqr_gain(v, integral=(ctrl == "lqi")) if ctrl in ("lqr", "lqi") else None
    i_near, integ = 0, 0.0
    u_act, last_cnt, counter = 0.0, None, 0
    sent = lost = 0
    rec = []
    t, n_ctrl = 0.0, int(round(DT_C / DT))
    end_idx = len(path["x"]) - 1
    k = 0
    while i_near < end_idx - 20 and t < 400:
        r_true = v * np.tan(delta) / L
        if k % n_ctrl == 0:
            # --- GNSS measurement + fusion
            z = truth + rng.normal(0, [0.02, 0.02, 0.2 * DEG])
            if use_ekf:
                ekf.update(z); est = ekf.x[:3]
            else:
                est = z
            i_near, e_y = project(path, est[0], est[1], i_near)
            e_psi = wrap(est[2] - path["th"][i_near])
            kap = path["k"][i_near]
            if ctrl == "pp":
                u = pure_pursuit(path, est, i_near, v)
            elif ctrl == "stanley":
                u = stanley(path, est, v, i_near)
            else:
                # curvature preview feed-forward: compensate actuator lag + rate limit
                j = min(len(path["k"]) - 1, i_near + int(PREVIEW_T * v / path["ds"]))
                ff = np.arctan(L * path["k"][j]) if preview else np.arctan(L * kap)
                # anti-windup: conditional integration (straight rows only, |e_y| < 0.15 m, steer not saturated)
                if ctrl == "lqi" and path["seg"][i_near] != 1 and abs(e_y) < 0.15 and abs(delta) < DMAX - 2 * DEG:
                    integ = np.clip(integ + e_y * DT_C, -0.15, 0.15)
                # large-offset line acquisition: saturate lateral error so the linear LQ law does not command bang-bang steering
                zst = np.array([np.clip(e_y, -EY_SAT, EY_SAT), e_psi, delta - ff, integ])[:len(K)]
                u = ff - K @ zst
            u = float(np.clip(u, -DMAX, DMAX))
            # --- CAN link
            cid, frame = can_encode(u, v, counter); counter = (counter + 1) % 16; sent += 1
            if rng.random() >= loss:
                msg = can_decode(cid, frame, last_cnt)
                if msg is not None:
                    u_act = msg["delta"]; lost += msg["lost"]; last_cnt = msg["counter"]
            if log:
                ty_i, ey_true = project(path, truth[0], truth[1], i_near)
                rec.append((t, truth[0], truth[1], ey_true, e_y, np.degrees(delta), path["seg"][ty_i],
                            np.hypot(*(est[:2] - truth[:2])), np.hypot(*(z[:2] - truth[:2]))))
        # --- plant (100 Hz)
        d_dot = np.clip((np.clip(u_act + bias_deg * DEG, -DMAX, DMAX) - delta) / TAU, -RATE, RATE)
        delta = np.clip(delta + d_dot * DT, -DMAX, DMAX)
        truth = truth + np.array([v * np.cos(truth[2]), v * np.sin(truth[2]), v * np.tan(delta) / L]) * DT
        truth[2] = wrap(truth[2])
        if use_ekf:
            ekf.predict(v, r_true + gyro_b + rng.normal(0, 0.02 * DEG), DT)
        t += DT; k += 1
    return np.array(rec), dict(sent=sent, lost=lost)


def metrics(rec):
    t, ey, seg = rec[:, 0], rec[:, 3], rec[:, 6]
    # acquisition: first time |e_y| stays < 5 cm for 3 s
    acq = None
    ok = np.abs(ey) < 0.05
    for i in range(len(ok)):
        if ok[i:i + 30].all() and len(ok[i:i + 30]) == 30:
            acq = t[i]; break
    st = (seg != 1) & (t > 20)                            # straight rows after acquisition window
    # exclude 10 s after turn exit (re-entry transient) to report steady row accuracy
    turn_end = t[seg == 1].max() if (seg == 1).any() else 0
    st_steady = st & ~((t > turn_end) & (t < turn_end + 10))
    tu = seg == 1
    return dict(acq_s=acq,
                row_rms_cm=100 * np.sqrt(np.mean(ey[st_steady] ** 2)),
                row_max_cm=100 * np.max(np.abs(ey[st_steady])),
                row_mean_cm=100 * np.mean(ey[st_steady]),
                turn_rms_cm=100 * np.sqrt(np.mean(ey[tu] ** 2)),
                turn_max_cm=100 * np.max(np.abs(ey[tu])),
                est_err_cm=100 * np.sqrt(np.mean(rec[:, 7] ** 2)),
                gnss_err_cm=100 * np.sqrt(np.mean(rec[:, 8] ** 2)))


def mc(n=20, **kw):
    ms = [metrics(run(seed=s, log=True, **kw)[0]) for s in range(n)]
    out = {k: float(np.mean([m[k] for m in ms if m[k] is not None])) for k in ms[0]}
    out["acq_fail"] = sum(m["acq_s"] is None for m in ms)
    return out


if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    R = {"main": {}, "ablation": {}, "speed": {}, "can_loss": {}}
    for c in ["pp", "stanley", "lqr", "lqi"]:
        R["main"][c] = mc(ctrl=c)
    R["ablation"]["lqi_no_preview"] = mc(10, ctrl="lqi", preview=False)
    R["ablation"]["lqi_raw_gnss"] = mc(10, ctrl="lqi", use_ekf=False)
    R["ablation"]["lqi_no_bias"] = mc(10, ctrl="lqi", bias_deg=0.0)
    R["ablation"]["lqr_no_bias"] = mc(10, ctrl="lqr", bias_deg=0.0)
    for v in [1.5, 2.5, 3.5, 4.5]:
        R["speed"][str(v)] = mc(10, ctrl="lqi", v=v)
    for p in [0.0, 0.05, 0.2]:
        R["can_loss"][str(p)] = mc(10, ctrl="lqi", loss=p)
    json.dump(R, open("results.json", "w"), indent=1)
    for g in R:
        for k, m in R[g].items():
            print(g, k, {a: round(b, 2) for a, b in m.items()})
