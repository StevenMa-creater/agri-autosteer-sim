"""
Level 2 — 约束 MPC（线性时变预测 + 全时域曲率预瞄 + 转角 / 转角速率约束），OSQP 求解

Prediction model (ZOH at DT_C, horizon N):
    e_y'   = v*e_psi + d                          d   = observer drift + model-based rear-tyre slip at kappa_k
    e_psi' = (v/L)*(delta - K_us*v^2*kappa_k) - v*kappa_k
    delta' = (u + b - delta)/tau                  b   = steering zero offset, identified online
Cost    : sum x'Qx + x_N' P x_N + (u - u_ff)'R(u - u_ff) + R_d*(du)^2,   P = DARE terminal cost
Limits  : |u| <= 35 deg,  |u_k - u_{k-1}| <= 3 deg per 0.1 s (actuator rate 30 deg/s)
Offset-free tracking comes from the two disturbance estimates (d, b) instead of an integrator.
"""
import time
import numpy as np
import osqp
from scipy import sparse
from scipy.linalg import expm, solve_discrete_are
from sim import L, TAU, DMAX, DT_C, DEG
import field


def model(v, kind):
    """continuous error model x' = A x + B u + w.
    kind='kin': x = [e_y, e_psi, delta]
    kind='dyn': x = [e_y, e_psi, vy, r, delta]  (linear-tyre bicycle model, rear-axle reference point,
                 identical to the plant except slope gravity, which the drift observer covers)"""
    if kind == "kin":
        A = np.array([[0, v, 0], [0, 0, v / L], [0, 0, -1 / TAU]], float)
        B = np.array([[0], [0], [1 / TAU]], float)
        return A, B, np.diag([1, 1, 0])
    m, Iz, a, b, Cf, Cr = field.M, field.IZ, field.A_CG, field.B_CG, field.CF, field.CR
    A = np.zeros((5, 5))
    A[0, 1], A[0, 2], A[0, 3] = v, 1.0, -b                    # e_y'   = v e_psi + vy - b r
    A[1, 3] = 1.0                                             # e_psi' = r - v kappa
    A[2, 2] = -(Cf + Cr) / (m * v)
    A[2, 3] = (-Cf * a + Cr * b) / (m * v) - v
    A[2, 4] = Cf / m
    A[3, 2] = (-a * Cf + b * Cr) / (Iz * v)
    A[3, 3] = -(a * a * Cf + b * b * Cr) / (Iz * v)
    A[3, 4] = a * Cf / Iz
    A[4, 4] = -1 / TAU
    B = np.zeros((5, 1)); B[4, 0] = 1 / TAU
    return A, B, np.diag([1, 1, 0, 0, 0])


class MPC:
    def __init__(self, v, N=20, q=(2.0, 1.0), r=1.0, rd=1.0, du_max=3 * DEG, kind="dyn", d_gain=0.1, dpsi_gain=0.05):
        self.v, self.N, self.du_max, self.kind = v, N, du_max, kind
        A, B, _ = model(v, kind)
        n = A.shape[0]
        self.n = n
        # ZOH of [A, B, I] : Ad, Bd and Ed (affine disturbance input)
        Mx = np.zeros((2 * n + 1, 2 * n + 1))
        Mx[:n, :n], Mx[:n, n:n + 1], Mx[:n, n + 1:] = A, B, np.eye(n)
        E = expm(Mx * DT_C)
        self.Ad, self.Bd, self.Ed = E[:n, :n], E[:n, n:n + 1], E[:n, n + 1:]
        Q = np.zeros((n, n)); Q[0, 0], Q[1, 1] = q
        Q[-1, -1] = 0.05 if kind == "kin" else 0.0
        P = solve_discrete_are(self.Ad, self.Bd, Q, np.array([[r]]))
        # condensed prediction  X = Phi x0 + Gam U + Psi W
        Phi = np.zeros((N * n, n)); Gam = np.zeros((N * n, N)); Psi = np.zeros((N * n, N * n))
        Ak = np.eye(n)
        for i in range(N):
            Ak = self.Ad @ Ak
            Phi[i * n:(i + 1) * n] = Ak
            for j in range(i + 1):
                Aij = np.linalg.matrix_power(self.Ad, i - j)
                Gam[i * n:(i + 1) * n, j] = (Aij @ self.Bd).ravel()
                Psi[i * n:(i + 1) * n, j * n:(j + 1) * n] = Aij @ self.Ed
        Qbar = np.kron(np.eye(N), Q); Qbar[-n:, -n:] = P
        D = np.eye(N) - np.eye(N, k=-1)
        self.Phi, self.Gam, self.Psi, self.Qbar, self.D = Phi, Gam, Psi, Qbar, D
        self.r, self.rd = r, rd
        H = Gam.T @ Qbar @ Gam + r * np.eye(N) + rd * D.T @ D
        self.Aineq = sparse.csc_matrix(np.vstack([np.eye(N), D]))
        self.solver = osqp.OSQP()
        self.solver.setup(P=sparse.csc_matrix(2 * H), q=np.zeros(N), A=self.Aineq,
                          l=-np.ones(2 * N), u=np.ones(2 * N), verbose=False, warm_start=True,
                          eps_abs=1e-6, eps_rel=1e-6, polish=False)
        # steering zero-offset identification (delta(k+1) = a*delta(k) + (1-a)*(u(k) + b))
        self.a = np.exp(-DT_C / TAU)
        self.b_hat, self.prev = 0.0, None
        self.U = None
        # offset-free MPC: lateral drift disturbance estimated on the MPC's own prediction model
        self.d_gain, self.d_mpc, self.ey_pred = d_gain, 0.0, None
        self.dpsi_gain, self.dpsi, self.epsi_pred = dpsi_gain, 0.0, None   # yaw-rate disturbance

    def _update_offset(self, delta_meas, u_prev):
        if self.prev is not None:
            d0, u0 = self.prev
            pred = self.a * d0 + (1 - self.a) * (u0 + self.b_hat)
            rate_limited = abs(delta_meas - d0) > 0.8 * 30 * DEG * DT_C
            if not rate_limited:
                self.b_hat += 0.1 * (delta_meas - pred) / (1 - self.a)
                self.b_hat = float(np.clip(self.b_hat, -3 * DEG, 3 * DEG))
        self.prev = (delta_meas, u_prev)

    def _vy_quasi_steady(self, delta, r, phi=0.0):
        """lateral velocity is not measured; tyre lateral dynamics (~15 1/s) are fast vs 10 Hz,
        so use the vy that zeroes vy' for the measured steer angle and yaw rate"""
        v, m, a, b, Cf, Cr = self.v, field.M, field.A_CG, field.B_CG, field.CF, field.CR
        return (Cf * delta - Cf * a * r / v + Cr * b * r / v - m * v * r - m * field.G * np.sin(phi)) / ((Cf + Cr) / v)

    def control(self, path, i_near, e_y, e_psi, delta_meas, d_hat, u_prev, r_meas=0.0, phi_meas=0.0):
        t0 = time.perf_counter()
        v, N = self.v, self.N
        n = self.n
        if self.ey_pred is not None:                    # one-step prediction error -> drift estimate
            self.d_mpc += self.d_gain * (e_y - self.ey_pred) / DT_C
            self.d_mpc = float(np.clip(self.d_mpc, -0.4, 0.4))
        if self.epsi_pred is not None:
            self.dpsi += self.dpsi_gain * np.arctan2(np.sin(e_psi - self.epsi_pred), np.cos(e_psi - self.epsi_pred)) / DT_C
            self.dpsi = float(np.clip(self.dpsi, -0.1, 0.1))
        d_hat = self.d_mpc                              # (the external observer is not used by MPC)
        idx = np.minimum(len(path["k"]) - 1, i_near + (np.arange(N) * v * DT_C / path["ds"]).astype(int))
        kap = path["k"][idx]
        W = np.zeros((N, n)); Uff = np.zeros(N)
        for i, kp in enumerate(kap):
            ff, d_slip = field.dyn_feedforward(kp, v, phi_meas if self.kind == "dyn" else 0.0)
            Uff[i] = ff - self.b_hat           # steady-state steer target incl. slope (else: steady offset)
            if self.kind == "kin":   # tyre effects enter as known steady-state terms
                W[i] = [d_hat + d_slip, -(v / L) * field.K_US * v * v * kp - v * kp, self.b_hat / TAU]
            else:                    # tyre effects are in the model; only path curvature + residual drift
                W[i] = [d_hat, -v * kp + self.dpsi, -field.G * np.sin(phi_meas), 0, self.b_hat / TAU]   # slope gravity from IMU roll
        if self.kind == "kin":
            x0 = np.array([e_y, e_psi, delta_meas])
        else:
            vy = self._vy_quasi_steady(delta_meas, r_meas, phi_meas)
            x0 = np.array([e_y, e_psi, vy, r_meas, delta_meas])
        free = self.Phi @ x0 + self.Psi @ W.ravel()
        e1 = np.zeros(N); e1[0] = 1.0
        f = self.Gam.T @ self.Qbar @ free - self.r * Uff - self.rd * self.D.T @ e1 * u_prev
        lo = np.r_[-DMAX * np.ones(N), -self.du_max * np.ones(N) + e1 * u_prev]
        hi = np.r_[DMAX * np.ones(N), self.du_max * np.ones(N) + e1 * u_prev]
        self.solver.update(q=2 * f, l=lo, u=hi)
        if self.U is not None:
            self.solver.warm_start(x=np.r_[self.U[1:], self.U[-1]])
        res = self.solver.solve()
        if res.info.status_val not in (1, 2):           # solved / solved inaccurate
            u = float(np.clip(u_prev, -DMAX, DMAX))     # fall back: hold last command
        else:
            self.U = res.x
            u = float(res.x[0])
        x1 = self.Ad @ x0 + self.Bd.ravel() * u + self.Ed @ W[0]
        self.ey_pred, self.epsi_pred = float(x1[0]), float(x1[1])
        ms = 1000 * (time.perf_counter() - t0)
        self._update_offset(delta_meas, u)
        return u, ms


def run_mpc(v=2.5, seed=0, kind="dyn", **kw):
    return field.run(ctrl="mpc", v=v, seed=seed, mpc=MPC(v, kind=kind), **kw)


if __name__ == "__main__":
    import json, warnings; warnings.filterwarnings("ignore")
    # turn metrics are compared on flat ground only: on the slope run the controllers enter the
    # headland carrying disturbance estimates from the slope, which would muddle the comparison.

    def avg(recs, keys):
        ms = [field.metrics(r) for r in recs]
        return {k: float(np.mean([m[k] for m in ms])) for k in keys}

    TURN, ROW = ["turn_rms_cm", "turn_max_cm"], ["row_rms_cm", "row_max_cm", "slope_max_cm"]
    R, T = {}, []
    scen = {
        "A flat, tyres = model, 2.5 m/s": (dict(slope_on=False, tyre=1.0), 2.5, TURN, 10),
        "B flat, tyres 25% softer, 2.5 m/s": (dict(slope_on=False), 2.5, TURN, 10),
        "C flat, tyres 25% softer, 3.5 m/s (steer-rate limit active)": (dict(slope_on=False), 3.5, TURN, 10),
        "D 8deg slope, tyres 25% softer, 2.5 m/s": (dict(), 2.5, ROW, 10),
    }
    for name, (kw, v, keys, n) in scen.items():
        R[name] = {"LQI": avg([field.run(v=v, seed=s, **kw)[0] for s in range(n)], keys)}
        if name.startswith("A"):
            R[name]["MPC kinematic model"] = avg([run_mpc(v=v, seed=s, kind="kin", **kw)[0] for s in range(n)], keys)
        recs = []
        for s in range(n):
            rec, ms = run_mpc(v=v, seed=s, **kw); recs.append(rec); T += list(ms)
        R[name]["MPC dynamic model"] = avg(recs, keys)
    R["solve_time_ms"] = dict(mean=float(np.mean(T)), p99=float(np.percentile(T, 99)), max=float(np.max(T)))
    for name, d in R.items():
        print(name)
        for k_, m in (d.items() if name != "solve_time_ms" else [("", d)]):
            print(f"   {k_:22s}", {a: round(b, 2) for a, b in m.items()})
    json.dump(R, open("results_mpc.json", "w"), indent=1)
