"""Generate random test vectors from the Python reference implementation for the C++ cross-check."""
import numpy as np, sim
rng = np.random.default_rng(42)
K = sim.lqr_gain(2.5, True)
rows = ["kind,a,b,c,d,e,f,out", "K," + ",".join(f"{k:.17g}" for k in K)]
for _ in range(5000):
    ey, ep, de, it, kap = rng.uniform(-1, 1), rng.uniform(-0.5, 0.5), rng.uniform(-0.6, 0.6), rng.uniform(-0.15, 0.15), rng.choice([0, 1 / 6, rng.uniform(-0.2, 0.2)])
    ff = np.arctan(sim.L * kap)
    u = float(np.clip(ff - K @ np.array([np.clip(ey, -sim.EY_SAT, sim.EY_SAT), ep, de - ff, it]), -sim.DMAX, sim.DMAX))
    rows.append("lqi," + ",".join(f"{x:.17g}" for x in [ey, ep, de, it, kap, u]))
for _ in range(5000):
    x, y, psi, tx, ty = *rng.uniform(-50, 50, 2), rng.uniform(-np.pi, np.pi), *rng.uniform(-50, 50, 2)
    Ld = rng.uniform(3, 6)
    a = sim.wrap(np.arctan2(ty - y, tx - x) - psi)
    u = float(np.clip(np.arctan(2 * sim.L * np.sin(a) / Ld), -sim.DMAX, sim.DMAX))
    rows.append("pp," + ",".join(f"{v:.17g}" for v in [x, y, psi, tx, ty, Ld, u]))
open("cpp/vectors.csv", "w").write("\n".join(rows) + "\n")
print(len(rows) - 2, "vectors written")
