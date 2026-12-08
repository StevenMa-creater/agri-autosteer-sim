import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, warnings; warnings.filterwarnings("ignore")
import field, mpc

fig, ax = plt.subplots(2, 1, figsize=(10, 7.5))
# (1) Level 1: first pass across the side slope (x = 0..150 m, slope 40-130 m)
cases = {"no terrain compensation": dict(roll_comp=False, dob=False, slope_ff=False),
         "+ terrain compensation": dict(dob=False, slope_ff=False),
         "+ slope feed-forward": dict(dob=False),
         "+ drift observer (full LQI)": dict()}
for name, kw in cases.items():
    rec, _ = field.run(seed=0, **kw)
    m = (rec[:, 6] == 0) & (rec[:, 0] > 10)
    ax[0].plot(rec[m, 1], 100 * rec[m, 3], lw=1.1, label=name)
x = np.linspace(0, 150, 300)
ax2 = ax[0].twinx(); ax2.fill_between(x, np.degrees(field.slope(x)), color="grey", alpha=0.12)
ax2.set_ylim(0, 40); ax2.set_ylabel("side slope [deg]", color="grey")
ax[0].set_xlim(0, 150); ax[0].set_ylim(-25, 40)
ax[0].set_xlabel("x along the row [m]"); ax[0].set_ylabel("cross-track error [cm]")
ax[0].set_title("Level 1: 8° side slope, tyres 25% softer than model, 2.5 m/s"); ax[0].legend(fontsize=8, loc="upper left")
# (2) Level 2: headland U-turn at 3.5 m/s (steering-rate limit active)
for name, f in {"LQI": lambda: field.run(v=3.5, seed=0, slope_on=False)[0],
                "MPC (dynamic model)": lambda: mpc.run_mpc(v=3.5, seed=0, slope_on=False)[0]}.items():
    rec = f()
    tu = np.where(rec[:, 6] == 1)[0]
    sel = slice(tu[0] - 30, tu[-1] + 60)
    ax[1].plot(rec[sel, 0] - rec[tu[0], 0], 100 * rec[sel, 3], lw=1.2, label=name)
ax[1].axvspan(0, rec[tu[-1], 0] - rec[tu[0], 0], color="grey", alpha=0.12, label="U-turn (R = 6 m)")
ax[1].set_xlabel("time from turn entry [s]"); ax[1].set_ylabel("cross-track error [cm]")
ax[1].set_title("Level 2: headland U-turn at 3.5 m/s, tyres 25% softer than model"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig("field.png", dpi=130)
