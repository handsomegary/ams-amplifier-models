"""Sweeps for the ringamp SC gain-stage model. Writes results.json and PNGs.
Run from this folder:  python3 sweeps.py   (about 10-30 s)"""
import json
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model import (RingampParams, SCStage, simulate_ringamp, oscillation_flag,
                   dead_zone_error_bound, sampling_ktc_output_var,
                   output_error_target)

C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "figure.dpi": 110})

P = RingampParams()
SC = SCStage()
STEPS = np.linspace(-0.3, 0.3, 25)        # output steps tested (worst case taken)
T12, T10 = output_error_target(12), output_error_target(10)
res = {"defaults": {k: getattr(P, k) for k in P.__dataclass_fields__},
       "sc": dict(Cs=SC.Cs, Cf=SC.Cf, Cp=SC.Cp, CL=SC.CL, beta=SC.beta,
                  gain=SC.gain, CLeff=SC.CLeff),
       "targets_mV": {"12b": T12 * 1e3, "10b": T10 * 1e3}}
t_start = time.time()


def worst_err_at(r, T):
    k = np.searchsorted(r["t"], T) - 1
    return np.abs(r["err"][k]).max(axis=0)


# 1) transient for three dead zones --------------------------------------
dzs = np.array([0.008, 0.02, 0.05])
r = simulate_ringamp(P, SC, 0.2, VDZ=dzs, t_end=2e-9)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
lab = ["VDZ = 8 mV (too small)", "VDZ = 20 mV (default)", "VDZ = 50 mV (large)"]
for i in range(3):
    ax[0].plot(r["t"] * 1e9, (r["vo"][:, i]) * 1e3, color=C[i], label=lab[i])
    ax[1].semilogy(r["t"] * 1e9, np.abs(r["err"][:, i]) * 1e3 + 1e-4, color=C[i])
ax[0].axhline(200, color=INK2, lw=1, ls="--")
ax[0].text(0.3, 120, "ideal = 200 mV (dashed)", ha="left", va="bottom", color=INK2, fontsize=9)
ax[0].set(xlabel="time [ns]", ylabel="output - VCM [mV]", title="Output step (target +200 mV)")
ax[0].legend(loc="lower right", fontsize=8)
ax[1].axhline(T12 * 1e3, color=INK2, lw=1, ls="--")
ax[1].text(0.05, T12 * 1e3 * 1.15, "12-bit target", color=INK2, fontsize=9)
ax[1].set(xlabel="time [ns]", ylabel="|error| [mV]", title="Settling error (log)", ylim=(1e-3, 300))
fig.tight_layout()
fig.savefig("fig1_transient.png")
plt.close(fig)
osc = oscillation_flag(r["err"], r["t"])
res["transient"] = {f"VDZ_{d*1e3:.0f}mV": {"err_1ns_mV": float(r["err"][np.searchsorted(r['t'], 1e-9) - 1, i] * 1e3),
                                          "oscillating": bool(osc[i])} for i, d in enumerate(dzs)}

# 2) stability / accuracy map: VDZ x gm3 ---------------------------------
vdz = np.array([0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.07, 0.1])
gm3 = np.array([1e-3, 1.5e-3, 2e-3, 3e-3, 4e-3, 6e-3, 8e-3])
r = simulate_ringamp(P, SC, STEPS[:, None, None], VDZ=vdz[None, :, None],
                     gm3=gm3[None, None, :], t_end=2e-9)
osc = oscillation_flag(r["err"], r["t"]).any(axis=0)
e1 = worst_err_at(r, 1e-9)
fig, ax = plt.subplots(figsize=(7.2, 4.2))
z = np.log10(np.maximum(e1, 1e-6) * 1e3)
z = np.where(osc, np.nan, z)
cmap = plt.get_cmap("Blues_r").copy()
cmap.set_bad("#bdbdbd")
im = ax.imshow(z.T, origin="lower", aspect="auto", cmap=cmap, vmin=-2, vmax=1.5)
ax.set_xticks(range(len(vdz)), [f"{v*1e3:g}" for v in vdz])
ax.set_yticks(range(len(gm3)), [f"{g*1e3:g}" for g in gm3])
ax.grid(False)
for i in range(len(vdz)):
    for j in range(len(gm3)):
        txt = "osc" if osc[i, j] else f"{e1[i, j]*1e3:.2g}"
        ax.text(i, j, txt, ha="center", va="center", fontsize=7,
                color=INK if (osc[i, j] or z[i, j] > 0) else "white")
ax.set(xlabel="dead zone VDZ at stage-1 output [mV]", ylabel="output-device gm3 [mS]",
       title="Worst-case |error| at 1 ns [mV]  (grey = limit-cycle oscillation)")
cb = fig.colorbar(im, ax=ax)
cb.set_label("log10 |error| [mV]")
fig.tight_layout()
fig.savefig("fig2_stability_map.png")
plt.close(fig)
res["map_VDZ_gm3"] = {"VDZ_mV": (vdz * 1e3).tolist(), "gm3_mS": (gm3 * 1e3).tolist(),
                      "worst_err_1ns_mV": (e1 * 1e3).round(4).tolist(),
                      "oscillating": osc.tolist()}
# smallest stable VDZ per gm3
res["min_stable_VDZ_mV_per_gm3"] = {f"{g*1e3:g}mS": (float(vdz[~osc[:, j]].min() * 1e3)
                                                     if (~osc[:, j]).any() else None)
                                    for j, g in enumerate(gm3)}

# 3) settling error vs available time --------------------------------------
vdz3 = np.array([0.015, 0.02, 0.03, 0.05])
r = simulate_ringamp(P, SC, STEPS[:, None], VDZ=vdz3[None, :], t_end=3e-9, n_save=900)
osc3 = oscillation_flag(r["err"], r["t"]).any(axis=0)
we = np.abs(r["err"]).max(axis=1)                   # [time, VDZ]
fig, ax = plt.subplots(figsize=(6.6, 4))
for i, d in enumerate(vdz3):
    ax.semilogy(r["t"] * 1e9, we[:, i] * 1e3, color=C[i],
                label=f"VDZ = {d*1e3:g} mV" + (" (osc)" if osc3[i] else ""))
for T, name in [(T12, "12-bit"), (T10, "10-bit")]:
    ax.axhline(T * 1e3, color=INK2, lw=1, ls="--")
    ax.text(2.95, T * 1e3 * 1.12, name, ha="right", color=INK2, fontsize=9)
ax.set(xlabel="available amplification time [ns]", ylabel="worst-case |error| over 25 steps [mV]",
       title="Settling error vs available time", ylim=(1e-2, 400))
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("fig3_error_vs_time.png")
plt.close(fig)


def time_to(we_col, t, thr):
    bad = np.where(we_col > thr)[0]
    if len(bad) == 0:
        return float(t[0])
    if bad[-1] == len(t) - 1:
        return None
    return float(t[bad[-1] + 1])


res["time_to_target_ns"] = {f"VDZ_{d*1e3:g}mV": {
    "12b": (lambda x: None if x is None else round(x * 1e9, 3))(time_to(we[:, i], r["t"], T12)),
    "10b": (lambda x: None if x is None else round(x * 1e9, 3))(time_to(we[:, i], r["t"], T10))}
    for i, d in enumerate(vdz3)}

# 4) noise and static error vs dead zone -----------------------------------
vdz4 = np.array([0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.07])
NTR = 150
steps4 = np.array([-0.25, 0.1, 0.2])
tgt = np.repeat(steps4, NTR)
rn = simulate_ringamp(P, SC, tgt[:, None], VDZ=vdz4[None, :], t_end=1.2e-9, noise=True,
                      seed=7, n_save=200)
ef = rn["err_final"].reshape(len(steps4), NTR, len(vdz4))
noise_rms = ef.std(axis=1).mean(axis=0)            # avg over steps of per-step std
r0 = simulate_ringamp(P, SC, STEPS[:, None], VDZ=vdz4[None, :], t_end=1.2e-9, n_save=200)
static = np.abs(r0["err_final"]).max(axis=0)
ktc = np.sqrt(sampling_ktc_output_var(SC))
bound = vdz4 / (2 * P.A1 * SC.beta)
fig, ax = plt.subplots(figsize=(6.6, 4))
ax.semilogy(vdz4 * 1e3, static * 1e3, "o-", color=C[0], ms=5, label="worst static error at 1.2 ns (noiseless)")
ax.semilogy(vdz4 * 1e3, noise_rms * 1e3, "s-", color=C[1], ms=5, label="amp-phase noise rms (sim, 150 trials)")
ax.semilogy(vdz4 * 1e3, bound * 1e3, "--", color=C[2], label="hard dead-zone bound VDZ/(2·A1·β)")
ax.axhline(ktc * 1e3, color=C[6], lw=1.5, ls=":")
ax.text(vdz4[-1] * 1e3, ktc * 1e3 * 1.15, "sampling kT/C (output-referred)", ha="right", color=INK2, fontsize=9)
ax.axhline(T12 * 1e3, color=INK2, lw=1, ls="--")
ax.text(vdz4[-1] * 1e3, T12 * 1e3 * 0.75, "12-bit target", ha="right", color=INK2, fontsize=9)
ax.set(xlabel="dead zone VDZ [mV]", ylabel="output-referred [mV]",
       title="Static error and noise vs dead zone (t = 1.2 ns)")
ax.legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig("fig4_error_noise_vs_dz.png")
plt.close(fig)
res["noise_vs_VDZ"] = {"VDZ_mV": (vdz4 * 1e3).tolist(),
                       "static_worst_mV": (static * 1e3).round(4).tolist(),
                       "noise_rms_mV": (noise_rms * 1e3).round(4).tolist(),
                       "hard_bound_mV": (bound * 1e3).round(3).tolist(),
                       "ktc_sampling_rms_mV": ktc * 1e3}

# 5) supply sensitivity -------------------------------------------------------
vdd = np.array([0.8, 0.85, 0.9, 0.95, 1.0, 1.05])
vdz5 = np.array([0.015, 0.02, 0.03])
r = simulate_ringamp(P, SC, STEPS[:, None, None], VDZ=vdz5[None, :, None],
                     VDD=vdd[None, None, :], t_end=2e-9)
osc5 = oscillation_flag(r["err"], r["t"]).any(axis=0)
e5 = worst_err_at(r, 1e-9)
fig, ax = plt.subplots(figsize=(6.6, 4))
for i, d in enumerate(vdz5):
    y = e5[i] * 1e3
    ax.semilogy(vdd, y, "o-", color=C[i], ms=5, label=f"VDZ = {d*1e3:g} mV")
    for j in np.where(osc5[i])[0]:
        ax.plot(vdd[j], y[j], "x", color=C[7], ms=10, mew=2)
ax.plot([], [], "x", color=C[7], ms=8, mew=2, label="oscillating")
ax.axhline(T12 * 1e3, color=INK2, lw=1, ls="--")
ax.text(1.05, T12 * 1e3 * 1.12, "12-bit target", ha="right", color=INK2, fontsize=9)
ax.set(xlabel="VDD [V]", ylabel="worst-case |error| at 1 ns [mV]",
       title="Supply sensitivity (stage speed and output drive scale with VDD)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("fig5_vdd.png")
plt.close(fig)
res["vdd_sweep"] = {"VDD": vdd.tolist(), "VDZ_mV": (vdz5 * 1e3).tolist(),
                    "worst_err_1ns_mV": (e5 * 1e3).round(4).tolist(), "oscillating": osc5.tolist()}

res["runtime_s"] = round(time.time() - t_start, 1)
with open("results.json", "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps({k: res[k] for k in ["transient", "min_stable_VDZ_mV_per_gm3",
                                      "time_to_target_ns", "runtime_s"]}, indent=1))
print("noise", res["noise_vs_VDZ"])
