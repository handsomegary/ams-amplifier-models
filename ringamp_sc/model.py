"""Behavioral ring-amplifier (ringamp) model in a closed-loop switched-capacitor
gain stage (MDAC residue amplifier).

All numbers are typical estimates for a ~28 nm CMOS core-device design, not
values taken from a specific paper or a measured process.

Model (single-ended half of a differential stage, signals as deviations from
the mid-rail common mode VCM = VDD/2):

  SC network (amplification phase):  vx = beta * (vo - vo_ideal)
      beta = Cf / (Cs + Cf + Cp),  ideal gain G = Cs / Cf,
      effective load C_Leff = CL + Cf * (Cs + Cp) / Ctot.

  Ringamp = three inverting stages:
      stage 1  : inverter, gain A1, pole tau1, clipped to +-VDD/2
      stage 2  : two inverters fed by stage 1 with offsets +-VDZ/2
                 (the dead zone, referred to the stage-1 output); each is a
                 gain A2, pole tau2, clipped to +-VDD/2. Their outputs are the
                 gate drives of the output PMOS (source) and NMOS (sink).
      stage 3  : PMOS / NMOS common-source output devices. Current
                 I = Imax * tanh(gm3 * Vs * softplus(drive / Vs) / Imax),
                 i.e. square-law-like above threshold (saturating at Imax),
                 exponential (sub-threshold) below threshold. Current also
                 collapses near the rails (triode, Vdsat).

  dvo/dt = (I_src - I_sink) / C_Leff

Inside the dead zone both output devices are in weak inversion: their small
transconductance moves the output pole down so the loop becomes stable, and
the output keeps creeping toward the target with an exponentially slow rate.
That is the mechanism the model is built to show.

Supply dependence (estimate): overdrive ov = VDD/2 - Vth;
  Imax ~ ov^alpha, gm3 ~ ov^(alpha-1), tau1,tau2 ~ 1/ov.

A linear single-pole OTA (gm, ro) mode is included for textbook checks.
"""
from dataclasses import dataclass, field, replace
import numpy as np

KB = 1.380649e-23


@dataclass
class RingampParams:
    VDD: float = 0.9          # supply [V] (estimate: 28 nm core)
    VDD_nom: float = 0.9      # supply at which the values below are defined
    Vth: float = 0.25         # output-device threshold [V] (LVT estimate)
    alpha: float = 1.3        # velocity-saturation exponent (estimate)
    A1: float = 12.0          # stage-1 inverter gain (estimate)
    A2: float = 12.0          # stage-2 inverter gain (estimate)
    tau1: float = 25e-12      # stage-1 pole time constant [s] (estimate)
    tau2: float = 25e-12      # stage-2 pole time constant [s] (estimate)
    VDZ: float = 0.02         # dead-zone width at stage-1 output [V]
    gm3: float = 2e-3         # output-device gm above threshold [S] (estimate)
    Imax: float = 1.2e-3      # max output current per device [A] (estimate)
    Vs: float = 0.036         # sub-threshold slope n*kT/q [V]
    Vdsat: float = 0.08       # output-device Vdsat near the rails [V]
    lam: float = 0.2          # output-device channel-length modulation [1/V]
    gm1: float = 3e-3         # stage-1 inverter gm for noise [S] (estimate)
    gamma: float = 1.0        # thermal-noise factor (short channel estimate)
    Temp: float = 300.0       # [K]

    def scaled(self):
        """Return (A1, A2, tau1, tau2, gm3, Imax) at the actual VDD."""
        ov_nom = self.VDD_nom / 2 - self.Vth
        ov = np.maximum(np.asarray(self.VDD) / 2 - self.Vth, 1e-3)
        s = ov / ov_nom
        return (self.A1, self.A2, self.tau1 / s, self.tau2 / s,
                self.gm3 * s ** (self.alpha - 1), self.Imax * s ** self.alpha)


@dataclass
class SCStage:
    Cs: float = 800e-15       # sampling cap [F]  (G = Cs/Cf = 4)
    Cf: float = 200e-15       # feedback cap [F]
    Cp: float = 100e-15       # parasitic at the virtual ground [F] (estimate)
    CL: float = 400e-15       # load (next-stage sampling cap) [F] (estimate)

    @property
    def Ctot(self):
        return self.Cs + self.Cf + self.Cp

    @property
    def beta(self):
        return self.Cf / self.Ctot

    @property
    def gain(self):
        return self.Cs / self.Cf

    @property
    def CLeff(self):
        return self.CL + self.Cf * (self.Cs + self.Cp) / self.Ctot


def softplus(x):
    return np.logaddexp(0.0, x)


def output_current(drive, gm3, Imax, Vs):
    """Output device current for a gate drive (V relative to threshold)."""
    lin = gm3 * Vs * softplus(drive / Vs)
    return Imax * np.tanh(lin / Imax)


def _as_batch(*arrays):
    b = np.broadcast_arrays(*[np.asarray(a, dtype=float) for a in arrays])
    return [x.ravel() for x in b], b[0].shape


def simulate_ringamp(p: RingampParams, sc: SCStage, vo_target, t_end=1.5e-9,
                     dt=0.5e-12, noise=False, seed=0, n_save=600, **over):
    """Transient of the ringamp closing the SC loop.

    vo_target : ideal output step(s) relative to VCM [V] (array OK)
    **over    : optional arrays overriding RingampParams fields (e.g. VDZ=,
                VDD=, gm3=, A1=), broadcast with vo_target so many cases run
                in one vectorized loop.
    Returns dict with t (saved), vo (saved, shape [n_save, batch]),
    err_final, and helpers.
    """
    keys = sorted(over)
    arrs, shape = _as_batch(vo_target, *[over[k] for k in keys])
    vt = arrs[0]
    pv = replace(p, **dict(zip(keys, arrs[1:])))
    vdd = np.broadcast_to(np.asarray(pv.VDD, float), vt.shape).copy()
    vdz = np.broadcast_to(np.asarray(pv.VDZ, float), vt.shape)
    lam = pv.lam
    A1, A2, tau1, tau2, gm3, Imax = pv.scaled()
    beta, CLeff = sc.beta, sc.CLeff
    V1max = vdd / 2
    n = vt.size
    rng = np.random.default_rng(seed)
    vo = np.zeros(n)                      # output starts at VCM (reset)
    v1 = np.zeros(n)
    dp = -V1max.copy()                    # output devices start off
    dn = -V1max.copy()
    nsteps = int(round(t_end / dt))
    save_every = max(1, nsteps // n_save)
    ts, vos = [], []
    kT = KB * p.Temp
    sig_vn = np.sqrt(4 * kT * p.gamma / p.gm1 / (2 * dt)) if noise else 0.0
    for k in range(nsteps):
        vx = beta * (vo - vt)
        if noise:
            vx = vx + sig_vn * rng.standard_normal(n)
        v1 += dt / tau1 * (-A1 * vx - v1)
        np.clip(v1, -V1max, V1max, out=v1)
        dp += dt / tau2 * (A2 * (v1 - vdz / 2) - dp)
        dn += dt / tau2 * (A2 * (-v1 - vdz / 2) - dn)
        np.clip(dp, -V1max, V1max, out=dp)
        np.clip(dn, -V1max, V1max, out=dn)
        Isrc = output_current(dp, gm3, Imax, pv.Vs)
        Isnk = output_current(dn, gm3, Imax, pv.Vs)
        voabs = vo + vdd / 2
        Isrc = Isrc * np.clip((vdd - voabs) / pv.Vdsat, 0, 1) * (1 + lam * (vdd - voabs))
        Isnk = Isnk * np.clip(voabs / pv.Vdsat, 0, 1) * (1 + lam * voabs)
        if noise:
            gmo = (Isrc + Isnk) / p.Vs   # weak-inversion bound on device gm
            gmo = np.minimum(gmo, 2 * gm3)
            sig_i = np.sqrt(4 * kT * p.gamma * gmo / (2 * dt))
            Inoise = sig_i * rng.standard_normal(n)
        else:
            Inoise = 0.0
        vo += dt * (Isrc - Isnk + Inoise) / CLeff
        if k % save_every == 0 or k == nsteps - 1:
            ts.append((k + 1) * dt)
            vos.append(vo.copy())
    vos = np.array(vos)
    return dict(t=np.array(ts), vo=vos.reshape((len(ts),) + shape),
                vo_target=vt.reshape(shape), err=(vos - vt).reshape((len(ts),) + shape),
                err_final=(vo - vt).reshape(shape), shape=shape)


def oscillation_flag(err_trace, t, window_frac=0.2, thresh=1e-3):
    """True where the output still swings by > thresh (peak-to-peak) over the
    last window_frac of the run with >= 3 direction reversals."""
    k0 = int(len(t) * (1 - window_frac))
    w = err_trace[k0:]
    pp = w.max(axis=0) - w.min(axis=0)
    d = np.sign(np.diff(w, axis=0))
    rev = (np.abs(np.diff(d, axis=0)) > 0).sum(axis=0)
    return (pp > thresh) & (rev >= 3)


def dead_zone_error_bound(p: RingampParams, sc: SCStage):
    """Output-referred half-width of the hard dead zone: the ringamp can stop
    anywhere with |vo - vo_ideal| <= VDZ / (2 * A1 * beta)."""
    return p.VDZ / (2 * p.A1 * sc.beta)


# ---------------------------------------------------------------- linear OTA
def simulate_linear_ota(gm, ro, sc: SCStage, vo_target, t_end=5e-9, dt=0.5e-12,
                        noise=False, gamma=1.0, Temp=300.0, seed=0, n_avg=1):
    """Single-stage OTA (gm, ro) in the same SC loop, for textbook checks.
    Returns final vo (and the stack of final vo for noise trials)."""
    vt = np.asarray(vo_target, dtype=float).ravel()
    rng = np.random.default_rng(seed)
    beta, CL = sc.beta, sc.CLeff
    vo = np.zeros(vt.size)
    kT = KB * Temp
    sig_i = np.sqrt(4 * kT * gamma * gm / (2 * dt)) if noise else 0.0
    for _ in range(int(round(t_end / dt))):
        vx = beta * (vo - vt)
        i = -gm * vx - vo / ro
        if noise:
            i = i + sig_i * rng.standard_normal(vt.size)
        vo += dt * i / CL
    return vo


def closed_loop_gain_error(A, beta):
    """Textbook static error of a feedback amplifier: 1/(1 + A*beta)."""
    return 1.0 / (1.0 + A * beta)


def ota_output_noise_theory(gm, sc: SCStage, gamma=1.0, Temp=300.0):
    """Output noise variance of a single-stage OTA (current noise 4kT*gamma*gm)
    in feedback: v^2 = gamma*kT / (beta*C_Leff)."""
    return gamma * KB * Temp / (sc.beta * sc.CLeff)


def sampling_ktc_output_var(sc: SCStage, Temp=300.0):
    """kT/C noise of the sampling phase referred to the output of the MDAC:
    the charge noise kT*(Cs+Cf) (sampled on Cs+Cf) is transferred onto Cf:
    v^2_out = kT*(Cs+Cf)/Cf^2 (one single-ended side)."""
    return KB * Temp * (sc.Cs + sc.Cf) / sc.Cf ** 2


def rc_ktc_sim(R, C, Temp=300.0, n_tau=40, dt_frac=0.02, n_trials=4000, seed=1):
    """Time-domain RC with resistor thermal noise; returns sampled variance
    (expected kT/C)."""
    rng = np.random.default_rng(seed)
    tau = R * C
    dt = tau * dt_frac
    v = np.zeros(n_trials)
    sig = np.sqrt(4 * KB * Temp / R / (2 * dt))
    for _ in range(int(n_tau / dt_frac)):
        v += dt * (sig * rng.standard_normal(n_trials) - v / R) / C
    return v.var()


def output_error_target(bits, FS_diff=1.2, G=4.0):
    """Allowed single-ended output-referred settling error for 0.5 LSB at
    `bits` resolution, for an input full scale FS_diff (Vpp differential) and
    stage gain G (estimate of a typical first pipeline stage)."""
    return 0.5 * FS_diff / 2 ** bits / 2 * G
