import re, glob, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter, find_peaks
from scipy.optimize import least_squares
from scipy.ndimage import median_filter

KIND = "transfer"
ROOT = "./results"
SERIES = [4]
OUT = os.path.join("zz_periods", str(SERIES[0]), KIND)
MIN_CONF = 0.0
MIN_SEG_PTS = 6
GAP_FACTOR = 3.0
MIN_EVENTS = 8          # минимум экстремумов для фита огибающей
MIN_COVERAGE = 0.7      # длительность / T_beat, ниже - опыт помечается ненадёжным
PEAKS_TOL = 0.15        # допустимое расхождение фита и пиков огибающей
REL_TOL = 0.15
Z_OUT = 3.0
N_TB = 14               # число стартовых T_beat в мультистарте
N_PHI = 6
os.makedirs(os.path.join(OUT, "exp"), exist_ok=True)
DIR_RE = re.compile(rf"^(\d)_(\d)_{KIND}_(\d+)$")


def load_measured(path):
    df = pd.read_csv(path)
    t = df["time_s"].to_numpy(float)
    y = df["y_px"].to_numpy(float)
    meas = df["measured"].astype(str).str.lower().eq("true").to_numpy()
    conf = df["confidence"].to_numpy(float) if "confidence" in df else np.ones_like(y)
    ok = meas & np.isfinite(y) & np.isfinite(t) & (conf >= MIN_CONF)
    return t, y, ok


def hampel(y, win=5, n_sigma=3.5):
    med = median_filter(y, size=win, mode="nearest")
    mad = median_filter(np.abs(y - med), size=win, mode="nearest") * 1.4826
    mad[mad < 1e-9] = 1e-9
    return np.abs(y - med) > n_sigma * mad


def get_segments(t, y, ok):
    idx = np.where(ok)[0]
    if len(idx) < MIN_SEG_PTS:
        return []
    dt = np.median(np.diff(t[idx]))
    cuts = np.where((np.diff(idx) > 1) | (np.diff(t[idx]) > GAP_FACTOR * dt))[0] + 1
    segs = []
    for part in np.split(idx, cuts):
        if len(part) < MIN_SEG_PTS:
            continue
        ts, ys = t[part], y[part]
        if len(ys) >= 7:
            bad = hampel(ys)
            ts, ys = ts[~bad], ys[~bad]
        if len(ts) < MIN_SEG_PTS:
            continue
        w = min(7, len(ys) // 2 * 2 - 1)
        ysm = savgol_filter(ys, w, 2) if w >= 5 else ys.copy()
        segs.append((ts, ys, ysm))
    return segs


def segment_extremum(ts, ysm, kind):
    n = len(ts)
    i = int(np.argmin(ysm) if kind == "min" else np.argmax(ysm))
    margin = max(2, int(0.15 * n))
    if not (margin <= i < n - margin):
        return None
    h = max(3, int(0.25 * n))
    lo, hi = max(0, i - h), min(n, i + h + 1)
    x = ts[lo:hi] - ts[i]
    a, b, c = np.polyfit(x, ysm[lo:hi], 2)
    if (kind == "min" and a <= 0) or (kind == "max" and a >= 0):
        return None
    v = -b / (2 * a)
    if abs(v) > (ts[hi - 1] - ts[lo]) / 2:
        return None
    return ts[i] + v, c - b * b / (4 * a)


def find_extrema(segs):
    out = {"min": [], "max": []}
    for ts, ys, ysm in segs:
        for kind in out:
            r = segment_extremum(ts, ysm, kind)
            if r:
                out[kind].append(r)
    kind = "min" if len(out["min"]) >= len(out["max"]) else "max"
    r = out[kind]
    return kind, np.array([x[0] for x in r]), np.array([x[1] for x in r])


def env_model(t, p, sgn):
    y0, tau, m, rho, Tb, phi = p
    return y0 + sgn * np.exp(-t / tau) * m * np.sqrt(np.maximum(1 + rho * np.cos(2 * np.pi * t / Tb + phi), 1e-12))


def fit_once(t, ye, sgn, p0, lb, ub, mask, scale):
    f = lambda p: (env_model(t[mask], p, sgn) - ye[mask])
    return least_squares(f, p0, bounds=(lb, ub), loss="soft_l1", f_scale=scale)


def fit_envelope(t, ye, sgn, Tcar, dur):
    rng = np.ptp(ye)
    sc = max(0.05 * rng, 1e-6)
    y0i = np.percentile(ye, 5 if sgn > 0 else 95)
    lb = [ye.min() - rng, 2.0, 0.0, 0.0, 2.0 * Tcar, -4 * np.pi]
    ub = [ye.max() + rng, 1e4, 5 * rng, 1.0, 6.0 * dur, 4 * np.pi]
    mask = np.ones(len(t), bool)
    best = None
    for Tb0 in np.geomspace(max(3 * Tcar, 0.1 * dur), 4 * dur, N_TB):
        for phi0 in np.linspace(0, 2 * np.pi, N_PHI, endpoint=False):
            p0 = [y0i, 50.0, rng / 1.2, 0.9, Tb0, phi0]
            try:
                s = fit_once(t, ye, sgn, p0, lb, ub, mask, sc)
            except Exception:
                continue
            if best is None or s.cost < best.cost:
                best = s
    if best is None:
        return None
    for _ in range(2):
        r = env_model(t, best.x, sgn) - ye
        mad = 1.4826 * np.median(np.abs(r - np.median(r)))
        new = np.abs(r) <= max(3.5 * mad, 0.01 * rng)
        if new.sum() < MIN_EVENTS or (new == mask).all():
            break
        mask = new
        best = fit_once(t, ye, sgn, best.x, lb, ub, mask, sc)
    p = best.x
    r = (env_model(t, p, sgn) - ye)[mask]
    rmse = float(np.sqrt(np.mean(r ** 2)))
    try:
        J = best.jac
        cov = np.linalg.inv(J.T @ J) * np.sum(r ** 2) / max(1, mask.sum() - 6)
        sTb = float(np.sqrt(abs(cov[4, 4])))
    except Exception:
        sTb = np.nan
    return dict(p=p, mask=mask, rmse=rmse, rel_rmse=rmse / max(rng, 1e-9), sTb=sTb)


def peaks_beat(t, ye, sgn):
    a = sgn * ye
    if len(a) >= 7:
        a = savgol_filter(a, 5, 2)
    prom = 0.3 * np.ptp(a)
    res = []
    for sig in (a, -a):
        pk, _ = find_peaks(sig, prominence=prom)
        if len(pk) >= 2:
            res.append(float(np.mean(np.diff(t[pk]))))
    return float(np.mean(res)) if res else np.nan


def carrier_period(te, ye, y0, sgn):
    A = sgn * (ye - y0)
    strong = A > 0.3 * np.nanmax(A)
    d = np.diff(te)[strong[:-1] & strong[1:]]
    if len(d) < 4:
        return np.nan, np.nan
    Tm = np.median(d)
    d = d[(d > 0.85 * Tm) & (d < 1.15 * Tm)]
    if len(d) < 4:
        return np.nan, np.nan
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


def analyze(path):
    t, y, ok = load_measured(path)
    segs = get_segments(t, y, ok)
    info = dict(n_raw=len(t), n_meas=int(ok.sum()), n_seg=len(segs), duration=float(t[-1] - t[0]))
    if not segs:
        return info, None
    kind, te, ye = find_extrema(segs)
    sgn = 1.0 if kind == "max" else -1.0
    info.update(extr_type=kind, n_ext=len(te))
    data = dict(segs=segs, te=te, ye=ye, sgn=sgn, fit=None)
    if len(te) < MIN_EVENTS:
        return info, data
    Tcar0 = float(np.median(np.diff(te)[np.diff(te) < 1.5 * np.percentile(np.diff(te), 25)]))
    fit = fit_envelope(te, ye, sgn, Tcar0, te[-1])
    if fit is None:
        return info, data
    data["fit"] = fit
    y0, tau, m, rho, Tb, phi = fit["p"]
    Tc, sTc = carrier_period(te, ye, y0, sgn)
    Tpk = peaks_beat(te, ye, sgn)
    cov = (te[-1]) / Tb
    agree = (not np.isfinite(Tpk)) or abs(Tpk - Tb) / Tb <= PEAKS_TOL
    info.update(T_beat=Tb, sT_beat=fit["sTb"], T_beat_peaks=Tpk, coverage=cov,
                rho=rho, tau=tau, y0=y0, rel_rmse=fit["rel_rmse"],
                n_env=int(fit["mask"].sum()), T_car=Tc, sT_car=sTc,
                ok_beat=bool(cov >= MIN_COVERAGE and agree))
    if np.isfinite(Tc):
        df_ = 1 / Tb
        info.update(T_s_est=1 / (1 / Tc - df_ / 2), T_a_est=1 / (1 / Tc + df_ / 2))
    return info, data


def plot_exp(name, data, info, path):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    for ts, ys, ysm in data["segs"]:
        a1.plot(ts, ys, ".", ms=2.5, c="0.55")
    a1.plot(data["te"], data["ye"], "rx", ms=5)
    a1.invert_yaxis(); a1.set_ylabel("y, px")
    te, ye, fit, sgn = data["te"], data["ye"], data["fit"], data["sgn"]
    if fit is not None:
        mk = fit["mask"]
        a2.plot(te[mk], ye[mk], "o", c="C0", ms=4, label="used")
        a2.plot(te[~mk], ye[~mk], "rx", ms=6, label="rejected")
        tt = np.linspace(0, te[-1], 800)
        p = fit["p"]
        a2.plot(tt, env_model(tt, p, sgn), "k-", lw=1)
        a2.plot(tt, 2 * p[0] - env_model(tt, p, sgn), "k--", lw=0.6)
        a2.axhline(p[0], c="0.7", lw=0.6)
        a2.set_title(f"{name}  T_beat={p[4]:.3f} s  coverage={info.get('coverage', np.nan):.2f}  ok={info.get('ok_beat')}")
    else:
        a2.plot(te, ye, "o", ms=4)
        a2.set_title(name + "  (фит не выполнен)")
    a2.invert_yaxis(); a2.set_xlabel("t, s"); a2.set_ylabel("y экстремума, px"); a2.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def reject_group(v):
    v = np.asarray(v, float)
    med = np.median(v)
    keep = np.abs(v - med) <= REL_TOL * med
    if keep.sum() >= 4:
        mm = np.median(v[keep])
        mad = 1.4826 * np.median(np.abs(v[keep] - mm))
        if mad > 1e-12:
            keep &= np.abs(v - mm) <= Z_OUT * mad
    return keep


def plot_summary(df, agg, path):
    balls = sorted(df["ball"].unique())
    fig, axes = plt.subplots(1, len(balls), figsize=(5.5 * len(balls), 4), squeeze=False, sharey=True)
    for ax, b in zip(axes[0], balls):
        for s, g in df[df.ball == b].groupby("series"):
            x = g["exp"].to_numpy()
            ax.errorbar(x, g["T_beat"], yerr=g["sT_beat"].fillna(0), fmt="none", ecolor="0.7")
            u = g["used"].to_numpy()
            ax.scatter(x[u], g["T_beat"][u], c="C0", s=28, label=f"s{s} used")
            ax.scatter(x[~u], g["T_beat"][~u], c="r", marker="x", s=40, label=f"s{s} rejected")
            a = agg[(agg.ball == b) & (agg.series == s)]
            if len(a) and np.isfinite(a.iloc[0].T_mean):
                a = a.iloc[0]
                ax.axhline(a.T_mean, c="k", lw=1)
                ax.axhspan(a.T_mean - a.T_std, a.T_mean + a.T_std, color="k", alpha=0.08)
        ax.set_title(f"ball {b}"); ax.set_xlabel("experiment #"); ax.grid(alpha=0.3); ax.legend(fontsize=7)
    axes[0][0].set_ylabel("T_beat, s")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    rows = []
    for d in sorted(os.listdir(ROOT)):
        m = DIR_RE.match(d)
        if not m:
            continue
        a, b, c = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if SERIES is not None and b not in SERIES:
            continue
        files = glob.glob(os.path.join(ROOT, d, "*.csv"))
        if not files:
            continue
        info, data = analyze(files[0])
        info.update(ball=a, series=b, exp=c, folder=d)
        rows.append(info)
        if data is not None:
            plot_exp(d, data, info, os.path.join(OUT, "exp", d + ".png"))
        else:
            print("нет видимых кусков:", d)
    df = pd.DataFrame(rows)
    if df.empty or "T_beat" not in df:
        print("нет данных"); return
    df["ok_beat"] = df["ok_beat"].fillna(False).astype(bool)
    df["used"] = False
    for _, g in df[df.ok_beat].groupby(["ball", "series"]):
        keep = reject_group(g["T_beat"].to_numpy())
        df.loc[g.index[keep], "used"] = True
    df.to_csv(os.path.join(OUT, f"{KIND}_periods_per_experiment.csv"), index=False)

    u = df[df.used]
    agg = (u.groupby(["ball", "series"])
             .agg(T_mean=("T_beat", "mean"), T_std=("T_beat", lambda x: x.std(ddof=1)),
                  n=("T_beat", "count"), T_car_mean=("T_car", "mean")).reset_index())
    agg["T_sem"] = agg["T_std"] / np.sqrt(agg["n"])
    tot = df.groupby(["ball", "series"]).size().rename("n_total").reset_index()
    agg = agg.merge(tot, on=["ball", "series"], how="right")
    agg.to_csv(os.path.join(OUT, f"{KIND}_periods_series.csv"), index=False)

    pv = u.pivot_table(index=["series", "exp"], columns="ball", values="T_beat")
    if {1, 2} <= set(pv.columns):
        pv = pv.dropna()
        pv["T_beat_pair"] = pv[[1, 2]].mean(axis=1)
        pv["diff_12"] = pv[1] - pv[2]
        pv.to_csv(os.path.join(OUT, f"{KIND}_pairs.csv"))
        print(pv.round(4).to_string())

    plot_summary(df, agg, os.path.join(OUT, "summary.png"))
    pd.set_option("display.width", 250)
    cols = ["folder", "T_beat", "sT_beat", "T_beat_peaks", "coverage", "rho", "tau", "T_car",
            "T_s_est", "T_a_est", "n_ext", "n_env", "rel_rmse", "ok_beat", "used"]
    print(df[[c for c in cols if c in df]].round(4).to_string())
    print(agg.round(4).to_string())


if __name__ == "__main__":
    main()