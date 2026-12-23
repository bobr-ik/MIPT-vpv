import re, glob, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from scipy.ndimage import median_filter

ROOT = "./results"
KIND = "async"
SERIES = [4]
OUT = os.path.join("zz_periods", str(SERIES[0]), KIND)            # список серий или None для всех
MIN_CONF = 0.0
MIN_SEG_PTS = 6         # минимум точек в видимом куске
GAP_FACTOR = 3.0        # разрыв по времени > GAP_FACTOR*dt -> новый кусок
MIN_EVENTS = 4          # минимум событий для оценки периода
SPREAD_TOL = 0.03       # допустимое расхождение методов внутри опыта
REL_TOL = 0.10          # отсев опыта: отклонение от медианы группы
Z_OUT = 3.0             # порог MAD между опытами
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
    return kind, np.array([r[0] for r in out[kind]])


def find_crossings(segs, L, h):
    up, dn = [], []
    for ts, ys, ysm in segs:
        s = np.where(ysm > L + h, 1, np.where(ysm < L - h, -1, 0))
        nz = np.where(s != 0)[0]
        for a, b in zip(nz[:-1], nz[1:]):
            if s[a] == s[b]:
                continue
            for j in range(a, b):
                y0, y1 = ysm[j] - L, ysm[j + 1] - L
                if y0 * y1 <= 0 and y0 != y1:
                    tc = ts[j] + (ts[j + 1] - ts[j]) * (-y0) / (y1 - y0)
                    (up if s[b] == 1 else dn).append(tc)
                    break
    return np.array(up), np.array(dn)


def period_from_times(te):
    te = np.sort(np.asarray(te, float))
    if len(te) < MIN_EVENTS:
        return np.nan, np.nan, 0, None
    d = np.diff(te)
    d = d[d > 0]
    if len(d) < MIN_EVENTS - 1:
        return np.nan, np.nan, 0, None
    ds = np.sort(d)
    T0 = np.median(ds[:max(1, len(ds) // 2)])
    for _ in range(4):
        n = np.maximum(1, np.round(np.diff(te) / T0))
        T0 = np.diff(te).sum() / n.sum()
    k = np.r_[0, np.cumsum(n)]
    m = np.ones(len(te), bool)
    for _ in range(6):
        if m.sum() < 3:
            return np.nan, np.nan, 0, None
        p = np.polyfit(k[m], te[m], 1)
        res = te - np.polyval(p, k)
        mad = 1.4826 * np.median(np.abs(res[m] - np.median(res[m])))
        new = np.abs(res) <= max(3 * mad, 0.02 * p[0])
        if (new == m).all():
            break
        m = new
    kk = k[m]
    sT = np.std(res[m], ddof=2) / np.sqrt(np.sum((kk - kk.mean()) ** 2)) if m.sum() > 2 else np.nan
    return p[0], sT, int(m.sum()), (k, p, m, te)


def analyze(path):
    t, y, ok = load_measured(path)
    segs = get_segments(t, y, ok)
    info = dict(n_raw=len(t), n_meas=int(ok.sum()), n_seg=len(segs))
    if not segs:
        return info, None
    allv = np.concatenate([s[2] for s in segs])
    p10, p90 = np.percentile(allv, [10, 90])
    L, h = (p10 + p90) / 2, 0.05 * (p90 - p10)
    kind, te = find_extrema(segs)
    up, dn = find_crossings(segs, L, h)
    res = {}
    for name, times in (("ext", te), ("up", up), ("dn", dn)):
        T, sT, n, fitinfo = period_from_times(times)
        res[name] = dict(T=T, sT=sT, n=n, fit=fitinfo, times=times)
    Ts = np.array([res[k]["T"] for k in res])
    Ts = Ts[np.isfinite(Ts)]
    if len(Ts) == 0:
        info.update(T=np.nan)
        return info, dict(segs=segs, res=res, L=L, h=h, kind=kind)
    Tm = float(np.median(Ts))
    spread = float((Ts.max() - Ts.min()) / Tm) if len(Ts) > 1 else np.nan
    info.update(T=Tm, spread=spread, extr_type=kind, level=L,
                T_ext=res["ext"]["T"], T_up=res["up"]["T"], T_dn=res["dn"]["T"],
                n_ext=res["ext"]["n"], n_up=res["up"]["n"], n_dn=res["dn"]["n"],
                sT_ext=res["ext"]["sT"])
    return info, dict(segs=segs, res=res, L=L, h=h, kind=kind)


def plot_exp(name, data, T, path):
    segs, res, L = data["segs"], data["res"], data["L"]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for ts, ys, ysm in segs:
        ax.plot(ts, ys, ".", ms=2.5, c="0.55")
        ax.plot(ts, ysm, "-", lw=0.8, c="C0")
    ax.axhline(L, c="0.8", ls="--", lw=0.8)
    yl = ax.get_ylim()
    for key, c, mk in (("ext", "r", "x"), ("up", "g", "^"), ("dn", "m", "v")):
        tt = res[key]["times"]
        if len(tt):
            ax.plot(tt, np.full(len(tt), L if key != "ext" else np.mean(yl)), mk, c=c, ms=6,
                    label=f"{key}: T={res[key]['T']:.4f}" if np.isfinite(res[key]["T"]) else key)
    ax.invert_yaxis()
    ax.set_title(f"{name}  T={T:.4f} s" if np.isfinite(T) else name)
    ax.set_xlabel("t, s"); ax.set_ylabel("y, px")
    ax.legend(fontsize=7, ncol=3)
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
        sub = df[df.ball == b]
        for s, g in sub.groupby("series"):
            x = g["exp"].to_numpy()
            ax.errorbar(x, g["T"], yerr=g["sT_ext"].fillna(0), fmt="none", ecolor="0.7", lw=0.8)
            ax.scatter(x[g["used"]], g["T"][g["used"]], c="C0", s=28, label=f"s{s} used")
            ax.scatter(x[~g["used"]], g["T"][~g["used"]], c="r", marker="x", s=40, label=f"s{s} rejected")
            a = agg[(agg.ball == b) & (agg.series == s)]
            if len(a):
                a = a.iloc[0]
                ax.axhline(a.T_mean, c="k", lw=1)
                ax.axhspan(a.T_mean - a.T_std, a.T_mean + a.T_std, color="k", alpha=0.08)
        ax.set_title(f"ball {b}"); ax.set_xlabel("experiment #"); ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    axes[0][0].set_ylabel("T, s")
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
            plot_exp(d, data, info.get("T", np.nan), os.path.join(OUT, "exp", d + ".png"))
        else:
            print("нет видимых кусков:", d)

    df = pd.DataFrame(rows)
    if df.empty or "T" not in df:
        print("нет данных"); return
    df["ok"] = np.isfinite(df["T"]) & (df["spread"].fillna(0) <= SPREAD_TOL)
    df["used"] = False
    for _, g in df[df.ok].groupby(["ball", "series"]):
        keep = reject_group(g["T"].to_numpy())
        df.loc[g.index[keep], "used"] = True
    df.to_csv(os.path.join(OUT, f"{KIND}_periods_per_experiment.csv"), index=False)

    u = df[df.used]
    agg = (u.groupby(["ball", "series"])["T"]
             .agg(T_mean="mean", T_std=lambda x: x.std(ddof=1), n="count").reset_index())
    agg["T_sem"] = agg["T_std"] / np.sqrt(agg["n"])
    tot = df.groupby(["ball", "series"]).size().rename("n_total").reset_index()
    agg = agg.merge(tot, on=["ball", "series"], how="right")
    agg.to_csv(os.path.join(OUT, f"{KIND}_periods_series.csv"), index=False)
    plot_summary(df, agg, os.path.join(OUT, "summary.png"))
    pd.set_option("display.width", 220)
    cols = ["folder", "T", "T_ext", "T_up", "T_dn", "spread", "n_seg", "n_ext", "ok", "used"]
    print(df[[c for c in cols if c in df]].round(5).to_string())
    print(agg.round(5).to_string())


if __name__ == "__main__":
    main()