import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.optimize import curve_fit


# ============================================================
# SETTINGS
# ============================================================

INPUT_CSV = "trajectory.csv"
OUTPUT_DIR = Path("plots")

# Минимум реальных точек для подгонки синусоиды
MIN_POINTS_FOR_FIT = 20

# Максимальная длина пропуска, которую восстанавливаем
MAX_GAP_FRAMES = 120

# Порог RMSE подгонки (px). Если хуже — не доверяем.
MAX_FIT_RMSE = 25.0


# ============================================================
# LOAD
# ============================================================

df = pd.read_csv(INPUT_CSV)

required = ["frame", "time_s", "x_px", "y_px", "measured"]

for col in required:
    if col not in df.columns:
        raise ValueError(f"Нет столбца {col} в CSV")

df = df.sort_values("frame").copy()

for col in ["time_s", "x_px", "y_px"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df["measured"] = (
    df["measured"].astype(str).str.lower().isin(["true", "1"])
)

measured = df[
    df["measured"]
    & df["x_px"].notna()
    & df["y_px"].notna()
].copy()

if len(measured) < 2:
    raise ValueError("Недостаточно измеренных точек")

OUTPUT_DIR.mkdir(exist_ok=True)

t_meas = measured["time_s"].to_numpy()
y_meas = measured["y_px"].to_numpy()
f_meas = measured["frame"].to_numpy()


# ============================================================
# SINUSOIDAL MODEL
# ============================================================

def sinusoid(t, y0, A, omega, phi, decay):
    """
    y(t) = y0 + A * exp(-decay * t) * sin(omega * t + phi)
    """
    return y0 + A * np.exp(-decay * t) * np.sin(omega * t + phi)


def fit_linear_sinusoid(t, y, omega):
    """
    Для фиксированной omega подгоняет
    y = c0 + A*sin(omega*t) + B*cos(omega*t).
    Возвращает (c0, A, B, rmse).
    """
    s = np.sin(omega * t)
    c = np.cos(omega * t)
    M = np.stack([np.ones_like(t), s, c], axis=1)

    try:
        coef, _, _, _ = np.linalg.lstsq(M, y, rcond=None)
    except np.linalg.LinAlgError:
        return None

    pred = M @ coef
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    return coef[0], coef[1], coef[2], rmse


def fit_sinusoid(t, y):
    """
    Подгоняет y(t) = y0 + A*exp(-decay*t)*sin(omega*t + phi).
    Сначала ищет omega перебором (без затухания),
    потом уточняет curve_fit с затуханием.
    """

    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    if len(t) < MIN_POINTS_FOR_FIT:
        print(f"  [fit] мало точек: {len(t)} < {MIN_POINTS_FOR_FIT}")
        return None, None

    y_span = np.max(y) - np.min(y)
    if y_span < 1e-3:
        print("  [fit] y почти константа")
        return None, None

    t_span = np.max(t) - np.min(t)
    if t_span <= 0:
        print("  [fit] t_span <= 0")
        return None, None

    # Грубый перебор частот.
    # Период маятника обычно 0.3..5 с => omega 1.2..20 rad/s.
    omega_min = 2 * np.pi / max(t_span, 1e-3)
    omega_max = 2 * np.pi * 5.0  # 5 Гц — с запасом

    omegas = np.linspace(omega_min, omega_max, 800)

    best = None
    best_rmse = np.inf

    for w in omegas:
        res = fit_linear_sinusoid(t, y, w)
        if res is None:
            continue
        c0, A, B, rmse = res
        if rmse < best_rmse:
            best_rmse = rmse
            best = (c0, A, B, w, rmse)

    if best is None:
        print("  [fit] перебор частот не дал результата")
        return None, None

    c0, A, B, w, rmse_linear = best

    print(f"  [fit] линейная синусоида: omega={w:.4f} rad/s, "
          f"T={2*np.pi/w:.3f} s, rmse={rmse_linear:.2f} px")

    # Переводим A*sin + B*cos в A_amp * sin(w*t + phi)
    amp = np.hypot(A, B)
    phi = np.arctan2(B, A)

    # Пробуем curve_fit с затуханием, стартуя с хорошего приближения
    p0 = [c0, amp, w, phi, 0.0]

    bounds = (
        [-np.inf, 0.0, 0.5 * w, -2 * np.pi, 0.0],
        [np.inf, 5.0 * amp + 1e-6, 2.0 * w, 2 * np.pi, 5.0],
    )

    try:
        params, _ = curve_fit(
            sinusoid,
            t,
            y,
            p0=p0,
            bounds=bounds,
            maxfev=50000,
        )
        y_fit = sinusoid(t, *params)
        rmse = float(np.sqrt(np.mean((y_fit - y) ** 2)))
        print(f"  [fit] с затуханием: rmse={rmse:.2f} px, "
              f"decay={params[4]:.5f}")
        if rmse < rmse_linear * 0.95:
            return params, rmse
        else:
            print("  [fit] затухание не улучшило — используем без затухания")
    except Exception as e:
        print(f"  [fit] curve_fit упал: {e}")

    # Fallback: без затухания
    params_no_decay = np.array([c0, amp, w, phi, 0.0])
    return params_no_decay, rmse_linear


# ============================================================
# RECONSTRUCTION
# ============================================================

def reconstruct_gaps(df, params):
    """
    Добавляет колонку y_pred и is_predicted.
    Восстанавливает только пропуски длиной <= MAX_GAP_FRAMES.
    """

    df = df.copy()

    df["y_pred"] = np.nan
    df["is_predicted"] = False

    if params is None:
        return df

    frames = df["frame"].to_numpy()
    times = df["time_s"].to_numpy()
    measured_mask = df["measured"].to_numpy()

    # Находим серии пропусков
    i = 0
    n = len(df)

    while i < n:

        if measured_mask[i]:
            i += 1
            continue

        j = i
        while j < n and not measured_mask[j]:
            j += 1

        gap_len = j - i

        if gap_len <= MAX_GAP_FRAMES:

            t_gap = times[i:j]

            y_gap = sinusoid(t_gap, *params)

            df.loc[df.index[i:j], "y_pred"] = y_gap
            df.loc[df.index[i:j], "is_predicted"] = True

        i = j

    return df


# ============================================================
# FIT
# ============================================================

params, rmse = fit_sinusoid(t_meas, y_meas)

if params is None:
    print("Не удалось подогнать синусоиду — восстановление пропусков отключено")
else:
    y0, A, omega, phi, decay = params
    period = 2 * np.pi / omega
    print(f"Подгонка синусоиды:")
    print(f"  y0    = {y0:.2f} px")
    print(f"  A     = {A:.2f} px")
    print(f"  omega = {omega:.4f} rad/s (T = {period:.3f} s)")
    print(f"  phi   = {phi:.3f} rad")
    print(f"  decay = {decay:.5f} 1/s")
    print(f"  RMSE  = {rmse:.2f} px")


df = reconstruct_gaps(df, params)

# Итоговый y: измеренный, если есть, иначе предсказанный
df["y_final"] = df["y_px"].where(df["measured"], df["y_pred"])


# ============================================================
# PLOT
# ============================================================

fig, ax = plt.subplots(figsize=(14, 6))

# Реальные измерения
ax.plot(
    t_meas,
    y_meas,
    "o",
    markersize=3,
    color="tab:blue",
    label="Измеренные точки",
)

# Предсказанные точки
pred_mask = df["is_predicted"].to_numpy()
if np.any(pred_mask):

    ax.plot(
        df.loc[pred_mask, "time_s"],
        df.loc[pred_mask, "y_pred"],
        "o",
        markersize=3,
        color="tab:red",
        label="Восстановленные (синусоида)",
    )

# Линия по финальным точкам (измеренные + предсказанные)
ax.plot(
    df["time_s"],
    df["y_final"],
    "-",
    linewidth=0.8,
    color="gray",
    alpha=0.5,
    label="Линия y(t)",
)

# Модель синусоиды на всей оси времени
if params is not None:
    t_dense = np.linspace(df["time_s"].min(), df["time_s"].max(), 2000)
    ax.plot(
        t_dense,
        sinusoid(t_dense, *params),
        "--",
        linewidth=1.0,
        color="green",
        alpha=0.7,
        label="Подогнанная синусоида",
    )

ax.set_xlabel("Время, с")
ax.set_ylabel("y, px")
ax.set_title("Вертикальная координата y(t) с восстановлением пропусков")
ax.grid()
ax.legend()

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "y_with_reconstruction.png", dpi=200)

# ============================================================
# SAVE
# ============================================================

df.to_csv(OUTPUT_DIR / "trajectory_reconstructed.csv", index=False)

print(f"\nВсего кадров: {len(df)}")
print(f"Измеренных точек: {len(measured)}")
print(f"Восстановленных точек: {int(df['is_predicted'].sum())}")
print(f"График сохранён в: {OUTPUT_DIR.resolve() / 'y_with_reconstruction.png'}")
print(f"CSV сохранён в: {OUTPUT_DIR.resolve() / 'trajectory_reconstructed.csv'}")

plt.show()