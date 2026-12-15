import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.optimize import curve_fit


# ============================================================
# SETTINGS
# ============================================================

RESULTS_DIR = Path("results")

# Минимум реальных точек для подгонки синусоиды
MIN_POINTS_FOR_FIT = 20

# Максимальная длина пропуска, которую восстанавливаем
MAX_GAP_FRAMES = 120

# Порог RMSE подгонки (px). Пока оставлен для контроля/настройки.
MAX_FIT_RMSE = 25.0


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
    omega_max = 2 * np.pi * 5.0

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

    print(
        f"  [fit] линейная синусоида: omega={w:.4f} rad/s, "
        f"T={2*np.pi/w:.3f} s, rmse={rmse_linear:.2f} px"
    )

    amp = np.hypot(A, B)
    phi = np.arctan2(B, A)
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
        print(
            f"  [fit] с затуханием: rmse={rmse:.2f} px, "
            f"decay={params[4]:.5f}"
        )
        if rmse < rmse_linear * 0.95:
            return params, rmse
        else:
            print("  [fit] затухание не улучшило — используем без затухания")
    except Exception as e:
        print(f"  [fit] curve_fit упал: {e}")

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

    times = df["time_s"].to_numpy()
    measured_mask = (
        df["measured"].to_numpy()
        & df["x_px"].notna().to_numpy()
        & df["y_px"].notna().to_numpy()
    )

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
            valid_times = np.isfinite(t_gap)
            if np.any(valid_times):
                gap_indices = df.index[i:j][valid_times]
                y_gap = sinusoid(t_gap[valid_times], *params)
                df.loc[gap_indices, "y_pred"] = y_gap
                df.loc[gap_indices, "is_predicted"] = True

        i = j

    return df


# ============================================================
# PROCESS ONE CSV
# ============================================================

def process_csv(csv_path):
    output_dir = csv_path.parent

    print("\n" + "=" * 65)
    print(f"Обрабатываю: {csv_path}")
    print("=" * 65)

    df = pd.read_csv(csv_path)

    required = ["frame", "time_s", "x_px", "y_px", "measured"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Нет столбца {col} в CSV: {csv_path}")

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
        & df["time_s"].notna()
    ].copy()

    if len(measured) < 2:
        print(f"[skip] Недостаточно измеренных точек: {len(measured)}")
        return False

    t_meas = measured["time_s"].to_numpy()
    y_meas = measured["y_px"].to_numpy()

    # --------------------------------------------------------
    # FIT
    # --------------------------------------------------------

    params, rmse = fit_sinusoid(t_meas, y_meas)

    if params is None:
        print(
            "Не удалось подогнать синусоиду — "
            "восстановление пропусков отключено"
        )
    else:
        y0, A, omega, phi, decay = params
        period = 2 * np.pi / omega
        print("Подгонка синусоиды:")
        print(f"  y0    = {y0:.2f} px")
        print(f"  A     = {A:.2f} px")
        print(f"  omega = {omega:.4f} rad/s (T = {period:.3f} s)")
        print(f"  phi   = {phi:.3f} rad")
        print(f"  decay = {decay:.5f} 1/s")
        print(f"  RMSE  = {rmse:.2f} px")

        if rmse > MAX_FIT_RMSE:
            print(
                f"  [warning] RMSE больше {MAX_FIT_RMSE:.1f} px. "
                "Подгонка может быть неточной."
            )

    df = reconstruct_gaps(df, params)

    valid_measured_mask = (
        df["measured"] & df["x_px"].notna() & df["y_px"].notna()
    )
    df["y_final"] = df["y_px"].where(
        valid_measured_mask, df["y_pred"]
    )

    # --------------------------------------------------------
    # PLOT
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(
        t_meas,
        y_meas,
        "o",
        markersize=3,
        color="tab:blue",
        label="Измеренные точки",
    )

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

    ax.plot(
        df["time_s"],
        df["y_final"],
        "-",
        linewidth=0.8,
        color="gray",
        alpha=0.5,
        label="Линия y(t)",
    )

    if params is not None:
        valid_times = df["time_s"].dropna()
        if not valid_times.empty:
            t_dense = np.linspace(
                valid_times.min(), valid_times.max(), 2000
            )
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
    ax.set_title(f"Вертикальная координата y(t): {csv_path.parent.name}")
    ax.grid()
    ax.legend()

    plt.tight_layout()
    plot_path = output_dir / "y_with_reconstruction.png"
    plt.savefig(plot_path, dpi=200)
    plt.close(fig)

    reconstructed_csv = output_dir / "trajectory_reconstructed.csv"
    df.to_csv(reconstructed_csv, index=False)

    print(f"\nВсего кадров: {len(df)}")
    print(f"Измеренных точек: {len(measured)}")
    print(f"Восстановленных точек: {int(df['is_predicted'].sum())}")
    print(f"График сохранён: {plot_path.resolve()}")
    print(f"CSV сохранён: {reconstructed_csv.resolve()}")

    return True


# ============================================================
# BATCH ENTRY POINT
# ============================================================

def main():
    if not RESULTS_DIR.exists() or not RESULTS_DIR.is_dir():
        raise RuntimeError(
            f"Папка '{RESULTS_DIR}' не найдена. "
            "Она должна находиться рядом со скриптом."
        )

    csv_files = sorted(RESULTS_DIR.glob("*/trajectory.csv"))

    if not csv_files:
        print(
            f"В папках внутри '{RESULTS_DIR}' "
            "не найдено файлов trajectory.csv"
        )
        return

    print(f"Найдено CSV для обработки: {len(csv_files)}")

    success_count = 0
    skipped_count = 0

    for i, csv_path in enumerate(csv_files, 1):
        print(f"\n[{i}/{len(csv_files)}] {csv_path.parent.name}")

        try:
            if process_csv(csv_path):
                success_count += 1
            else:
                skipped_count += 1
        except Exception as exc:
            skipped_count += 1
            print(f"[ERROR] Не удалось обработать {csv_path}: {exc}")

    print("\n========== ALL PLOTS FINISHED ==========")
    print(f"Успешно обработано: {success_count}")
    print(f"Пропущено/ошибок: {skipped_count}")
    print(f"Всего CSV: {len(csv_files)}")


if __name__ == "__main__":
    main()
