import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from itertools import combinations
from scipy.optimize import least_squares
from scipy.signal import lombscargle, find_peaks


# ============================================================
# SETTINGS
# ============================================================

RESULTS_DIR = Path("results")

MIN_POINTS_FOR_FIT = 50
MAX_GAP_FRAMES = 120

# Диапазон частот быстрых колебаний, рад/с.
# При необходимости можно сузить по эксперименту.
OMEGA_MIN = 0.5
OMEGA_MAX = 2.0 * np.pi * 5.0

# Сколько спектральных пиков проверять при поиске двух частот.
TOP_SPECTRAL_PEAKS = 14

# Насколько далеко разрешаем уточнять найденные частоты, рад/с.
FREQUENCY_REFINE_RANGE = 0.8

# Порог RMSE нужен только для предупреждения.
MAX_FIT_RMSE = 25.0


# ============================================================
# TWO-FREQUENCY MODEL
# ============================================================

def two_frequency_model(t, p):
    """
    Модель связанных маятников:
      y = y0
          + a1*cos(w1*t) + b1*sin(w1*t)
          + a2*cos(w2*t) + b2*sin(w2*t)

    Это сумма двух близких собственных частот.
    При близких w1 и w2 получается амплитудная модуляция (биения).
    В отличие от одной затухающей синусоиды, амплитуда может
    периодически увеличиваться и уменьшаться.
    """
    y0, a1, b1, w1, a2, b2, w2 = p
    return (
        y0
        + a1 * np.cos(w1 * t) + b1 * np.sin(w1 * t)
        + a2 * np.cos(w2 * t) + b2 * np.sin(w2 * t)
    )


def linear_coefficients(t, y, w1, w2):
    """Оптимальные линейные коэффициенты при фиксированных w1, w2."""
    M = np.column_stack((
        np.ones_like(t),
        np.cos(w1 * t), np.sin(w1 * t),
        np.cos(w2 * t), np.sin(w2 * t),
    ))
    coef, _, _, _ = np.linalg.lstsq(M, y, rcond=None)
    residual = y - M @ coef
    rmse = float(np.sqrt(np.mean(residual ** 2)))
    return coef, rmse


def fit_two_frequencies(t, y):
    """
    Ищет две частоты по Lomb–Scargle, перебирает пары спектральных
    пиков, а затем уточняет параметры нелинейной оптимизацией.

    Частоты и амплитуды подгоняются по всем измеренным точкам,
    в том числе по участкам до и после перекрытия креплением.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)

    good = np.isfinite(t) & np.isfinite(y)
    t, y = t[good], y[good]

    if len(t) < MIN_POINTS_FOR_FIT:
        print(f"  [fit] мало точек: {len(t)} < {MIN_POINTS_FOR_FIT}")
        return None, None

    order = np.argsort(t)
    t, y = t[order], y[order]

    if np.ptp(t) <= 0 or np.ptp(y) < 1e-3:
        print("  [fit] недостаточный разброс времени или координаты")
        return None, None

    # Сдвиг начала времени улучшает численную устойчивость.
    t0 = float(t[0])
    tau = t - t0
    y_mean = float(np.mean(y))
    y_centered = y - y_mean

    # Неравномерная выборка допустима: Lomb–Scargle не требует
    # заполнения пропусков и равномерного шага времени.
    omega_grid = np.linspace(OMEGA_MIN, OMEGA_MAX, 14000)
    power = lombscargle(
        tau,
        y_centered,
        omega_grid,
        precenter=False,
        normalize=True,
    )

    peaks, _ = find_peaks(power)
    if len(peaks) == 0:
        peaks = np.array([int(np.argmax(power))])

    strongest = peaks[np.argsort(power[peaks])[-TOP_SPECTRAL_PEAKS:]]
    candidate_omegas = sorted(omega_grid[strongest])

    # Пары частот: исключаем практически совпадающие частоты.
    pairs = []
    for w1, w2 in combinations(candidate_omegas, 2):
        if w2 - w1 >= 0.015:
            pairs.append((w1, w2))

    # На случай, если спектр дал слишком мало локальных максимумов.
    if not pairs:
        idx = np.argsort(power)[-2:]
        ws = sorted(omega_grid[idx])
        if len(ws) < 2 or ws[1] - ws[0] < 0.015:
            print("  [fit] не удалось выделить две частоты")
            return None, None
        pairs = [(ws[0], ws[1])]

    # Сначала дешёво оцениваем пары линейной регрессией.
    scored = []
    for w1, w2 in pairs:
        coef, rmse = linear_coefficients(tau, y, w1, w2)
        scored.append((rmse, w1, w2, coef))

    scored.sort(key=lambda item: item[0])
    best = None

    # Уточняем несколько лучших пар нелинейной оптимизацией.
    for initial_rmse, w1_init, w2_init, coef in scored[:8]:
        # Параметры оптимизируются относительно tau, поэтому
        # фазы не зависят от большого абсолютного времени.
        p0 = np.array([
            coef[0], coef[1], coef[2], w1_init,
            coef[3], coef[4], w2_init
        ], dtype=float)

        lower = np.array([
            -np.inf, -np.inf, -np.inf,
            max(OMEGA_MIN, w1_init - FREQUENCY_REFINE_RANGE),
            -np.inf, -np.inf,
            max(OMEGA_MIN, w2_init - FREQUENCY_REFINE_RANGE)
        ])
        upper = np.array([
            np.inf, np.inf, np.inf,
            min(OMEGA_MAX, w1_init + FREQUENCY_REFINE_RANGE),
            np.inf, np.inf,
            min(OMEGA_MAX, w2_init + FREQUENCY_REFINE_RANGE)
        ])

        def residuals(p):
            return two_frequency_model(tau, p) - y

        try:
            opt = least_squares(
                residuals,
                p0,
                bounds=(lower, upper),
                max_nfev=3000,
                x_scale="jac",
            )
            p = opt.x

            # Канонический порядок частот.
            if p[3] > p[6]:
                p = np.array([
                    p[0], p[4], p[5], p[6],
                    p[1], p[2], p[3]
                ])

            pred = two_frequency_model(tau, p)
            rmse = float(np.sqrt(np.mean((pred - y) ** 2)))

            if best is None or rmse < best[0]:
                best = (rmse, p.copy())
        except Exception as exc:
            print(f"  [fit] ошибка уточнения пары частот: {exc}")

    if best is None:
        print("  [fit] оптимизация не дала результата")
        return None, None

    rmse, p_tau = best

    # Перевод модели от tau=t-t0 к исходному времени t:
    # сохраняем ту же форму, просто пересчитываем коэффициенты фаз.
    y0, a1, b1, w1, a2, b2, w2 = p_tau

    # a*cos(w*(t-t0)) + b*sin(w*(t-t0))
    # = A*cos(w*t) + B*sin(w*t)
    def shift_coefficients(a, b, w):
        c = np.cos(w * t0)
        s = np.sin(w * t0)
        return a * c - b * s, a * s + b * c

    a1_abs, b1_abs = shift_coefficients(a1, b1, w1)
    a2_abs, b2_abs = shift_coefficients(a2, b2, w2)

    params = np.array([
        y0, a1_abs, b1_abs, w1,
        a2_abs, b2_abs, w2
    ])

    period1 = 2 * np.pi / w1
    period2 = 2 * np.pi / w2
    delta_w = abs(w2 - w1)
    beat_period = 2 * np.pi / delta_w if delta_w > 1e-9 else np.inf

    amp1 = np.hypot(a1, b1)
    amp2 = np.hypot(a2, b2)

    print("  [fit] модель суммы двух собственных частот")
    print(f"  omega1 = {w1:.6f} rad/s; T1 = {period1:.4f} s")
    print(f"  omega2 = {w2:.6f} rad/s; T2 = {period2:.4f} s")
    print(f"  |delta omega| = {delta_w:.6f} rad/s")
    if np.isfinite(beat_period):
        print(f"  Период огибающей/биений = {beat_period:.3f} s")
    print(f"  Амплитуды компонент = {amp1:.2f}, {amp2:.2f} px")
    print(f"  RMSE = {rmse:.2f} px")

    return params, rmse


# ============================================================
# RECONSTRUCTION
# ============================================================

def reconstruct_gaps(df, params):
    """
    Восстанавливает только пропуски длиной <= MAX_GAP_FRAMES.
    Измеренные координаты не заменяет.
    """
    df = df.copy()
    df["y_pred"] = np.nan
    df["is_predicted"] = False

    if params is None:
        return df

    times = df["time_s"].to_numpy(dtype=float)
    measured_mask = (
        df["measured"].to_numpy(dtype=bool)
        & df["x_px"].notna().to_numpy()
        & df["y_px"].notna().to_numpy()
        & np.isfinite(times)
    )

    n = len(df)
    i = 0

    while i < n:
        if measured_mask[i]:
            i += 1
            continue

        j = i
        while j < n and not measured_mask[j]:
            j += 1

        gap_len = j - i

        if gap_len <= MAX_GAP_FRAMES:
            valid = np.isfinite(times[i:j])
            if np.any(valid):
                indices = df.index[i:j][valid]
                df.loc[indices, "y_pred"] = two_frequency_model(
                    times[i:j][valid], params
                )
                df.loc[indices, "is_predicted"] = True

        i = j

    return df


# ============================================================
# PROCESS ONE CSV
# ============================================================

def process_csv(csv_path):
    output_dir = csv_path.parent

    print("\n" + "=" * 70)
    print(f"Обрабатываю: {csv_path}")
    print("=" * 70)

    df = pd.read_csv(csv_path)

    required = ["frame", "time_s", "x_px", "y_px", "measured"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Нет столбца {col} в CSV: {csv_path}")

    df = df.sort_values("frame").reset_index(drop=True)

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

    if len(measured) < MIN_POINTS_FOR_FIT:
        print(f"[skip] Недостаточно измеренных точек: {len(measured)}")
        return False

    t_meas = measured["time_s"].to_numpy(dtype=float)
    y_meas = measured["y_px"].to_numpy(dtype=float)

    params, rmse = fit_two_frequencies(t_meas, y_meas)

    if params is None:
        print("Не удалось подогнать модель — восстановление отключено.")
    elif rmse > MAX_FIT_RMSE:
        print(
            f"  [warning] RMSE={rmse:.2f} px больше "
            f"порога {MAX_FIT_RMSE:.1f} px. "
            "Проверьте визуально качество подгонки."
        )

    df = reconstruct_gaps(df, params)

    valid_measured = (
        df["measured"]
        & df["x_px"].notna()
        & df["y_px"].notna()
        & df["time_s"].notna()
    )
    df["y_final"] = df["y_px"].where(valid_measured, df["y_pred"])

    # --------------------------------------------------------
    # PLOT
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(15, 7))

    ax.plot(
        t_meas, y_meas, "o",
        markersize=2.5,
        color="tab:blue",
        label="Измеренные точки",
    )

    pred_mask = df["is_predicted"].to_numpy()
    if np.any(pred_mask):
        ax.plot(
            df.loc[pred_mask, "time_s"],
            df.loc[pred_mask, "y_pred"],
            "o",
            markersize=2.5,
            color="tab:red",
            label="Восстановленные точки",
        )

    ax.plot(
        df["time_s"], df["y_final"],
        "-", linewidth=0.8, color="gray", alpha=0.55,
        label="Итоговая траектория",
    )

    if params is not None:
        valid_times = df["time_s"].dropna()
        if not valid_times.empty:
            t_dense = np.linspace(
                valid_times.min(), valid_times.max(), 5000
            )
            ax.plot(
                t_dense,
                two_frequency_model(t_dense, params),
                "--",
                linewidth=1.3,
                color="tab:green",
                label="Подгонка: сумма двух синусоид",
            )

    ax.set_xlabel("Время, с")
    ax.set_ylabel("y, px")
    ax.set_title(
        f"Вертикальная координата y(t): {csv_path.parent.name}"
    )
    ax.grid()
    ax.legend()
    fig.tight_layout()

    plot_path = output_dir / "y_with_reconstruction.png"
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)

    reconstructed_csv = output_dir / "trajectory_reconstructed.csv"
    df.to_csv(reconstructed_csv, index=False)

    print(f"\nВсего кадров: {len(df)}")
    print(f"Измеренных точек: {len(measured)}")
    print(f"Восстановленных точек: {int(df['is_predicted'].sum())}")
    print(f"График: {plot_path.resolve()}")
    print(f"CSV: {reconstructed_csv.resolve()}")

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
            print(f"[ERROR] {csv_path}: {exc}")

    print("\n========== ALL FITS FINISHED ==========")
    print(f"Успешно обработано: {success_count}")
    print(f"Пропущено/ошибок: {skipped_count}")
    print(f"Всего CSV: {len(csv_files)}")


if __name__ == "__main__":
    main()
