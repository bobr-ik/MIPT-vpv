from pathlib import Path
import math
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Масса задаётся для каждой серии (имя папки внутри zz_periods).
# Замени значения на свои; здесь пример в граммах.
ROOT = Path("./zz_periods")
MASS_BY_SERIES = {
    "1": 7277.3,
    "2": 6261.8,
    "3": 4697.3,
    "4": 3681.8,
    "5": 1851.1,
    "6": 1295.1,
}
MASS_UNIT = "г"
# Какой маятник использовать во всех расчётах
BALL_TO_USE = 1

TRANSFER_FILE = "transfer_periods_per_experiment.csv"
SYNC_FILE = "sync_periods_per_experiment.csv"
ASYNC_FILE = "async_periods_per_experiment.csv"

OUTPUT_PNG = ROOT / "beat_period_vs_mass.png"
OUTPUT_CSV = ROOT / "beat_period_vs_mass.csv"


def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Не найден файл: {path}")
    return pd.read_csv(path)


def filter_used(df):
    if "used" not in df.columns:
        return df.copy()
    used = df["used"]
    if used.dtype != bool:
        used = used.astype(str).str.strip().str.lower().isin(
            {"true", "1", "yes", "да"}
        )
    return df.loc[used].copy()


def get_period_column(df, description):
    for col in ("T", "T_ext"):
        if col in df.columns:
            values = pd.to_numeric(df[col], errors="coerce")
            if values.notna().any():
                return values
    raise ValueError(
        f"Не найден столбец периода для {description}; "
        f"доступные столбцы: {list(df.columns)}"
    )


def mean_std(values):
    x = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(float)
    x = x[np.isfinite(x)]
    if not len(x):
        return math.nan, math.nan, 0
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0, len(x)


def transfer_stats(series_dir):
    path = series_dir / "transfer" / TRANSFER_FILE
    df = filter_used(read_csv(path))
    if "T_beat" not in df:
        raise ValueError(f"В {path} нет столбца T_beat")
    mean, std, n = mean_std(df["T_beat"])
    return mean, std, n

def sync_async_stats(series_dir):
    sync = read_csv(series_dir / "sync" / SYNC_FILE)
    anti = read_csv(series_dir / "async" / ASYNC_FILE)

    # Оставляем только выбранный маятник
    sync = sync[sync["ball"] == BALL_TO_USE].copy()
    anti = anti[anti["ball"] == BALL_TO_USE].copy()

    sync = filter_used(sync)
    anti = filter_used(anti)

    sync["T_sync"] = get_period_column(sync, "sync")
    anti["T_async"] = get_period_column(anti, "async")

    keys = ["exp"]

    sync = sync.groupby(keys, as_index=False)["T_sync"].mean()
    anti = anti.groupby(keys, as_index=False)["T_async"].mean()

    paired = sync.merge(anti, on=keys, how="inner")

    if paired.empty:
        raise ValueError("Не удалось сопоставить sync и async")

    paired["delta_f"] = (
        1 / paired["T_sync"] - 1 / paired["T_async"]
    ).abs()

    paired = paired.replace([np.inf, -np.inf], np.nan)
    paired = paired.dropna(subset=["delta_f"])
    paired = paired[paired["delta_f"] > 0]

    if paired.empty:
        raise ValueError("Нет корректных пар sync/async")

    mean_df = paired["delta_f"].mean()
    T_beat = 1 / mean_df

    if len(paired) > 1:
        sd_df = paired["delta_f"].std(ddof=1)
        sem_df = sd_df / np.sqrt(len(paired))
        sem_T = sem_df / mean_df**2
    else:
        sem_T = 0.0

    return T_beat, sem_T, len(paired)


def main():
    if not ROOT.is_dir():
        raise FileNotFoundError(
            f"Не найдена папка {ROOT.resolve()}. Запусти скрипт из папки проекта."
        )

    rows = []
    for series, mass in MASS_BY_SERIES.items():
        folder = ROOT / series
        if not folder.is_dir():
            print(f"[ПРОПУСК] Нет папки {folder}")
            continue

        print(f"Серия {series}, масса {mass} {MASS_UNIT}")
        try:
            t_transfer, sd_transfer, n_transfer = transfer_stats(folder)
            t_modes, sd_modes, n_modes = sync_async_stats(folder)
        except (FileNotFoundError, ValueError, KeyError) as exc:
            print(f"[ОШИБКА] {series}: {exc}")
            continue

        rows.append({
            "series": series,
            "mass": float(mass),
            "T_beat_transfer_s": t_transfer,
            "sd_transfer_s": sd_transfer,
            "n_transfer": n_transfer,
            "T_beat_sync_async_s": t_modes,
            "sd_sync_async_s": sd_modes,
            "n_sync_async_pairs": n_modes,
        })
        print(f"  transfer: {t_transfer:.4f} s (n={n_transfer})")
        print(f"  sync+async: {t_modes:.4f} s (n={n_modes})")

    if not rows:
        raise RuntimeError("Нет данных для построения графика.")

    result = pd.DataFrame(rows).sort_values("mass")
    result.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.errorbar(
        result["mass"], result["T_beat_transfer_s"],
        yerr=result["sd_transfer_s"], fmt="o-", capsize=4,
        linewidth=1.8, markersize=7, label="Измерено (transfer)"
    )
    ax.errorbar(
        result["mass"], result["T_beat_sync_async_s"],
        yerr=result["sd_sync_async_s"], fmt="s--", capsize=4,
        linewidth=1.8, markersize=7, label="Вычислено из sync и async"
    )

    ax.set_xlabel(f"Масса, {MASS_UNIT}")
    ax.set_ylabel("Период биений, с")
    ax.set_title("Зависимость периода биений от массы")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_PNG, dpi=200)
    plt.show()

    print(f"\nГрафик: {OUTPUT_PNG.resolve()}")
    print(f"Таблица: {OUTPUT_CSV.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nОШИБКА: {exc}", file=sys.stderr)
        sys.exit(1)
