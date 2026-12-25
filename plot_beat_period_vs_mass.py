
from pathlib import Path
import sys

import numpy as np
import pandas as pd


# ============================================================
# НАСТРОЙКИ
# ============================================================

ROOT = Path("./zz_periods")

MASS_BY_SERIES = {
    "1": 7277.3,
    "2": 6261.8,
    "3": 4697.3,
    "4": 3681.8,
    "5": 1851.1,
    "6": 1295.1,
}

FILES = {
    "solo": "solo_periods_per_experiment.csv",
    "sync": "sync_periods_per_experiment.csv",
    "async": "async_periods_per_experiment.csv",
    "transfer": "transfer_periods_per_experiment.csv",
}

OUTPUT_FILE = ROOT / "all_experiments_combined.csv"


# ============================================================
# ЗАГРУЗКА
# ============================================================

def read_kind(series_dir, kind, series):
    path = series_dir / kind / FILES[kind]

    if not path.exists():
        print(f"[НЕТ ФАЙЛА] {path}")
        return None

    df = pd.read_csv(path)

    # Проверяем необходимые идентификаторы
    required = {"ball", "exp"}

    if not required.issubset(df.columns):
        raise ValueError(
            f"В {path} отсутствуют столбцы {required - set(df.columns)}"
        )

    df["ball"] = pd.to_numeric(df["ball"], errors="coerce")
    df["exp"] = pd.to_numeric(df["exp"], errors="coerce")

    df = df.dropna(subset=["ball", "exp"]).copy()

    df["ball"] = df["ball"].astype(int)
    df["exp"] = df["exp"].astype(int)

    # Основной период для каждого типа измерения
    if kind == "transfer":
        period_col = "T_beat"
    else:
        period_col = "T"

    if period_col not in df.columns:
        raise ValueError(
            f"В {path} нет столбца периода {period_col}"
        )

    df[period_col] = pd.to_numeric(
        df[period_col], errors="coerce"
    )

    # Переименовываем основной период
    period_names = {
        "solo": "T_solo",
        "sync": "T_sync",
        "async": "T_async",
        "transfer": "T_transfer",
    }

    df = df.rename(columns={
        period_col: period_names[kind]
    })

    # Добавляем префикс ко всем остальным столбцам,
    # кроме ключей объединения и основного периода.
    rename = {}

    for col in df.columns:
        if col not in {"ball", "exp", "series"}:
            if col != period_names[kind]:
                rename[col] = f"{kind}_{col}"

    df = df.rename(columns=rename)

    # Серия задаётся из имени папки
    df["series"] = int(series)

    return df


# ============================================================
# ОСНОВНАЯ ФУНКЦИЯ
# ============================================================

def main():
    if not ROOT.is_dir():
        raise FileNotFoundError(
            f"Не найдена папка {ROOT.resolve()}"
        )

    all_series = []

    for series, mass in MASS_BY_SERIES.items():
        series_dir = ROOT / series

        if not series_dir.is_dir():
            print(f"[ПРОПУСК] Нет папки {series_dir}")
            continue

        print(f"\nСерия {series}, масса {mass} г")

        merged = None

        for kind in ("solo", "sync", "async", "transfer"):
            df = read_kind(series_dir, kind, series)

            if df is None:
                continue

            if merged is None:
                merged = df
            else:
                merged = merged.merge(
                    df,
                    on=["series", "ball", "exp"],
                    how="outer",
                    validate="one_to_one"
                )

            print(f"  {kind}: {len(df)} измерений")

        if merged is None:
            continue

        merged["mass_g"] = float(mass)

        all_series.append(merged)

    if not all_series:
        raise RuntimeError("Не удалось загрузить ни одной таблицы.")

    result = pd.concat(all_series, ignore_index=True)

    # Переставляем основные столбцы в начало
    first_columns = [
        "mass_g",
        "series",
        "exp",
        "ball",
        "T_sync",
        "T_async",
        "T_transfer",
        "T_solo",
    ]

    other_columns = [
        col for col in result.columns
        if col not in first_columns
    ]

    result = result[
        [col for col in first_columns if col in result.columns]
        + other_columns
    ]

    # Сортировка по массе, эксперименту и шарику
    result = result.sort_values(
        ["mass_g", "exp", "ball"]
    ).reset_index(drop=True)

    result.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 60)
    print("ГОТОВО")
    print("=" * 60)
    print(f"Всего строк: {len(result)}")
    print(f"Всего столбцов: {len(result.columns)}")
    print(f"Файл: {OUTPUT_FILE.resolve()}")

    print("\nПервые строки:")
    print(result[first_columns].to_string(index=False))

    print("\nВсе столбцы:")
    for col in result.columns:
        print(f"  {col}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nОШИБКА: {exc}", file=sys.stderr)
        sys.exit(1)
