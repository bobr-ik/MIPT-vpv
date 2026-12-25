
from pathlib import Path
import sys

import numpy as np
import pandas as pd


# ============================================================
# НАСТРОЙКИ
# ============================================================

ROOT = Path("./zz_periods")

# Массы в граммах.
# Укажи здесь те массы, которые уже учитывают поправку 1610 г.
MASS_BY_SERIES = {
    "1": 7277.3,
    "2": 6261.8,
    "3": 4697.3,
    "4": 3681.8,
    "5": 1851.1,
    "6": 1295.1,
}

# Если значения выше ЕЩЁ НЕ включают поправку,
# укажи здесь 1610. Если уже включают — оставь 0.
MASS_CORRECTION_G = 1610

TRANSFER_FILE = "transfer_periods_per_experiment.csv"
SYNC_FILE = "sync_periods_per_experiment.csv"
ASYNC_FILE = "async_periods_per_experiment.csv"

OUTPUT_FILE = ROOT / "all_experimental_data.csv"


# ============================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================

def read_csv(path):
    if not path.exists():
        print(f"[ПРЕДУПРЕЖДЕНИЕ] Нет файла: {path}")
        return pd.DataFrame()

    return pd.read_csv(path)


def to_bool(value):
    if pd.isna(value):
        return np.nan

    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    return str(value).strip().lower() in {
        "true", "1", "yes", "да"
    }


def get_period_column(df):
    for col in ("T", "T_ext"):
        if col in df.columns:
            values = pd.to_numeric(df[col], errors="coerce")
            if values.notna().any():
                return values

    raise ValueError(
        f"Не найден столбец периода. "
        f"Столбцы: {list(df.columns)}"
    )


def prepare_common(df):
    if df.empty:
        return df

    df = df.copy()

    for col in ("ball", "exp"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df.dropna(subset=["ball", "exp"])


def prepare_transfer(series_dir):
    path = series_dir / "transfer" / TRANSFER_FILE
    df = prepare_common(read_csv(path))

    if df.empty:
        return pd.DataFrame()

    df["T_transfer"] = pd.to_numeric(
        df["T_beat"], errors="coerce"
    )

    if "used" in df.columns:
        df["transfer_used"] = df["used"].apply(to_bool)
    else:
        df["transfer_used"] = np.nan

    if "ok_beat" in df.columns:
        df["transfer_ok"] = df["ok_beat"].apply(to_bool)
    else:
        df["transfer_ok"] = np.nan

    result = df[
        ["ball", "exp", "T_transfer",
         "transfer_used", "transfer_ok"]
    ].copy()

    return result


def prepare_mode(series_dir, mode):
    filename = SYNC_FILE if mode == "sync" else ASYNC_FILE

    path = series_dir / mode / filename
    df = prepare_common(read_csv(path))

    if df.empty:
        return pd.DataFrame()

    df[f"T_{mode}"] = get_period_column(df)

    used_col = f"{mode}_used"
    ok_col = f"{mode}_ok"

    if "used" in df.columns:
        df[used_col] = df["used"].apply(to_bool)
    else:
        df[used_col] = np.nan

    if "ok" in df.columns:
        df[ok_col] = df["ok"].apply(to_bool)
    else:
        df[ok_col] = np.nan

    return df[
        ["ball", "exp", f"T_{mode}", used_col, ok_col]
    ].copy()


def add_duplicate_index(df):
    """
    Позволяет корректно сопоставить строки,
    даже если в исходном CSV есть повторяющиеся
    комбинации ball + exp.
    """
    if df.empty:
        return df

    df = df.copy()
    df["_duplicate"] = df.groupby(
        ["ball", "exp"]
    ).cumcount()

    return df


# ============================================================
# СБОР ДАННЫХ
# ============================================================

def main():
    if not ROOT.is_dir():
        raise FileNotFoundError(
            f"Не найдена папка {ROOT.resolve()}"
        )

    all_series = []

    for series, base_mass in MASS_BY_SERIES.items():
        series_dir = ROOT / series

        if not series_dir.is_dir():
            print(f"[ПРОПУСК] Нет папки {series_dir}")
            continue

        mass = base_mass + MASS_CORRECTION_G

        print(f"\nСерия {series}: масса {mass:.1f} г")

        transfer = add_duplicate_index(
            prepare_transfer(series_dir)
        )

        sync = add_duplicate_index(
            prepare_mode(series_dir, "sync")
        )

        async_data = add_duplicate_index(
            prepare_mode(series_dir, "async")
        )

        # Объединяем по шарику, номеру опыта
        # и порядковому номеру дубликата.
        keys = ["ball", "exp", "_duplicate"]

        merged = transfer.merge(
            sync, on=keys, how="outer"
        )

        merged = merged.merge(
            async_data, on=keys, how="outer"
        )

        if merged.empty:
            print("  Нет данных")
            continue

        # Период биений из sync и async
        merged["T_beat_sync_async"] = np.nan

        valid = (
            merged["T_sync"].notna()
            & merged["T_async"].notna()
            & (merged["T_sync"] > 0)
            & (merged["T_async"] > 0)
        )

        dfreq = (
            1 / merged.loc[valid, "T_sync"]
            - 1 / merged.loc[valid, "T_async"]
        ).abs()

        merged.loc[valid, "T_beat_sync_async"] = (
            1 / dfreq.replace(0, np.nan)
        )

        # Разность результатов методов
        merged["difference_s"] = (
            merged["T_beat_sync_async"]
            - merged["T_transfer"]
        )

        merged["relative_difference_percent"] = (
            100 * merged["difference_s"]
            / merged["T_transfer"]
        )

        merged["series"] = series
        merged["mass_g"] = mass

        merged = merged.drop(columns="_duplicate")

        all_series.append(merged)

        print(f"  Строк собрано: {len(merged)}")

    if not all_series:
        raise RuntimeError("Не удалось собрать ни одной строки.")

    result = pd.concat(
        all_series,
        ignore_index=True
    )

    # Упорядочиваем столбцы
    first_columns = [
        "series",
        "mass_g",
        "ball",
        "exp",
        "T_transfer",
        "T_sync",
        "T_async",
        "T_beat_sync_async",
        "difference_s",
        "relative_difference_percent",
        "transfer_used",
        "transfer_ok",
        "sync_used",
        "sync_ok",
        "async_used",
        "async_ok",
    ]

    columns = [
        col for col in first_columns if col in result.columns
    ]

    other_columns = [
        col for col in result.columns if col not in columns
    ]

    result = result[columns + other_columns]

    result = result.sort_values(
        ["mass_g", "ball", "exp"]
    )

    result.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 60)
    print("СБОР ДАННЫХ ЗАВЕРШЁН")
    print("=" * 60)

    print(f"Всего строк: {len(result)}")
    print(f"Серий: {result['series'].nunique()}")
    print(f"Шариков: {result['ball'].nunique()}")

    print(f"\nФайл: {OUTPUT_FILE.resolve()}")

    print("\nПервые строки таблицы:")
    print(result.head(15).to_string(index=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nОШИБКА: {exc}", file=sys.stderr)
        sys.exit(1)
