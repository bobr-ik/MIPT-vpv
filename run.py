import os
import sys
import runpy
import argparse
from pathlib import Path

# ===== НАСТРОЙКИ =====
# Список скриптов. Можно указать разные SERIES для каждого.
# Если у файлов одинаковые имена в разных папках — укажи пути.
n = 6
SCRIPTS = [
    ("zz_scripts/async.py", [n]),
    ("zz_scripts/sync.py", [n]),
    ("zz_scripts/solo.py", [n]),
    ("zz_scripts/transfer.py", [n]),   # второй код (transfer)
]
# =====================


def run_script(path: str, series: list[int], base_dir: Path):
    p = base_dir / path
    if not p.exists():
        print(f"[SKIP] нет файла: {p}")
        return False

    print(f"\n{'='*70}\n[RUN] {path}   SERIES={series}\n{'='*70}")

    # runpy.run_path выполняет файл как __main__, но без sys.argv-магии.
    # Чтобы подменить SERIES, используем init_globals: они попадут в globals
    # до выполнения кода. Однако строка `SERIES = [4]` внутри файла
    # перезапишет init_globals. Поэтому идём другим путём:
    # читаем файл, заменяем строку SERIES = [...] на нужную, и исполняем.
    src = p.read_text(encoding="utf-8")

    # Заменяем только первую строку вида SERIES = [...]
    import re
    src_new, n = re.subn(
        r"^SERIES\s*=\s*\[[^\]]*\]",
        f"SERIES = {series!r}",
        src,
        count=1,
        flags=re.MULTILINE,
    )
    if n == 0:
        print(f"[WARN] в {path} не найдена строка SERIES = [...] — запускаю как есть")

    # Меняем рабочую директорию, если скрипты лежат не рядом с run.py
    old_cwd = os.getcwd()
    os.chdir(base_dir)
    try:
        runpy.run_path(str(p), run_name="__main__", init_globals={"__file__": str(p)})
        # Примечание: run_path читает файл сам, поэтому подменённый src
        # не будет использован. Ниже — корректный вариант через exec.
    finally:
        os.chdir(old_cwd)
    return True


def run_script_exec(path: str, series: list[int], base_dir: Path):
    """Корректный вариант: подменяем SERIES и исполняем код как __main__."""
    p = base_dir / path
    if not p.exists():
        print(f"[SKIP] нет файла: {p}")
        return False

    print(f"\n{'='*70}\n[RUN] {path}   SERIES={series}\n{'='*70}")

    import re
    src = p.read_text(encoding="utf-8")
    src_new, n = re.subn(
        r"^SERIES\s*=\s*\[[^\]]*\]",
        f"SERIES = {series!r}",
        src,
        count=1,
        flags=re.MULTILINE,
    )
    if n == 0:
        print(f"[WARN] в {path} не найдена SERIES — запускаю как есть")
    else:
        src = src_new

    old_cwd = os.getcwd()
    os.chdir(base_dir)
    try:
        g = {
            "__name__": "__main__",
            "__file__": str(p),
            "__builtins__": __builtins__,
        }
        exec(compile(src, str(p), "exec"), g)
    finally:
        os.chdir(old_cwd)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", type=int, nargs="+", default=None,
                    help="Переопределить SERIES для всех скриптов, напр. --series 4 5")
    ap.add_argument("--only", type=str, default=None,
                    help="Запустить только один скрипт по имени, напр. --only script4.py")
    args = ap.parse_args()

    base_dir = Path(__file__).resolve().parent
    ok = True
    for name, series in SCRIPTS:
        if args.only and args.only != name:
            continue
        s = args.series if args.series is not None else series
        try:
            run_script_exec(name, s, base_dir)
        except Exception as e:
            ok = False
            print(f"[ERROR] {name}: {e!r}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()