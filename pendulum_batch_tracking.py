import cv2
import numpy as np
import pandas as pd

from pathlib import Path
from collections import deque


# ============================================================
# SETTINGS
# ============================================================

VIDEOS_DIR = "videos"
OUTPUT_DIR = "results"
OUTPUT_CSV_NAME = "trajectory.csv"
OUTPUT_VIDEO_NAME = "tracked_video.mp4"

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv"}

BALL_BOX_WIDTH = 55
BALL_BOX_HEIGHT = 55

PREVIEW_WIDTH = 950
PREVIEW_HEIGHT = 650

BACKGROUND_SAMPLES = 41

MIN_AREA = 180
MAX_AREA = 25000

MIN_CONFIDENCE = 0.32

BASE_THRESHOLD = 18
NOISE_MULTIPLIER = 3.0
MAX_THRESHOLD = 75

# Максимальный интервал для оценки движения по истории
MAX_GAP = 90
HISTORY_SIZE = 30

MIN_ASPECT = 0.45
MAX_ASPECT = 2.2

# Поиск шарика после возвращения к последней видимой точке
REACQUIRE_MIN_AREA = 50
REACQUIRE_MAX_AREA = 25000
REACQUIRE_MIN_ASPECT = 0.25
REACQUIRE_MAX_ASPECT = 4.0
REACQUIRE_MIN_CONFIDENCE = 0.18

# Допуск вокруг последней точки перед препятствием (координаты внутри ROI)
RETURN_MAX_DX = 75
RETURN_MAX_DY = 75

# Не пытаемся повторно захватить шарик в тот же самый кадр,
# в котором обычный трекинг впервые потерял его.
WAIT_MIN_FRAMES = 1

# Максимальный скачок при обычном трекинге
MAX_NORMAL_JUMP = 140

# Раздельные margin по осям
OBSTACLE_MARGIN_X = 6
OBSTACLE_MARGIN_Y = 2


# ============================================================
# ROI SELECTION
# ============================================================

def select_rectangle(frame, title):

    h, w = frame.shape[:2]

    scale = min(
        PREVIEW_WIDTH / w,
        PREVIEW_HEIGHT / h,
        1.0
    )

    preview = cv2.resize(
        frame,
        None,
        fx=scale,
        fy=scale
    )

    print(title)

    roi = cv2.selectROI(
        title,
        preview,
        fromCenter=False
    )

    cv2.destroyWindow(title)

    x, y, rw, rh = map(int, roi)

    if rw == 0 or rh == 0:
        raise RuntimeError("Rectangle not selected!")

    return (
        round(x / scale),
        round(y / scale),
        round(rw / scale),
        round(rh / scale)
    )


# ============================================================
# BACKGROUND
# ============================================================

def build_background(path, roi, total_frames):

    cap = cv2.VideoCapture(path)

    x, y, w, h = roi

    indices = np.linspace(
        0,
        total_frames - 1,
        min(BACKGROUND_SAMPLES, total_frames),
        dtype=int
    )

    samples = []

    print("\nBuilding background...")

    for i, idx in enumerate(indices):

        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))

        ret, frame = cap.read()

        if not ret:
            continue

        crop = frame[y:y+h, x:x+w]

        lab = cv2.cvtColor(
            crop,
            cv2.COLOR_BGR2LAB
        )

        samples.append(lab.astype(np.float32))

        if i % 5 == 0:
            print(f"Background: {i+1}/{len(indices)}")

    cap.release()

    if len(samples) < 5:
        raise RuntimeError("Cannot build background!")

    stack = np.stack(samples, axis=0)

    background = np.median(
        stack,
        axis=0
    ).astype(np.uint8)

    deviations = np.max(
        np.abs(stack - background.astype(np.float32)),
        axis=3
    )

    noise_map = np.median(
        deviations,
        axis=0
    )

    noise_map = cv2.GaussianBlur(
        noise_map.astype(np.float32),
        (15, 15),
        0
    )

    noise_map = np.clip(
        noise_map,
        0,
        35
    )

    print("Background ready!")

    return background, noise_map


# ============================================================
# OBSTACLE MASK
# ============================================================

def make_obstacle_mask(roi, obstacle):

    x0, y0, rw, rh = roi
    ox, oy, ow, oh = obstacle

    mask = np.zeros(
        (rh, rw),
        dtype=np.uint8
    )

    left = max(0, ox - x0)
    top = max(0, oy - y0)

    right = min(rw, ox + ow - x0)
    bottom = min(rh, oy + oh - y0)

    if right > left and bottom > top:
        mask[top:bottom, left:right] = 255

    return mask


# ============================================================
# FOREGROUND
# ============================================================

def get_foreground(
    frame,
    background,
    noise_map,
    roi,
    obstacle_mask
):

    x, y, w, h = roi

    crop = frame[y:y+h, x:x+w]

    lab = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2LAB
    )

    lab = cv2.GaussianBlur(
        lab,
        (3, 3),
        0
    )

    bg = cv2.GaussianBlur(
        background,
        (3, 3),
        0
    )

    difference = cv2.absdiff(lab, bg)

    difference = np.max(
        difference,
        axis=2
    ).astype(np.float32)

    threshold_map = np.clip(
        BASE_THRESHOLD + NOISE_MULTIPLIER * noise_map,
        BASE_THRESHOLD,
        MAX_THRESHOLD
    )

    mask = (
        difference > threshold_map
    ).astype(np.uint8) * 255

    kernel_open = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel_open
    )

    kernel_close = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (7, 7)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel_close
    )

    # Исключаем крепление из поиска
    mask[obstacle_mask > 0] = 0

    return mask, difference, threshold_map


# ============================================================
# CANDIDATE DETECTION
# ============================================================

def detect_candidates(mask, reacquire=False):

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    if reacquire:
        min_area = REACQUIRE_MIN_AREA
        max_area = REACQUIRE_MAX_AREA
        min_aspect = REACQUIRE_MIN_ASPECT
        max_aspect = REACQUIRE_MAX_ASPECT
    else:
        min_area = MIN_AREA
        max_area = MAX_AREA
        min_aspect = MIN_ASPECT
        max_aspect = MAX_ASPECT

    for contour in contours:

        area = cv2.contourArea(contour)

        if not min_area <= area <= max_area:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        if w == 0 or h == 0:
            continue

        aspect = w / h

        if not min_aspect <= aspect <= max_aspect:
            continue

        perimeter = cv2.arcLength(
            contour,
            True
        )

        if perimeter <= 0:
            continue

        circularity = (
            4 * np.pi * area /
            (perimeter ** 2)
        )

        moments = cv2.moments(contour)

        if moments["m00"] == 0:
            continue

        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]

        extent = area / (w * h)

        shape_score = (
            0.7 * min(circularity, 1.0) +
            0.3 * min(extent, 1.0)
        )

        candidates.append({
            "center": (cx, cy),
            "bbox": (x, y, w, h),
            "area": area,
            "circularity": circularity,
            "shape_score": shape_score,
            "contour": contour
        })

    return candidates


# ============================================================
# OBSTACLE FILTER
# ============================================================

def intersects_obstacle(candidate, roi, obstacle):

    x0, y0, _, _ = roi
    ox, oy, ow, oh = obstacle

    bx, by, bw, bh = candidate["bbox"]

    bx += x0
    by += y0

    bx1 = bx - OBSTACLE_MARGIN_X
    by1 = by - OBSTACLE_MARGIN_Y
    bx2 = bx + bw + OBSTACLE_MARGIN_X
    by2 = by + bh + OBSTACLE_MARGIN_Y

    return not (
        bx2 <= ox or
        bx1 >= ox + ow or
        by2 <= oy or
        by1 >= oy + oh
    )


# ============================================================
# SIZE SCORE
# ============================================================

def get_size_score(candidate, typical_area):

    if typical_area is None:
        return 0.5

    ratio = candidate["area"] / typical_area

    return float(
        np.exp(-abs(np.log(max(ratio, 1e-6))))
    )


# ============================================================
# MOTION PREDICTION
# ============================================================

def predict_position(history, frame_idx):

    if len(history) < 2:
        return None

    f1, p1 = history[-2]
    f2, p2 = history[-1]

    dt = f2 - f1

    if dt <= 0:
        return None

    gap = frame_idx - f2

    if gap > MAX_GAP:
        return None

    vx = (p2[0] - p1[0]) / dt
    vy = (p2[1] - p1[1]) / dt

    # Затухание при больших паузах, чтобы прогноз не улетал
    damping = np.exp(-gap / 60.0)

    return (
        p2[0] + vx * gap * damping,
        p2[1] + vy * gap * damping
    )


# ============================================================
# NORMAL TRACKING
# ============================================================

def choose_ball(
    candidates,
    history,
    frame_idx,
    typical_area
):

    if not candidates:
        return None, 0.0

    predicted = predict_position(
        history,
        frame_idx
    )

    scored = []

    for c in candidates:

        shape = c["shape_score"]

        size_score = get_size_score(
            c,
            typical_area
        )

        if predicted is not None:

            distance = np.hypot(
                c["center"][0] - predicted[0],
                c["center"][1] - predicted[1]
            )

            # Жёстко отбрасываем физически неправдоподобные скачки
            if distance > MAX_NORMAL_JUMP:
                continue

            motion_score = np.exp(
                -distance / 90
            )

            score = (
                0.40 * shape +
                0.20 * size_score +
                0.40 * motion_score
            )

        else:

            score = (
                0.70 * shape +
                0.30 * size_score
            )

        scored.append((score, c))

    if not scored:
        return None, 0.0

    scored.sort(
        key=lambda item: item[0],
        reverse=True
    )

    score, candidate = scored[0]

    if score < MIN_CONFIDENCE:
        return None, score

    return candidate, score


# ============================================================
# REACQUISITION GATE
# ============================================================

def is_reacquire_plausible(candidate, last_good, window_dx, window_dy):

    if last_good is None:
        return False

    x, y = candidate["center"]

    last_x, last_y = last_good

    dx = abs(x - last_x)
    dy = abs(y - last_y)

    return (
        dx <= window_dx and
        dy <= window_dy
    )


# ============================================================
# REACQUISITION
# ============================================================

def choose_reacquire_candidate(
    candidates,
    last_good,
    typical_area,
    window_dx,
    window_dy
):

    if not candidates or last_good is None:
        return None, 0.0

    scored = []

    for c in candidates:

        if not is_reacquire_plausible(
            c, last_good, window_dx, window_dy
        ):
            continue

        # Проверка размера: отсекаем частично обрезанные контуры
        if typical_area is not None:
            ratio = c["area"] / typical_area
            if not (0.25 <= ratio <= 4.0):
                continue

        shape_score = c["shape_score"]

        size_score = get_size_score(
            c,
            typical_area
        )

        dx = c["center"][0] - last_good[0]
        dy = c["center"][1] - last_good[1]

        distance_score = np.exp(
            -np.sqrt(
                (dx / window_dx) ** 2 +
                (dy / window_dy) ** 2
            )
        )

        score = (
            0.45 * shape_score +
            0.20 * size_score +
            0.35 * distance_score
        )

        scored.append((score, c))

    if not scored:
        return None, 0.0

    scored.sort(
        key=lambda item: item[0],
        reverse=True
    )

    score, candidate = scored[0]

    if score < REACQUIRE_MIN_CONFIDENCE:
        return None, score

    return candidate, score



# ============================================================
# VIDEO PROCESSING
# ============================================================

def process_video(video_path, roi, obstacle, output_dir):
    """Обрабатывает один ролик с уже выбранными ROI и зоной перекрытия."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_csv = output_dir / OUTPUT_CSV_NAME
    output_video = output_dir / OUTPUT_VIDEO_NAME

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"\n{'=' * 60}")
    print(f"Processing: {video_path}")
    print(f"Resolution: {width} x {height}")
    print(f"FPS: {fps}")
    print(f"Frames: {total_frames}")
    print(f"Output folder: {output_dir}")
    print(f"{'=' * 60}")

    ret, _ = cap.read()
    if not ret:
        cap.release()
        raise RuntimeError(f"Cannot read video: {video_path}")

    background, noise_map = build_background(
        str(video_path), roi, total_frames
    )

    obstacle_mask = make_obstacle_mask(roi, obstacle)

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot create output video: {output_video}")

    history = deque(maxlen=HISTORY_SIZE)
    area_history = deque(maxlen=50)

    # Последняя достоверная координата в системе ROI.
    last_good = None

    # После потери шарика у препятствия ждём его возвращения.
    waiting_return = False
    wait_anchor = None
    wait_started_frame = -1

    results = []

    show_mask = False
    show_difference = False

    window_name = "Pendulum detection"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, PREVIEW_WIDTH, PREVIEW_HEIGHT)

    frame_idx = 0
    aborted = False

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            mask, difference, threshold_map = get_foreground(
                frame, background, noise_map, roi, obstacle_mask
            )

            normal_candidates = detect_candidates(mask, reacquire=False)
            reacquire_candidates = detect_candidates(mask, reacquire=True)

            normal_candidates = [
                c for c in normal_candidates
                if not intersects_obstacle(c, roi, obstacle)
            ]
            reacquire_candidates = [
                c for c in reacquire_candidates
                if not intersects_obstacle(c, roi, obstacle)
            ]

            typical_area = (
                float(np.median(area_history))
                if len(area_history) >= 5
                else None
            )

            display = frame.copy()
            x0, y0, rw, rh = roi
            ox, oy, ow, oh = obstacle

            cv2.rectangle(
                display, (x0, y0), (x0 + rw, y0 + rh),
                (255, 255, 0), 2
            )
            cv2.rectangle(
                display, (ox, oy), (ox + ow, oy + oh),
                (0, 0, 255), 2
            )
            cv2.putText(
                display, "OCCLUSION ZONE", (ox, max(20, oy - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2
            )

            measured = False
            confidence = 0.0
            cx = np.nan
            cy = np.nan

            # ----------------------------------------------------
            # TRACKING / WAITING FOR THE BALL TO RETURN
            # ----------------------------------------------------

            returning = False
            candidate = None

            if waiting_return:
                # За препятствием не ищем шарик по всей области.
                # Ищем только около последней видимой точки.
                if frame_idx - wait_started_frame >= WAIT_MIN_FRAMES:
                    candidate, confidence = choose_reacquire_candidate(
                        reacquire_candidates,
                        wait_anchor,
                        typical_area,
                        RETURN_MAX_DX,
                        RETURN_MAX_DY
                    )

                if candidate is not None:
                    status = "RETURNED"
                    color = (0, 255, 255)
                    returning = True
                else:
                    status = "OCCLUDED"
                    color = (0, 0, 255)

            else:
                candidate, confidence = choose_ball(
                    normal_candidates, history, frame_idx, typical_area
                )

                if candidate is not None:
                    status = "TRACKING"
                    color = (0, 255, 0)
                else:
                    confidence = 0.0
                    if last_good is not None:
                        waiting_return = True
                        wait_anchor = last_good
                        wait_started_frame = frame_idx
                        status = "OCCLUDED"
                    else:
                        status = "SEARCHING"
                    color = (0, 0, 255)

            # ----------------------------------------------------
            # UPDATE TRACKING STATE
            # ----------------------------------------------------

            if candidate is not None:
                local_x, local_y = candidate["center"]
                cx = x0 + local_x
                cy = y0 + local_y

                if returning:
                    # Новый участок траектории: старые точки не
                    # должны влиять на прогноз после перекрытия.
                    history.clear()
                    waiting_return = False
                    wait_anchor = None
                    wait_started_frame = -1

                history.append((frame_idx, (local_x, local_y)))
                area_history.append(candidate["area"])
                last_good = (local_x, local_y)
                measured = True

            # ----------------------------------------------------
            # DRAW BALL
            # ----------------------------------------------------

            if measured:
                bx = int(cx - BALL_BOX_WIDTH / 2)
                by = int(cy - BALL_BOX_HEIGHT / 2)
                cv2.rectangle(
                    display,
                    (bx, by),
                    (bx + BALL_BOX_WIDTH, by + BALL_BOX_HEIGHT),
                    (0, 255, 0), 2
                )
                cv2.circle(
                    display, (int(cx), int(cy)), 4, (0, 0, 255), -1
                )

            # ----------------------------------------------------
            # DRAW LAST GOOD POSITION
            # ----------------------------------------------------

            if last_good is not None and not measured:
                cv2.circle(
                    display,
                    (int(x0 + last_good[0]), int(y0 + last_good[1])),
                    7, (255, 255, 0), 2
                )

            # ----------------------------------------------------
            # DEBUG: PREDICTED POSITION
            # ----------------------------------------------------

            pred = (
                None if waiting_return
                else predict_position(history, frame_idx)
            )

            if pred is not None:
                cv2.circle(
                    display,
                    (int(x0 + pred[0]), int(y0 + pred[1])),
                    8, (255, 0, 255), 2
                )

            # ----------------------------------------------------
            # TRAJECTORY
            # ----------------------------------------------------

            if len(history) > 1:
                points = np.array([
                    (int(p[0] + x0), int(p[1] + y0))
                    for _, p in history
                ], dtype=np.int32)

                cv2.polylines(
                    display, [points], False, (255, 0, 0), 2
                )

            # ----------------------------------------------------
            # TEXT
            # ----------------------------------------------------

            time_s = frame_idx / fps

            cv2.putText(
                display,
                f"Frame: {frame_idx}  Time: {time_s:.3f}s",
                (20, 35), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2
            )
            cv2.putText(
                display, status, (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
            )
            cv2.putText(
                display, f"Confidence: {confidence:.3f}", (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
            )

            # ----------------------------------------------------
            # SAVE DATA
            # ----------------------------------------------------

            results.append({
                "frame": frame_idx,
                "time_s": time_s,
                "x_px": cx,
                "y_px": cy,
                "confidence": confidence,
                "measured": measured,
                "candidate_count": len(reacquire_candidates),
                "status": status
            })

            writer.write(display)

            # ----------------------------------------------------
            # PREVIEW
            # ----------------------------------------------------

            scale = min(
                PREVIEW_WIDTH / width,
                PREVIEW_HEIGHT / height
            )
            preview = cv2.resize(
                display, None, fx=scale, fy=scale,
                interpolation=cv2.INTER_AREA
            )
            cv2.imshow(window_name, preview)

            if show_mask:
                cv2.imshow(
                    "Mask",
                    cv2.resize(mask, None, fx=scale, fy=scale)
                )

            if show_difference:
                diff_view = np.clip(
                    difference * 3, 0, 255
                ).astype(np.uint8)
                threshold_view = np.clip(
                    threshold_map * 3, 0, 255
                ).astype(np.uint8)

                cv2.imshow(
                    "Difference",
                    cv2.resize(diff_view, None, fx=scale, fy=scale)
                )
                cv2.imshow(
                    "Threshold",
                    cv2.resize(threshold_view, None, fx=scale, fy=scale)
                )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                aborted = True
                break
            elif key == ord("m"):
                show_mask = not show_mask
                if not show_mask:
                    cv2.destroyWindow("Mask")
            elif key == ord("n"):
                show_difference = not show_difference
                if not show_difference:
                    cv2.destroyWindow("Difference")
                    cv2.destroyWindow("Threshold")

            frame_idx += 1

            if frame_idx % 300 == 0:
                print(f"{video_path.name}: {frame_idx}/{total_frames}")

    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    # Сохраняем даже частично обработанный ролик, если пользователь
    # нажал q. Это позволяет не потерять уже обработанные данные.
    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False)

    print(f"\nFinished: {video_path.name}")
    print("CSV:", output_csv)
    print("Video:", output_video)

    if len(df) > 0:
        print("Detected:", int(df["measured"].sum()), "/", len(df))
        print(
            "Detection rate:",
            round(100 * df["measured"].mean(), 2),
            "%"
        )
        print("\nStatus counts:")
        print(df["status"].value_counts())

    return not aborted


# ============================================================
# BATCH ENTRY POINT
# ============================================================

def main():
    videos_dir = Path(VIDEOS_DIR)
    output_root = Path(OUTPUT_DIR)

    if not videos_dir.exists() or not videos_dir.is_dir():
        raise RuntimeError(
            f"Папка '{VIDEOS_DIR}' не найдена. "
            "Создай её рядом со скриптом и положи туда видео."
        )

    video_files = sorted(
        p for p in videos_dir.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )

    if not video_files:
        raise RuntimeError(
            f"В папке '{VIDEOS_DIR}' не найдено видео "
            f"с расширениями: {', '.join(sorted(VIDEO_EXTENSIONS))}"
        )

    print(f"Найдено видео: {len(video_files)}")
    for i, path in enumerate(video_files, 1):
        print(f"  {i}. {path.name}")

    # Сначала размечаем ВСЕ ролики. Обработка не начинается,
    # пока пользователь не выберет ROI и препятствие для каждого.
    annotations = []

    for i, video_path in enumerate(video_files, 1):
        print(f"\nРазметка видео {i}/{len(video_files)}: {video_path.name}")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Не удалось открыть видео: {video_path}")

        ret, first_frame = cap.read()
        cap.release()

        if not ret:
            raise RuntimeError(f"Не удалось прочитать первый кадр: {video_path}")

        roi = select_rectangle(
            first_frame,
            f"[{i}/{len(video_files)}] SELECT MOVEMENT CORRIDOR"
        )

        obstacle = select_rectangle(
            first_frame,
            f"[{i}/{len(video_files)}] SELECT OCCLUSION ZONE"
        )

        annotations.append({
            "video_path": video_path,
            "roi": roi,
            "obstacle": obstacle
        })

    print("\nРазметка всех видео завершена.")
    print("Начинаю обработку...\n")

    output_root.mkdir(parents=True, exist_ok=True)

    for i, item in enumerate(annotations, 1):
        video_path = item["video_path"]

        # У каждого исходного видео своя папка:
        # results/<имя_видео>/trajectory.csv
        # results/<имя_видео>/experiment.mp4
        video_output_dir = output_root / video_path.stem

        print(f"\nОбработка {i}/{len(annotations)}")

        completed = process_video(
            video_path,
            item["roi"],
            item["obstacle"],
            video_output_dir
        )

        if not completed:
            print("\nОбработка остановлена пользователем клавишей q.")
            break

    print("\n========== BATCH FINISHED ==========")
    print("Результаты находятся в:", output_root.resolve())


if __name__ == "__main__":
    main()
