import cv2
import numpy as np
import pandas as pd

from collections import deque


# ============================================================
# SETTINGS
# ============================================================

VIDEO_PATH = "experiment.mp4"
OUTPUT_CSV = "trajectory.csv"
OUTPUT_VIDEO = "tracked_video.mp4"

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
# MAIN
# ============================================================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError("Cannot open video!")

fps = cap.get(cv2.CAP_PROP_FPS)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print("\nVideo:", width, "x", height)
print("FPS:", fps)
print("Frames:", total_frames)

ret, first_frame = cap.read()

if not ret:
    raise RuntimeError("Cannot read video!")

roi = select_rectangle(
    first_frame,
    "SELECT MOVEMENT CORRIDOR"
)

obstacle = select_rectangle(
    first_frame,
    "SELECT OCCLUSION ZONE"
)

background, noise_map = build_background(
    VIDEO_PATH,
    roi,
    total_frames
)

obstacle_mask = make_obstacle_mask(
    roi,
    obstacle
)

cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

writer = cv2.VideoWriter(
    OUTPUT_VIDEO,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

if not writer.isOpened():
    raise RuntimeError("Cannot create output video!")

history = deque(maxlen=HISTORY_SIZE)
area_history = deque(maxlen=50)

# Последняя достоверная координата в системе ROI
last_good = None

# После потери шарика у препятствия ждём его возвращения
waiting_return = False
wait_anchor = None
wait_started_frame = -1

results = []

show_mask = False
show_difference = False

cv2.namedWindow(
    "Pendulum detection",
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    "Pendulum detection",
    PREVIEW_WIDTH,
    PREVIEW_HEIGHT
)

frame_idx = 0


# ============================================================
# PROCESSING LOOP
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    mask, difference, threshold_map = get_foreground(
        frame,
        background,
        noise_map,
        roi,
        obstacle_mask
    )

    normal_candidates = detect_candidates(
        mask,
        reacquire=False
    )

    reacquire_candidates = detect_candidates(
        mask,
        reacquire=True
    )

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
        display,
        (x0, y0),
        (x0 + rw, y0 + rh),
        (255, 255, 0),
        2
    )

    cv2.rectangle(
        display,
        (ox, oy),
        (ox + ow, oy + oh),
        (0, 0, 255),
        2
    )

    cv2.putText(
        display,
        "OCCLUSION ZONE",
        (ox, max(20, oy - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 255),
        2
    )

    measured = False
    confidence = 0.0

    cx = np.nan
    cy = np.nan

    # --------------------------------------------------------
    # TRACKING / WAITING FOR THE BALL TO RETURN
    # --------------------------------------------------------

    returning = False
    candidate = None

    if waiting_return:

        # Пока шарик скрыт, обычный трекинг не запускаем.
        # Проверяем только небольшую область около последней
        # достоверной точки перед препятствием.
        confidence = 0.0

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

        # Обычный трекинг до первого кадра, в котором шарик
        # перестал обнаруживаться (обычно это начало перекрытия).
        candidate, confidence = choose_ball(
            normal_candidates,
            history,
            frame_idx,
            typical_area
        )

        if candidate is not None:
            status = "TRACKING"
            color = (0, 255, 0)
        else:
            confidence = 0.0

            if last_good is not None:
                # Запоминаем последнюю видимую точку и прекращаем
                # поиск до тех пор, пока шарик не вернётся к ней.
                waiting_return = True
                wait_anchor = last_good
                wait_started_frame = frame_idx
                status = "OCCLUDED"
            else:
                status = "SEARCHING"

            color = (0, 0, 255)

    # --------------------------------------------------------
    # UPDATE TRACKING STATE
    # --------------------------------------------------------

    if candidate is not None:

        local_x, local_y = candidate["center"]

        cx = x0 + local_x
        cy = y0 + local_y

        if returning:
            # Начинаем новый непрерывный участок траектории.
            # Старые точки не должны влиять на прогноз после паузы.
            history.clear()
            waiting_return = False
            wait_anchor = None
            wait_started_frame = -1

        history.append((
            frame_idx,
            (local_x, local_y)
        ))

        area_history.append(candidate["area"])

        last_good = (local_x, local_y)
        measured = True

    # --------------------------------------------------------
    # DRAW BALL
    # --------------------------------------------------------

    if measured:

        bx = int(cx - BALL_BOX_WIDTH / 2)
        by = int(cy - BALL_BOX_HEIGHT / 2)

        cv2.rectangle(
            display,
            (bx, by),
            (bx + BALL_BOX_WIDTH, by + BALL_BOX_HEIGHT),
            (0, 255, 0),
            2
        )

        cv2.circle(
            display,
            (int(cx), int(cy)),
            4,
            (0, 0, 255),
            -1
        )

    # --------------------------------------------------------
    # DRAW LAST GOOD POSITION
    # --------------------------------------------------------

    if last_good is not None and not measured:

        cv2.circle(
            display,
            (
                int(x0 + last_good[0]),
                int(y0 + last_good[1])
            ),
            7,
            (255, 255, 0),
            2
        )

    # --------------------------------------------------------
    # DEBUG: PREDICTED POSITION
    # --------------------------------------------------------

    pred = None if waiting_return else predict_position(history, frame_idx)

    if pred is not None:

        cv2.circle(
            display,
            (
                int(x0 + pred[0]),
                int(y0 + pred[1])
            ),
            8,
            (255, 0, 255),
            2
        )

    # --------------------------------------------------------
    # TRAJECTORY
    # --------------------------------------------------------

    if len(history) > 1:

        points = np.array([
            (
                int(p[0] + x0),
                int(p[1] + y0)
            )
            for _, p in history
        ], dtype=np.int32)

        cv2.polylines(
            display,
            [points],
            False,
            (255, 0, 0),
            2
        )

    # --------------------------------------------------------
    # TEXT
    # --------------------------------------------------------

    time_s = frame_idx / fps

    cv2.putText(
        display,
        f"Frame: {frame_idx}  Time: {time_s:.3f}s",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        display,
        status,
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2
    )

    cv2.putText(
        display,
        f"Confidence: {confidence:.3f}",
        (20, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # --------------------------------------------------------
    # SAVE DATA
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # PREVIEW
    # --------------------------------------------------------

    scale = min(
        PREVIEW_WIDTH / width,
        PREVIEW_HEIGHT / height
    )

    preview = cv2.resize(
        display,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_AREA
    )

    cv2.imshow(
        "Pendulum detection",
        preview
    )

    if show_mask:

        cv2.imshow(
            "Mask",
            cv2.resize(
                mask,
                None,
                fx=scale,
                fy=scale
            )
        )

    if show_difference:

        diff_view = np.clip(
            difference * 3,
            0,
            255
        ).astype(np.uint8)

        threshold_view = np.clip(
            threshold_map * 3,
            0,
            255
        ).astype(np.uint8)

        cv2.imshow(
            "Difference",
            cv2.resize(
                diff_view,
                None,
                fx=scale,
                fy=scale
            )
        )

        cv2.imshow(
            "Threshold",
            cv2.resize(
                threshold_view,
                None,
                fx=scale,
                fy=scale
            )
        )

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    elif key == ord('m'):

        show_mask = not show_mask

        if not show_mask:
            cv2.destroyWindow("Mask")

    elif key == ord('n'):

        show_difference = not show_difference

        if not show_difference:
            cv2.destroyWindow("Difference")
            cv2.destroyWindow("Threshold")

    frame_idx += 1

    if frame_idx % 300 == 0:
        print(f"Processed {frame_idx}/{total_frames}")


# ============================================================
# SAVE
# ============================================================

cap.release()
writer.release()

cv2.destroyAllWindows()

df = pd.DataFrame(results)

df.to_csv(
    OUTPUT_CSV,
    index=False
)

print("\n========== FINISHED ==========")

print("CSV:", OUTPUT_CSV)
print("Video:", OUTPUT_VIDEO)

print(
    "Detected:",
    int(df["measured"].sum()),
    "/",
    len(df)
)

print(
    "Detection rate:",
    round(100 * df["measured"].mean(), 2),
    "%"
)

print("\nStatus counts:")
print(df["status"].value_counts())