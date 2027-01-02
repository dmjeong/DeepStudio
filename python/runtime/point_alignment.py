"""One rigid workpiece per ROI. Coordinates are in pixels from the top left image edge."""
import math

import cv2
import numpy as np


FORMAT = "deepstudio-keypoint-v1"
MIN_COUNT, MAX_COUNT = 3, 12


def read_image(path):
    # Preserve sensor orientation. The WPF editor also uses the unrotated frame.
    raw = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION) if raw.size else None
    if image is None:
        raise ValueError(f"이미지를 열 수 없습니다. {path}")
    return image


def input_tensor(image, size):
    # Float half-pixel bilinear interpolation, also implemented by the C++ loader.
    rgb = cv2.resize(image[:, :, ::-1].astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
    rgb /= 255
    rgb -= np.array([.485, .456, .406], dtype=np.float32)
    rgb /= np.array([.229, .224, .225], dtype=np.float32)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1))


def check_points(points, width, height, count):
    xy = np.asarray(points, dtype=np.float64)
    if (not MIN_COUNT <= count <= MAX_COUNT or xy.shape != (count, 2)
            or not np.isfinite(xy).all() or (xy < 0).any() or (xy > [width, height]).any()):
        raise ValueError(f"이미지 안에 P1부터 P{count}까지 순서대로 지정하세요.")
    distances = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1)
    if (distances[np.triu_indices(count, 1)] < 1).any():
        raise ValueError("서로 다른 기준점을 1픽셀 이상 떨어뜨려 지정하세요.")
    if np.linalg.svd(xy - xy.mean(0), compute_uv=False)[1] < 1.0:
        raise ValueError("기준점이 한 직선에 몰려 있습니다. 다른 모서리에도 지정하세요.")
    return xy


def contract(config):
    if config.get("format") != FORMAT or config.get("task") != "keypoint":
        raise ValueError("DeepStudio 정렬 모델이 아닙니다.")
    w, h, size = (config[k] for k in ("width", "height", "input_size"))
    if not all(type(x) is int and x > 0 for x in (w, h, size)) or size % 24 or not 144 <= size <= 960:
        raise ValueError("정렬 입력은 144~960 범위의 24 배수여야 합니다.")
    points = config["reference"]
    return check_points(points, w, h, len(points))


def _fit(a, b):
    ac, bc = a.mean(axis=0), b.mean(axis=0)
    x, y = a - ac, b - bc
    dot = float((x * y).sum())
    cross = float(x[:, 0] @ y[:, 1] - x[:, 1] @ y[:, 0])
    if math.hypot(dot, cross) < 1e-9:
        return None
    angle = math.atan2(cross, dot)
    c, s = math.cos(angle), math.sin(angle)
    rotation = np.array([[c, -s], [s, c]])
    return rotation, bc - rotation @ ac, math.degrees(angle)


def alignment(reference, measured, valid, tolerance):
    """Fit reference → measured. Maximum consensus, then least squares with fixed scale."""
    a, b = np.asarray(reference, float), np.asarray(measured, float)
    valid = np.asarray(valid, bool)
    minimum = max(3, math.ceil(len(a) * .75))
    best = None
    for i in np.flatnonzero(valid):
        for j in np.flatnonzero(valid & (np.arange(len(a)) > i)):
            fit = _fit(a[[i, j]], b[[i, j]])
            if fit is None:
                continue
            r, t, _ = fit
            d = np.linalg.norm(a @ r.T + t - b, axis=1)
            keep = valid & (d <= tolerance)
            score = (int(keep.sum()), -float(d[keep] @ d[keep]))
            if score[0] >= minimum and (best is None or score > best[0]):
                best = score, keep
    if best is None:
        return None
    keep = best[1]
    fit = _fit(a[keep], b[keep])
    if fit is None or np.linalg.svd(a[keep] - a[keep].mean(0), compute_uv=False)[1] < 1.0:
        return None
    r, t, angle = fit
    d = np.linalg.norm(a @ r.T + t - b, axis=1)
    if d[keep].max() > tolerance:
        return None
    center = a.mean(axis=0)
    delta = r @ center + t - center
    return {"dx": float(delta[0]), "dy": float(delta[1]), "angle": angle,
            "rmse": float(np.sqrt(np.mean(d[keep] ** 2))), "inliers": keep.tolist(),
            "residuals": d.tolist(), "matrix": np.column_stack([r, t]).tolist(),
            "inverse": np.column_stack([r.T, -r.T @ t]).tolist()}


def decode(output, config):
    reference = contract(config)
    y = np.asarray(output)
    if y.shape != (1, 100, 1 + len(reference) * 3) or not np.isfinite(y).all():
        raise ValueError("정렬 모델 출력 모양 또는 숫자가 올바르지 않습니다.")
    score = float(config["score"])
    tolerance = float(config["tolerance"])
    if not (0 <= score <= 1 and 0 < tolerance <= 10000):
        raise ValueError("최소 점수와 허용 오차를 확인하세요.")
    row = y[0, np.argmax(y[0, :, 0])]
    points = row[1:].reshape(-1, 3).astype(np.float64)
    valid = ((points[:, 2] >= score) & (points[:, :2] >= 0).all(axis=1)
             & (points[:, :2] <= 1).all(axis=1))
    points[:, :2] *= [config["width"], config["height"]]
    pose = alignment(reference, points[:, :2], valid, tolerance) if row[0] >= score else None
    reason = "" if pose else ("대상 점수 부족" if row[0] < score else
                              "신뢰할 수 있는 점 부족" if valid.sum() < max(3, math.ceil(.75 * len(points)))
                              else "기준 배치와 불일치")
    return {"score": float(row[0]), "points": points.tolist(), "pose": pose, "reason": reason}
