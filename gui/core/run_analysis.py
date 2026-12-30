"""Compare only observations and settings recorded in the selected project runs."""
import json
import math
from numbers import Real

from core.best_metrics import best_epoch_metrics, detection_evaluation_text, metric_label, saved_detection_evaluation


def _number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def epoch_series(run):
    """Map each metric to its real epoch coordinates. Missing observations remain gaps."""
    history = dict(run.metrics_history or {})
    epochs = history.pop("epoch", None)
    if epochs is None:
        if run.config_snapshot.get("training", {}).get("training_mode") == "upstream_resume":
            return {}  # Older upstream runs did not record the resume offset.
        count = max((len(v) for v in history.values()), default=len(run.lr_history))
        epochs = range(1, count + 1)
    # Older files sometimes compacted missing LR observations. Their position is unknown.
    if run.lr_history and len(run.lr_history) == len(epochs) and not {"lr", "learning_rate"}.intersection(history):
        history["learning_rate"] = run.lr_history
    result = {}
    for key, values in history.items():
        points = {e: (v if _number(v) else None) for e, v in zip(epochs, values)
                  if type(e) is int and e > 0}
        if any(v is not None for v in points.values()):
            result[key] = points
    return result


def run_settings(run):
    snapshot = run.config_snapshot or {}
    saved = snapshot.get("best_selection", {}).get("hyperparameters") or {}
    settings = {}

    def flatten(prefix, values):
        for key, value in values.items():
            name = f"{prefix}.{key}" if prefix else key
            if isinstance(value, dict):
                flatten(name, value)
            else:
                settings[name] = value

    for section in ("training", "model", "data"):
        flatten(section, {**snapshot.get(section, {}), **saved.get(section, {})})
    for section in ("experiment", "runtime"):
        flatten(section, snapshot.get(section) or {})
    for key in ("effective", "applied"):
        flatten(key, saved.get(key, {}))
    for key in ("model_id", "engine"):
        if snapshot.get(key):
            settings.setdefault("effective." + key, snapshot[key])
    return settings


def best_results(run, task):
    if run.best_epoch < 1:
        return {}
    # Tuple keys keep a class literally named "total" distinct from aggregate metrics.
    result = {("", key): v for key, v in best_epoch_metrics(run, task).items()}
    for row in (run.eval_results or {}).get("per_class") or []:
        name = row.get("name")
        if not name:
            continue
        for key in ("iou", "dice", "precision", "recall", "f1", "ap_50", "ap_50_95",
                    "tp", "fp", "fn", "support", "predicted_pixels"):
            if key in row:
                value = row[key]
                result[name, key] = value if _number(value) else None
    return result


def history_summary(run, series):
    best = f"Best {run.best_epoch}에폭" if run.best_epoch > 0 else "Best 미기록"
    loss = [(e, v) for e, v in sorted(series.get("val_loss", {}).items()) if v is not None]
    status = {"completed": "완료", "cancelled": "중지", "failed": "실패", "running": "진행 중",
              "unclosed": "종료 미확인"}.get(run.status, run.status)
    text = f"{status} · {best}"
    if not loss:
        return text
    epoch, minimum = min(loss, key=lambda p: p[1])
    last, final = loss[-1]
    text += f" · 검증 손실 최저 {minimum:.5g} ({epoch}에폭), 마지막 {final:.5g} ({last}에폭)"
    train = series.get("train_loss", {})
    if (last > epoch and final > minimum and train.get(last) is not None and
            train.get(epoch) is not None and train[last] < train[epoch]):
        text += " · 이 두 에폭 사이에 학습 손실은 감소하고 검증 손실은 증가했습니다."
    return text


def evaluation_scope(run, task):
    data = run_settings(run)
    names = data.get("data.class_names") or []
    path = data.get("data.val_dir") or data.get("data.root") or ""
    scope = f"검증 경로 {path}" if data.get("data.val_dir") else (
        f"데이터 루트 {path} · 검증 분할 {data.get('data.val_split', '미기록')}" if path else "검증 경로 미기록")
    if names:
        scope += " · 클래스 " + ", ".join(map(str, names))
    if task == "detect":
        scope += " · " + detection_evaluation_text(saved_detection_evaluation(run))
    return scope


def value_text(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.7g}" if math.isfinite(value) else "—"
    if isinstance(value, (list, dict, bool)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def result_label(key, task):
    name, metric = key
    if name and task == "segment" and metric in ("support", "predicted_pixels"):
        label = "정답 픽셀" if metric == "support" else "예측 픽셀"
    else:
        label = metric_label(metric, task)
    return f"{name} / {label}" if name else label


def recorded_series(run, directory=None):
    series = epoch_series(run)
    if directory is not None:
        from core.training_journal import recorded_classes
        epochs = set(run.metrics_history.get("epoch", [])) or {e for points in series.values() for e in points}
        series.update(recorded_classes(directory, epochs))
    return series


def export_epoch_csv(path, runs, archive_paths=None):
    """Write one wide metric row per epoch, with run identity on every row."""
    import csv
    from core.training_artifacts import _atomic_write
    from core.training_progress import run_model_name
    archives = archive_paths or {}
    histories = [recorded_series(r, archives.get((r.config_snapshot.get("job_id"), r.run_id))) for r in runs]
    keys = sorted({key for series in histories for key in series})
    settings = [run_settings(run) for run in runs]
    parameters = sorted({key for config in settings for key in config})

    def write(stream):
        writer = csv.writer(stream)
        writer.writerow(["run_id", "job_id", "started_at", "status", "task", "model", "best_epoch", "epoch",
                         *("metric." + key for key in keys), *("param." + k for k in parameters)])
        for run, series, config in zip(runs, histories, settings):
            epochs = sorted({e for points in series.values() for e in points})
            info = [run.run_id, run.config_snapshot.get("job_id", ""), run.started_at,
                    run.status, run.config_snapshot.get("task") or config.get("effective.task", ""),
                    run_model_name(run), run.best_epoch or ""]
            values = [json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                      for v in (config.get(k) for k in parameters)]
            for epoch in epochs or [None]:
                writer.writerow([*info, epoch, *(series.get(key, {}).get(epoch) for key in keys), *values])
    _atomic_write(path, write)
