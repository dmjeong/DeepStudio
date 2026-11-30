"""Select classification QDQ candidates by image-level distributions on the deployment path."""
from pathlib import Path

import numpy as np


def folder_label(path, root, class_names):
    folders = Path(path).relative_to(root).parts[:-1]
    matches = [i for i, name in enumerate(class_names) if name in folders]
    return matches[0] if len(matches) == 1 else None


def conservative_policies(scores):
    # A single outlier can put almost the entire network in the lowest K-means
    # group. Try smaller nested sets if no clustering candidate keeps the decisions.
    ranked = sorted(scores, key=lambda row: (row["balanced_jsd"], row["node"]))
    for count in dict.fromkeys((max(1, len(ranked)//2), max(1, len(ranked)//4), 1)):
        yield {"name": f"low_jsd_{count}", "nodes": sorted(row["node"] for row in ranked[:count])}


class Ranking:
    def __init__(self, cfg, paths, root, source, progress):
        self.cfg = cfg
        self.paths = paths
        self.progress = progress
        self.labels = {}
        for i, path in enumerate(paths):
            label = folder_label(path, root, cfg.get("class_names", []))
            if label is not None:
                self.labels[i] = label
        self.label_source = f"클래스 폴더 정답 {len(self.labels)}/{len(paths)}장" if self.labels else "FP32 예측"
        self.reference = self._predict(source)
        self.reference_metrics = self._metrics(self.reference)

    def _predict(self, model_path):
        from precision_benchmark import _Runner
        runner = _Runner(model_path, {**self.cfg, "model_path": model_path.name}, 2, "onnxruntime")
        result = []
        for i, path in enumerate(self.paths, 1):
            self.progress(f"분류 민감도 · 이미지 {i}/{len(self.paths)} · {path.name}")
            result.append(runner.predict(path)[1])
        return np.stack(result)

    def sensitivity(self, path):
        a, b = self.reference, self._predict(path)
        middle = (a+b) * .5
        tiny = np.finfo(np.float64).tiny
        log_m = np.log(np.maximum(middle, tiny))
        jsd = .5 * (a*(np.log(np.maximum(a, tiny))-log_m) + b*(np.log(np.maximum(b, tiny))-log_m)).sum(axis=1)
        groups = a.argmax(axis=1)
        for i, label in self.labels.items():
            groups[i] = label
        return float(np.mean([jsd[groups == group].mean() for group in np.unique(groups)]))

    def _metrics(self, probabilities):
        predicted = probabilities.argmax(1)
        return {"top1_changes": int(np.count_nonzero(predicted != self.reference.argmax(1))),
                "probability_error": float(np.max(np.abs(probabilities-self.reference))),
                "label_count": len(self.labels),
                "accuracy": (sum(int(predicted[i] == label) for i, label in self.labels.items()) / len(self.labels)
                             if self.labels else None)}

    def metrics(self, path):
        return self._metrics(self._predict(path))

    def assess(self, result, all_int8):
        from classification_export_validation import PROBABILITY_ATOL
        issues = []
        if result["top1_changes"]:
            issues.append(f"FP32 대비 판정 변경 {result['top1_changes']}장")
        if result["probability_error"] > PROBABILITY_ATOL:
            issues.append(f"FP32 대비 최대 확률 차이 {result['probability_error']*100:.3f}%p")
        if self.labels and result["accuracy"] < all_int8["accuracy"]:
            issues.append("INT8 대비 정답 정확도 하락")
        return issues, (result["top1_changes"], -(result["accuracy"] or 0), result["probability_error"])
