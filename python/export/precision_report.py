"""Write a standalone Korean report of measured CPU timings and operator profiles."""
from collections import Counter
from datetime import datetime
from html import escape
from pathlib import Path
import platform
import subprocess
from tempfile import NamedTemporaryFile


ENGINES = {"onnxruntime": "ONNX Runtime", "openvino": "OpenVINO"}


def _cpu_name():
    try:
        if platform.system() == "Windows":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        if platform.system() == "Darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                           text=True, timeout=2).strip()
        if platform.system() == "Linux":
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.partition(":")[2].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or platform.machine()


def _label(row):
    threads = row.get("threads")
    suffix = "자동" if threads == 0 else str(threads)
    name = f"{ENGINES.get(row['backend'], row['backend'])} {row['precision']}"
    return name if threads is None else f"{name} · 스레드 {suffix}"


def _ms(row, key):
    value = row.get(key)
    return "—" if value is None else f"{value:.2f}"


def _family(op):
    name = op.partition(" (")[0].lower()
    if name.startswith("convert") or name in {"quantizelinear", "dequantizelinear", "cast", "fakequantize"}:
        return "정밀도 변환"
    if "conv" in name:
        return "합성곱"
    if "matmul" in name or "gemm" in name or name == "fullyconnected":
        return "행렬곱"
    if name in {"transpose", "reorder"}:
        return "데이터 배치 변환"
    if name in {"resize", "interpolate", "upsample"}:
        return "크기 변환"
    return op.partition(" (")[0]


def _operator_groups(row):
    groups = Counter()
    for name, ms in row["operator_ms"].items():
        groups[_family(name)] += ms
    return groups


def _explain(base, row):
    old, new = base["p50_ms"], row["p50_ms"]
    if old <= 0 or new <= 0:
        return "측정 시간이 0이어서 속도 배수를 계산할 수 없습니다."
    delta = new - old
    direction = "감소" if delta < 0 else "증가" if delta > 0 else "변화 없음"
    parts = [f"전체 {old:.2f} → {new:.2f} ms ({abs(delta) / old:.1%} {direction}, 속도 {old/new:.2f}배).",
             f"모델 {_ms(base, 'model_p50_ms')} → {_ms(row, 'model_p50_ms')} ms."]
    if all("outside_model_p50_ms" in r for r in (base, row)):
        parts.append(f"모델 외 처리 {_ms(base, 'outside_model_p50_ms')} → {_ms(row, 'outside_model_p50_ms')} ms.")
    if base["backend"] == row["backend"] and base.get("operator_ms") and row.get("operator_ms"):
        a, b = _operator_groups(base), _operator_groups(row)
        changes = sorted(a.keys() | b.keys(), key=lambda k: (-abs(b[k]-a[k]), k))
        observed = []
        for op in changes[:2]:
            if abs(b[op] - a[op]) < .005:
                continue
            before = max((n for n in base["operator_ms"] if _family(n) == op),
                         key=base["operator_ms"].get, default="기록 없음")
            after = max((n for n in row["operator_ms"] if _family(n) == op),
                        key=row["operator_ms"].get, default="기록 없음")
            evidence = f"{op} {a[op]:.2f} → {b[op]:.2f} ms"
            if before != after:
                evidence += f" (시간 비중이 가장 큰 연산 {before} → {after})"
            observed.append(evidence)
        if observed:
            parts.append("대표 입력에서 시간 차이가 컸던 연산은 " + ", ".join(observed) + ".")
    elif base.get("operator_ms") and row.get("operator_ms"):
        dominant = []
        for result in (base, row):
            times = result["operator_ms"]
            name = max(times, key=times.get)
            dominant.append(f"{ENGINES[result['backend']]}의 {name} ({times[name]:.2f} ms)")
        parts.append("대표 입력에서 각 실행기가 가장 오래 수행한 연산은 " + ", ".join(dominant) + ".")
    return " ".join(parts)


def _cell(text):
    return f"<td>{escape(str(text))}</td>"


def render_report(source, rows, options, state, created, cpu):
    successful = {(r["backend"], r["precision"], r["threads"]): r for r in rows if r["status"] == "완료"}
    reference_engine = "onnxruntime" if "onnxruntime" in options["backends"] else "openvino"
    parts = ['''<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>CPU 정밀도 비교 보고서</title>
<style>body{font:16px/1.6 system-ui,sans-serif;color:#222;max-width:78rem;margin:2rem auto;padding:0 1rem}
h1,h2{line-height:1.3}table{border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{text-align:left;vertical-align:top;padding:.4rem .7rem;border-bottom:1px solid #ccc}
section{overflow-x:auto}li{margin-bottom:.5rem}p{overflow-wrap:anywhere}small{color:#444}</style><body>
<h1>CPU 실행기·정밀도 비교 보고서</h1>''']
    meta = [source.name, state, created.strftime("%Y-%m-%d %H:%M:%S %z"), cpu, platform.platform()]
    if successful:
        first = next(iter(successful.values()))
        meta += [first.get("architecture"), first.get("task")]
        if first.get("input_shape"):
            meta.append("입력 " + "×".join(map(str, first["input_shape"])))
    parts.append("<p>" + " · ".join(escape(str(x)) for x in meta if x) + "</p>")
    images = next((r["image_count"] for r in rows if "image_count" in r), None)
    conditions = f"시험 이미지 폴더 {options['image_dir']} · 최대 {options['image_count']}장"
    if images is not None:
        conditions += f" · 실제 {images}장"
    conditions += f" · 워밍업 {options['warmup']}회 · 이미지당 반복 {options['repeats']}회"
    parts.append(f"<p>{escape(conditions)}</p>")
    if len(successful) > 1:
        fastest = min(successful.values(), key=lambda r: r["p50_ms"])
        parts.append(f"<p><b>측정한 전체 p50 최솟값</b> · {escape(_label(fastest))} · "
                     f"{fastest['p50_ms']:.2f} ms (p95 {_ms(fastest, 'p95_ms')} ms)</p>")
    parts.append("<h2>측정 결과</h2><section><table><thead><tr>")
    is_cls = any(r.get("task") == "classify" for r in rows)
    columns = ("실행 조건", "전체 p50 (ms)", "전체 p95 (ms)", "모델 p50 (ms)", "모델 p95 (ms)",
               "모델 외 p50 (ms)", "측정 횟수", "FP32 출력 비교", "정답 정확도" if is_cls else "정답 전경 mIoU", "상태")
    parts.append("".join(f"<th>{c}</th>" for c in columns) + "</tr></thead><tbody>")
    for r in rows:
        metric = r.get("accuracy" if is_cls else "foreground_miou")
        vals = [_label(r), *(_ms(r,k) for k in ("p50_ms","p95_ms","model_p50_ms","model_p95_ms","outside_model_p50_ms")),
                r.get("samples","—"), r.get("comparison","—"),
                "—" if metric is None else f"{metric:.2%}", r["status"]]
        parts.append("<tr>" + "".join(_cell(v) for v in vals) + "</tr>")
    parts.append("</tbody></table></section><p>p50은 중앙값이며 p95는 측정값의 95%가 그 이내에 들어오는 시간입니다. 전체 시간에는 이미지 읽기부터 판정까지 포함됩니다. "
                 "모델 외 시간은 매 측정에서 모델 호출 시간을 뺀 뒤 구한 중앙값입니다. "
                 f"출력 비교 기준은 동일 스레드의 {ENGINES[reference_engine]} FP32입니다.</p><h2>속도 차이</h2>")
    comparisons = []
    for (engine, precision, threads), row in successful.items():
        refs = []
        if precision != "FP32":
            refs.append((engine, "FP32", threads))
        if engine == "openvino":
            refs.append(("onnxruntime", precision, threads))
        manual = [t for e,p,t in successful if e == engine and p == precision and t and t > 0]
        if threads and manual and threads != min(manual):
            refs.append((engine, precision, min(manual)))
        for key in refs:
            if key in successful:
                base = successful[key]
                comparisons.append(f"<li><b>{escape(_label(base))} → {escape(_label(row))}</b><br>"
                                   + escape(_explain(base, row)) + "</li>")
    parts.append("<ul>" + "".join(comparisons) + "</ul>" if comparisons else
                 "<p>같은 조건으로 비교할 완료 결과가 부족합니다.</p>")
    parts.append("<h2>연산별 측정과 판정</h2><p>별도 세션에서 첫 시험 이미지의 첫 모델 입력을 한 번 예열한 뒤 "
                 "한 번 측정했습니다. 패치 모델은 첫 패치, SAM2는 인코더와 디코더 각각 한 번입니다. "
                 "ONNX Runtime은 최적화된 연산 이름을, OpenVINO는 연산과 구현 이름을 표시합니다. "
                 "융합과 병렬 실행에 따라 연산 시간의 합계와 전체 시간이 다를 수 있습니다.</p>")
    reported_candidates = set()
    for r in rows:
        parts.append(f"<h3>{escape(_label(r))}</h3><p>{escape(str(r.get('detail','')))}</p>")
        if r.get("model_file"):
            parts.append(f"<p>측정 모델 · {escape(r['model_file'])}</p>")
        calibration = r.get("calibration", {})
        if calibration.get("calibration_tiles") is not None:
            parts.append("<p>보정 · 이미지 " + escape(str(calibration.get("calibration_images"))) +
                         "장 · 입력 " + escape(str(calibration["calibration_tiles"])) + "개</p>")
        for key in ("ramp_selection", "ramp_comparison"):
            if r.get(key):
                parts.append(f"<p>{escape(r[key])}</p>")
        selection = r.get("ramp_candidates")
        if selection and r.get("model_file") not in reported_candidates:
            blocks = [c for c in selection["candidates"] if c.get("cpu_block")]
            if blocks:
                parts.append("<details><summary>연속 INT8 구간과 ORT CPU 검증 입력 시간</summary>"
                             "<p>같은 검증 입력 하나로 워밍업 후 5회 측정한 모델 실행 중앙값입니다.</p>"
                             "<table><tr><th>후보</th><th>이어진 연산</th><th>Q / DQ</th><th>검증 입력</th></tr>")
                for candidate in blocks:
                    block = candidate["cpu_block"]
                    label = candidate["policy"] + (" (선택)" if candidate["policy"] == selection["selected"] else "")
                    cells = (label, " → ".join(candidate["nodes"]), f"{block['quantize_ops']} / {block['dequantize_ops']}",
                             f"{block['probe_median_ms']:.2f} ms")
                    parts.append("<tr>" + "".join(_cell(cell) for cell in cells) + "</tr>")
                parts.append("</table></details>")
        if r.get("task") == "classify" and selection and r.get("model_file") not in reported_candidates:
            reported_candidates.add(r.get("model_file"))
            parts.append("<details><summary>분류 후보별 판정과 확률 차이</summary>"
                         "<p>민감도 이미지에서 FP32와 같은 판정, 최대 확률 차이 0.1%p 이내, "
                         "정답이 있으면 INT8 이상의 정확도를 확인합니다. 시험 결과는 위의 측정 표에 표시합니다.</p>"
                         "<table><tr><th>설정</th>"
                         "<th>FP32 대비 Top-1 변경</th><th>최대 확률 차이</th><th>정답 정확도</th></tr>")
            candidates = [("FP32", selection["fp32"]), ("INT8", selection["all_int8"])]
            for item in selection["candidates"]:
                label = item["policy"] + (" (선택)" if selection["selected"] == item["policy"] else "")
                candidates.append((label, item["metrics"]))
            for label, m in candidates:
                accuracy = "—" if m["accuracy"] is None else f"{m['accuracy']:.2%} ({m['label_count']}장)"
                cells = (label, m["top1_changes"], f"{100*m['probability_error']:.3f}%p", accuracy)
                parts.append("<tr>" + "".join(_cell(cell) for cell in cells) + "</tr>")
            parts.append("</table></details>")
        if selection and r.get("model_file") not in reported_candidates:
            reported_candidates.add(r.get("model_file"))
            parts.append("<details><summary>민감도 타일에서 후보별 IoU·재현율 보기</summary>"
                         "<p>ONNX Runtime 2스레드에서 각 후보를 실제 실행했습니다. 결함 클래스별 IoU·재현율은 "
                         "FP32 대비 1%p 이내 하락, INT8 대비 유지가 기준입니다. 정상 타일 오검 픽셀 증가도 경고합니다.</p>"
                         "<table><tr><th>설정</th><th>전경 평균 IoU</th><th>클래스별 IoU / 재현율</th></tr>")
            candidates = [("FP32", selection["fp32"]), ("INT8", selection["all_int8"])]
            for candidate in selection["candidates"]:
                label = candidate["policy"] + (" (선택)" if candidate["policy"] == selection["selected"] else "")
                candidates.append((label, candidate["metrics"]))
            names = r.get("class_names", [])
            for label, metrics in candidates:
                classes = []
                for c in metrics["per_class"][1:]:
                    i = c["class_id"]
                    name = names[i] if i < len(names) else str(i)
                    value = f"{c['iou']:.2%} / {c['recall']:.2%}" if c["support"] else "표본 없음"
                    classes.append(f"{name} {value}")
                mean = metrics["foreground_mean_iou"]
                cells = (label, "—" if mean is None else f"{mean:.2%}", " · ".join(classes))
                parts.append("<tr>" + "".join(_cell(cell) for cell in cells) + "</tr>")
            parts.append("</table></details>")
        if r.get("quantized_ops"):
            selected, eligible = r["quantized_ops"]
            parts.append(f"<p>배포 설정에 기록된 양자화 대상 {eligible}개 중 {selected}개를 INT8로 선택했습니다.</p>")
        if r.get("task") == "classify":
            parts.append(f"<p>클래스 폴더에서 확인한 시험 정답 {r.get('label_count', 0)}장</p>")
        if r.get("gt_images"):
            ious = " · ".join(f"{k} {v:.2%}" for k,v in r["class_iou"].items())
            parts.append(f"<p>시험 정답 {r['gt_images']}장 · {escape(ious)}</p>")
        if r.get("operator_ms"):
            ops = sorted(r["operator_ms"].items(), key=lambda pair: -pair[1])
            parts.append("<p>" + " · ".join(f"{escape(k)} {v:.2f} ms" for k,v in ops) + "</p>")
        elif r["status"] == "완료":
            parts.append("<p>연산별 시간 미확인. " + escape(r.get("profile_error","")) + "</p>")
    return "\n".join(parts) + "</body></html>"


def save_report(source, rows, options, state):
    source = Path(source).absolute()
    source.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now().astimezone()
    html = render_report(source, rows, options, state, now, _cpu_name())
    prefix = f"{source.stem[:40]}_cpu_precision_{now:%Y%m%d_%H%M%S}_"
    f = NamedTemporaryFile(mode="w", encoding="utf-8", prefix=prefix, suffix=".tmp",
                           dir=source.parent, delete=False)
    partial = Path(f.name)
    try:
        with f:
            f.write(html)
        target = partial.with_suffix(".html")
        partial.replace(target)
        return target
    finally:
        partial.unlink(missing_ok=True)
