"""Per-image review rows. Keep judgement, raw mask components and box geometry distinct."""

from collections import Counter
import math


def _name(details, item):
    direct = item.get("class_name") or item.get("name")
    if direct:
        return str(direct)
    names = details.get("class_names") or []
    index = item.get("class_id")
    if type(index) is int and 0 <= index < len(names):
        return str(names[index])
    return f"C{index}" if index is not None else "미지정"


def counts_label(record, rules):
    """Short batch summary without sending every component on every page."""
    if record.get("status") == "error":
        return ""
    details = record.get("details") or {}
    if record.get("task") == "segment" and "defects" in details:
        from core.segment_defects import passes, rules_of
        criteria = rules_of(details, rules)
        items = (d for d in (details["defects"] or []) if passes(d, criteria))
    elif "detections" in details:
        items = details["detections"] or []
    elif "segmentation_regions" in details:
        items = details["segmentation_regions"] or []
    else:
        return ""
    counts = Counter(_name(details, item) for item in items)
    total = sum(counts.values())
    if record.get("task") == "segment" and "defects" not in details and details.get("region_labels_truncated"):
        return f'{details.get("region_count", total)}개'
    if not total:
        return "0개"
    return f"{total}개  ·  " + "  ".join(f"{name} {count}" for name, count in counts.most_common())


def _number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def _rectangle(box, sx=1, sy=1):
    if not isinstance(box, (list, tuple)) or len(box) != 4 or any(_number(n) is None for n in box):
        return []
    a, b, c, d = box
    return [a*sx, b*sy, c*sx, b*sy, c*sx, d*sy, a*sx, d*sy]


def _box(item, width, height):
    corners = item.get("corners")
    if (isinstance(corners, list) and len(corners) == 4 and
            all(isinstance(p, list) and len(p) == 2 and all(_number(n) is not None for n in p) for p in corners)):
        return [v for x, y in corners for v in (x * width, y * height)]
    return _rectangle(item.get("bbox"), width, height)


def findings(record, kept, width, height, *, raw_mask=False, region_id=None):
    """Return outlines in original pixels. Never join two different masks by list position."""
    details = record.get("details") or {}
    task = record.get("task")
    regions = details.get("segmentation_regions") or []
    rows = []
    omitted = 0

    def add(item, score=None, area=None, outline=None):
        rows.append(dict(name=_name(details, item), score=_number(score),
                         area=_number(area), outline=outline or []))

    if region_id is not None or ("segmentation_regions" in details and "defects" not in details):
        mode = "region"
        selected = regions if region_id is None else [regions[region_id]]
        if region_id is None:
            omitted = max(0, (details.get("region_count") or 0) - len(regions))
        for item in selected:
            add(item, area=item.get("area_px"), outline=_rectangle(item.get("bbox")))
    elif task == "segment" and "defects" in details:
        mode = "raw" if raw_mask else "judged"
        selected = (details["defects"] or []) if raw_mask else kept
        for item in selected:
            box = []
            if all(_number(item.get(k)) is not None for k in ("x", "y", "w", "h")):
                x, y = item["x"], item["y"]
                box = _rectangle([x, y, x + item["w"], y + item["h"]])
            add(item, item.get("score"), item.get("area"), box)
    elif "detections" in details:
        mode = "box"
        for item in details.get("detections") or []:
            add(item, item.get("confidence", item.get("score")), outline=_box(item, width, height))
    elif task == "classify" and details.get("probabilities"):
        mode = "classes"
        for idx, score in enumerate(details["probabilities"]):
            add({"class_id": idx}, score)
    else:
        mode = "image"

    rows.sort(key=lambda row: (row["score"] if row["score"] is not None else -1,
                               row["area"] or 0), reverse=True)
    return {"mode": mode, "items": rows, "omitted": omitted}
