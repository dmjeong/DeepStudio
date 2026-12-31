"""A deterministic saved-result fixture for Windows UI tests. No model predictions."""
import hashlib
from pathlib import Path
import sys


def write_review_fixture(root: Path, repo: Path):
    import numpy as np
    from PIL import Image, ImageDraw
    sys.path[:0] = [str(repo / "gui"), str(repo / "python"), str(repo)]
    from core.segment_defects import analyze_segmentation
    from core.spatial_preview import segmentation_preview
    from webapp.storage import write_json

    key = "c" * 32
    results = root / key / "results"
    results.mkdir(parents=True)
    names = ["background", "crack", "FM", "chip"]
    paths = []
    for index, edge in enumerate((2048, 1024, 1024)):
        label = Image.new("L", (edge, edge))
        draw = ImageDraw.Draw(label)
        if index == 0:
            draw.line([(402, 282), (478, 355), (460, 388), (602, 484), (574, 522), (720, 631)], 1, width=22)
            draw.line([(1140, 1820), (1210, 1643), (1356, 1555)], 1, width=23)
            draw.ellipse((1400, 650, 1493, 721), fill=2)
            draw.polygon([(240, 1240), (342, 1324), (295, 1410), (240, 1430)], fill=3)
        elif index == 1:
            draw.ellipse((385, 630, 438, 673), 2)
        labels = np.asarray(label)
        base = Image.new("L", (edge, edge), 42)
        draw = ImageDraw.Draw(base)
        u = edge // 64
        for x in range(10, 54, 3):
            for y in (5, 55):
                draw.rectangle((x*u, y*u, (x+1)*u, (y+4)*u), 133)
                draw.rectangle((y*u, x*u, (y+4)*u, (x+1)*u), 133)
        draw.rounded_rectangle((7*u, 7*u, 57*u, 57*u), u, fill=94, outline=148, width=8)
        draw.rounded_rectangle((12*u, 12*u, 52*u, 52*u), u, fill=84, outline=66, width=8)
        draw.ellipse((9*u, 49*u, 11*u, 51*u), fill=49)
        pixels = np.asarray(base) + np.random.default_rng(371 + index).integers(0, 20, (edge, edge), dtype=np.uint8)
        rgb = np.stack((pixels - 12, pixels, pixels + 11), axis=-1)
        rgb[labels == 1] = (19, 26, 38)
        rgb[labels == 2] = (201, 155, 117)
        rgb[labels == 3] = (34, 43, 54)
        path = root / f"synthetic_{index+1:02d}.bmp"
        Image.fromarray(rgb).save(path)
        paths.append({"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        probabilities = np.zeros((4, edge, edge), dtype=np.float32)
        for c, score in enumerate((1., .978, .933, .861)):
            probabilities[c, labels == c] = score
        probabilities[1, edge//2:] *= .91
        details = analyze_segmentation(labels, probabilities, class_names=names)
        del probabilities
        preview, _ = segmentation_preview(labels, rgb, len(names), class_names=names, details_out=details)
        details["class_names"] = names
        details["segmentation_evaluation"] = {"crop_box": [0, 0, edge, edge], "class_names": names}
        write_json(results / f"{index}.json", {"index": index, "image_path": str(path), "filename": path.name,
                   "status": "ok", "task": "segment", "details": details})
        np.savez(results / f"{index}.npz", original=rgb, preview=preview, ground_truth=labels, labels=labels)
    write_json(results.parent / "input_manifest.json", {"weights": "합성 결과 · UI 검증", "images": paths})
    write_json(results.parent / "job.json", {"id": key, "kind": "infer", "status": "completed"})
