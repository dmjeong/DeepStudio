"""Isolated Qwen3.5 worker, called by the desktop or directly from a terminal."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import tempfile
import time
from pathlib import Path

import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vlm_review.data import DEFAULT_MODEL, REVISION, check_split, fingerprints, messages, read_rgb, samples


def dump(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def cuda_model(base, bits):
    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration

    if not torch.cuda.is_available():
        raise RuntimeError("이 VLM 실행기는 NVIDIA CUDA GPU가 필요합니다. VLM 환경 준비와 드라이버를 확인하세요.")
    if bits == 8 and torch.cuda.get_device_capability()[0:2] < (7, 5):
        raise RuntimeError("8비트 테스트는 NVIDIA Turing 이상이 필요합니다. 4비트를 선택하세요.")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    quant = BitsAndBytesConfig(load_in_4bit=bits == 4, load_in_8bit=bits == 8,
                               bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=dtype, llm_int8_skip_modules=["visual", "lm_head"])
    options = {"revision": REVISION} if base == DEFAULT_MODEL else {"local_files_only": True}
    print(f"{torch.cuda.get_device_name()} / {bits} bit / 모델 로드 중", flush=True)
    processor = AutoProcessor.from_pretrained(base, **options)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        base, dtype=dtype, quantization_config=quant, device_map={"": torch.cuda.current_device()},
        **options)
    return model, processor


def attach_lora(model):
    from peft import LoraConfig, get_peft_model
    model.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # Both full-attention and linear-attention blocks of the language model. Keep vision frozen.
    targets = r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|v_proj)|linear_attn\.(in_proj_qkv|out_proj))"
    return get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                                           target_modules=targets, bias="none"))


class Reviewer:
    def __init__(self, model, processor, classes, reference, edge):
        import torch
        self.model, self.processor = model, processor
        self.classes, self.reference, self.edge = classes, reference, edge
        self.device = next(model.parameters()).device
        messages(classes, None)  # validate the class vocabulary before tokenization
        ids = [processor.tokenizer.encode(chr(65+i), add_special_tokens=False) for i in range(len(classes))]
        if any(len(index) != 1 for index in ids) or len({i[0] for i in ids}) != len(ids):
            raise ValueError("클래스 코드가 단일 Qwen 토큰으로 구분되지 않습니다.")
        self.codes = torch.tensor([i[0] for i in ids], device=self.device)

    def inputs(self, image, explain=None):
        chat = messages(self.classes, image, self.reference)
        if explain is not None:
            chat[0]["content"][-1]["text"] = (
                f"Review the possible label '{explain}' in the last image. In one short Korean sentence "
                "describe what is visible. If the image provides insufficient evidence, say 판단 보류.")
        return self.processor.apply_chat_template(
            chat, tokenize=True, add_generation_prompt=True, enable_thinking=False,
            processor_kwargs={"images_kwargs": {"size": {"shortest_edge": 64*64, "longest_edge": self.edge**2}}},
            return_dict=True, return_tensors="pt").to(self.device)

    def scores(self, image):
        # Optimize exactly the same next-token class scores as those used in testing.
        result = self.model(**self.inputs(image), use_cache=False, logits_to_keep=1)
        return result.logits[:, -1].index_select(1, self.codes).float()

    def explain(self, image, name):
        batch = self.inputs(image, explain=name)
        tokens = self.model.generate(**batch, max_new_tokens=64, do_sample=False)
        return self.processor.tokenizer.decode(tokens[0, batch["input_ids"].shape[1]:],
                                               skip_special_tokens=True).strip()


def evaluate(engine, rows, *, progress=False):
    import torch
    import torch.nn.functional as F
    engine.model.eval()
    counts = {name: [0, 0] for name in engine.classes}
    results, total_loss = [], 0.0
    with torch.inference_mode():
        for path, label in rows:
            scores = engine.scores(read_rgb(path))
            index = engine.classes.index(label)
            total_loss += F.cross_entropy(scores, engine.codes.new_tensor([index])).item()
            predicted = engine.classes[scores.argmax(1).item()]
            counts[label][0] += int(predicted == label)
            counts[label][1] += 1
            results.append((str(path), label, predicted))
            if progress and (len(results) == 1 or len(results) % 10 == 0):
                print(f"평가 {len(results)}/{len(rows)}장", flush=True)
    recall = {k: (a/b if b else None) for k, (a, b) in counts.items()}
    supported = [v for v in recall.values() if v is not None]
    return {"count": len(rows), "accuracy": sum(a for a, _ in counts.values()) / len(rows),
            "macro_recall": sum(supported)/len(supported), "class_recall": recall,
            "support": {k: b for k, (_, b) in counts.items()}, "loss": total_loss/len(rows)}, results


def train(args, load_model=cuda_model):
    import torch
    import torch.nn.functional as F
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    training = samples(args.data, "train")
    validation = samples(args.data, "val")
    classes = sorted({name for _, name in training})
    messages(classes, None)
    used = fingerprints(training)
    val_seen = check_split(validation, classes, used)
    used.update(val_seen)
    if args.reference:
        ref_digest = fingerprints([(args.reference, "")])
        if ref_digest.keys() & val_seen.keys():
            raise ValueError("정상 기준 이미지는 검증 이미지와 분리해 주세요.")
        used.update(ref_digest)
    randomizer = random.Random(args.seed)
    torch.manual_seed(args.seed)
    base, processor = load_model(args.base, 4)
    model = attach_lora(base)
    reference = read_rgb(args.reference) if args.reference else None
    engine = Reviewer(model, processor, classes, reference, args.edge)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    cuda = engine.device.type == "cuda"
    fp16 = cuda and not torch.cuda.is_bf16_supported(including_emulation=False)
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    scale_dtype = torch.float16 if fp16 else torch.bfloat16
    history, best_key, best_weights, best_epoch = [], None, None, None
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, args.epochs + 1):
        model.train()
        randomizer.shuffle(training)
        loss_sum = 0.0
        for start in range(0, len(training), args.accumulate):
            group = training[start:start + args.accumulate]
            optimizer.zero_grad(set_to_none=True)
            for path, label in group:
                with torch.autocast("cuda", dtype=scale_dtype, enabled=cuda):
                    scores = engine.scores(read_rgb(path))
                    loss = F.cross_entropy(scores, engine.codes.new_tensor([classes.index(label)]))
                if not torch.isfinite(loss):
                    raise RuntimeError("학습 손실이 유한한 숫자가 아닙니다.")
                scaler.scale(loss / len(group)).backward()
                loss_sum += loss.item()
            scaler.step(optimizer)
            scaler.update()
            if start == 0 or (start // args.accumulate + 1) % 10 == 0:
                print(f"Epoch {epoch} · {start+len(group)}/{len(training)}장", flush=True)
        val, _ = evaluate(engine, validation)
        if not math.isfinite(val["loss"]):
            raise RuntimeError("검증 손실이 유한한 숫자가 아닙니다.")
        history.append({"epoch": epoch, "train_loss": loss_sum / len(training), **val})
        print(f"Epoch {epoch}/{args.epochs}  train loss {history[-1]['train_loss']:.4f}  "
              f"val loss {val['loss']:.4f}  macro recall {val['macro_recall']:.1%}", flush=True)
        key = (val["macro_recall"], -val["loss"])
        if best_key is None or key > best_key:
            best_key, best_epoch = key, epoch
            best_weights = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model, save_embedding_layers=False).items()}
    set_peft_model_state_dict(model, best_weights)
    out = result_dir(args.output, "model")
    model.save_pretrained(out, save_embedding_layers=False)
    if reference is not None:
        reference.save(out / "reference.png")
    dump(out / "review.json", {"schema": 1, "model": args.base, "revision": REVISION if args.base == DEFAULT_MODEL else None,
                               "classes": classes, "edge": args.edge, "reference": reference is not None,
                               "best_epoch": best_epoch, "seen": sorted(used), "history": history,
                               "peak_allocated_gib": torch.cuda.max_memory_allocated()/2**30 if cuda else None,
                               "learning_rate": args.lr, "accumulation": args.accumulate, "seed": args.seed})
    return out


def result_dir(parent, prefix):
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}-", dir=parent))


def test_or_review(args, load_model=cuda_model):
    import torch
    from peft import PeftModel
    adapter = Path(args.adapter) if args.adapter else None
    if adapter:
        meta = json.loads((adapter / "review.json").read_text(encoding="utf-8"))
        if meta["schema"] != 1 or (meta["model"] == DEFAULT_MODEL and meta["revision"] != REVISION):
            raise ValueError("어댑터와 기본 모델 버전이 다릅니다.")
        classes, base, edge = meta["classes"], meta["model"], meta["edge"]
        reference = read_rgb(adapter / "reference.png") if meta["reference"] else None
    else:
        base, edge = args.base, args.edge
        classes = args.classes or sorted({c for _, c in samples(args.data, "train")})
        reference = read_rgb(args.reference) if args.reference else None
    messages(classes, None)
    if args.action == "test":
        rows = samples(args.data, "test")
        used = set(meta["seen"]) if adapter else set()
        if not adapter and args.reference:
            used.update(fingerprints([(args.reference, "")]))
        check_split(rows, classes, used)
    else:
        image = read_rgb(args.image, args.roi)
    model, processor = load_model(base, args.bits)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    engine = Reviewer(model, processor, classes, reference, edge)
    if args.action == "test":
        metrics, results = evaluate(engine, rows, progress=True)
        out = result_dir(args.output, "test")
        with (out/"predictions.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(["image", "expected", "predicted"])
            writer.writerows(results)
        dump(out/"metrics.json", {"model": base, "adapter": str(adapter) if adapter else None,
                                  "bits": args.bits, **metrics})
        print(f"시험 {len(rows)}장 · 정확도 {metrics['accuracy']:.1%} · 평균 재현율 {metrics['macro_recall']:.1%}", flush=True)
        for name, recall in metrics["class_recall"].items():
            count = metrics["support"][name]
            value = f"{recall:.1%}" if recall is not None else "평가 사진 없음"
            print(f"{name}: 재현율 {value} ({count}장)", flush=True)
        return out
    with torch.inference_mode():
        predicted = classes[engine.scores(image).argmax(1).item()]
        print("예측 클래스: " + predicted, flush=True)
        if args.explain:
            print("모델의 관찰 설명: " + engine.explain(image, predicted), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["train", "test", "review"])
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--base", default=DEFAULT_MODEL)
    parser.add_argument("--adapter")
    parser.add_argument("--reference")
    parser.add_argument("--image")
    parser.add_argument("--roi", nargs=4, type=int)
    parser.add_argument("--classes", nargs="+")
    parser.add_argument("--explain", action="store_true")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--accumulate", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bits", type=int, choices=[4, 8], default=8)
    parser.add_argument("--edge", type=int, choices=[256, 384, 512, 768], default=512)
    args = parser.parse_args()
    if sys.platform == "win32":
        # A frozen parent may have set its private DLL directory for children.
        import ctypes
        ctypes.windll.kernel32.SetDllDirectoryW(None)
    if args.base != DEFAULT_MODEL:
        args.base = str(Path(args.base).resolve())
    if args.action in {"train", "test"} and (not args.data or not args.output):
        parser.error("학습·테스트에는 --data, --output이 필요합니다.")
    if args.action == "review" and (not args.image or not (args.adapter or args.data or args.classes)):
        parser.error("이미지와 어댑터, 클래스 목록 또는 학습 폴더를 지정하세요.")
    if args.epochs < 1 or args.accumulate < 1 or not 0 < args.lr < 1:
        parser.error("에폭, 학습률, 누적 배치 값을 확인하세요.")
    import torch
    try:
        path = train(args) if args.action == "train" else test_or_review(args)
    except torch.OutOfMemoryError as exc:
        hint = ("학습 픽셀 예산을 384 또는 256으로 줄여 주세요." if args.action == "train" else
                "4비트 테스트를 선택하고 다른 GPU 작업을 종료해 주세요.")
        raise SystemExit("GPU 메모리가 부족합니다. " + hint + "\n" + str(exc)) from exc
    if path:
        print("RESULT " + str(path.resolve()), flush=True)


if __name__ == "__main__":
    main()
