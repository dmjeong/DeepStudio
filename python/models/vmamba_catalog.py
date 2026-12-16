"""Torch-free IDs shared by the desktop catalog, workers and checkpoint loaders."""

# Backbone, display name, official ImageNet file and SHA-256. The hybrid is ours.
VARIANTS = {
    "vmamba_tiny": ("Tiny", "vssm1_tiny_0230s_ckpt_epoch_264.pth",
                    "d855b57224a652bc692804932f88dc3a39b9028e64be99f745a7fd6792ca672a"),
    "vmamba_small": ("Small", "vssm_small_0229_ckpt_epoch_222.pth",
                     "c540366e366d81acf69251810e7ea7268e0ca8bcb6843f3b773c1f0105bd30cb"),
    "vmamba_base": ("Base", "vssm_base_0229_ckpt_epoch_237.pth",
                    "61aec3c5a67cc351dbb8a04c0a3ff76de213e01ff387cc349f94e497ce377452"),
    "vmamba_cnn": ("CNN + VSS ×2 (Studio)", "", ""),
}
WEIGHTS = {key: (file, digest) for key, (_, file, digest) in VARIANTS.items() if file}
TASKS = {
    "classify": ("cls", 224, "분류"),
    "segment": ("seg", 448, "U-Net 분할"),
    "detect": ("detect", 448, "다중 해상도 객체 탐지"),
    "anomaly": ("anomaly", 224, "정상 이미지 재구성"),
}
MODELS = {f"{variant}_{suffix}": (variant, task)
          for task, (suffix, _, _) in TASKS.items() for variant in VARIANTS}
BUILTIN_IDS = frozenset(key for key, (_, task) in MODELS.items() if task in ("classify", "segment"))
DENSE_IDS = frozenset(MODELS) - BUILTIN_IDS
HYBRID_IDS = frozenset(key for key, (variant, _) in MODELS.items() if variant not in WEIGHTS)
