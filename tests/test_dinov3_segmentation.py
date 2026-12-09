"""DINOv3 segmentation with a local Transformers backbone, no gated downloads."""

import numpy as np
import pytest
import torch

from models.builtin_models import build_builtin_model

MODEL = "dinov3_vitb16_seg"


@pytest.fixture
def small_backbone(monkeypatch):
    pytest.importorskip("transformers.models.dinov3_vit.modeling_dinov3_vit")
    from models import dinov3_segmentation as adapter
    config = adapter.DINOv3ViTConfig

    def small_config(**params):
        params.update(hidden_size=32, intermediate_size=64, num_attention_heads=4)
        return config(**params)

    monkeypatch.setattr(adapter, "DINOv3ViTConfig", small_config)


def test_local_weights_keep_hf_patch_features_and_strict_loading(tmp_path, small_backbone):
    from safetensors.torch import save_file
    from transformers.models.dinov3_vit.modeling_dinov3_vit import DINOv3ViTModel

    torch.manual_seed(12)
    model = build_builtin_model(MODEL, 2, 3).eval()
    net = DINOv3ViTModel(model.backbone.net.config).eval()
    file = tmp_path / "model.safetensors"
    save_file(net.state_dict(), file)
    gray = build_builtin_model(MODEL, 2, 1, backbone_weights=file).eval()
    image = torch.randn(2, 1, 80, 96)
    with torch.no_grad():
        hidden = net(image.expand(-1, 3, -1, -1), output_hidden_states=True)
        cls, spatial, grid, features = gray.backbone(image, layers=model.LAYERS)
        assert grid == (5, 6) and len(features) == 4
        torch.testing.assert_close(cls, hidden.last_hidden_state[:, 0], atol=2e-5, rtol=2e-5)
        for i, feature in zip(model.LAYERS, features):
            expected = net.norm(hidden.hidden_states[i + 1])[:, 5:]
            torch.testing.assert_close(feature, expected, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(spatial, features[-1])
        assert gray(image[:, :, :65, :79]).shape == (2, 2, 65, 79)
    save_file({"other": torch.zeros(1)}, file)
    with pytest.raises(ValueError, match="구조가 일치하지 않습니다"):
        build_builtin_model(MODEL, 2, 1, backbone_weights=file)
    with pytest.raises(ValueError, match="model.safetensors"):
        build_builtin_model(MODEL, 2, 1, pretrained=True)


def test_export_dynamic_batch_and_rectangular_patches(tmp_path, small_backbone):
    import onnxruntime as ort
    from export.export_onnx import export_to_onnx

    model = build_builtin_model(MODEL, 3, 3).eval()
    assert model.global_attention and model.backbone_lr_scale == .1
    image = torch.randn(2, 3, 51, 75)
    onnx = tmp_path / "model.onnx"
    export_to_onnx(model, image[:1], onnx, task="segment", dynamic_batch=True)
    session = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        for batch in (image[:1], image):
            np.testing.assert_allclose(session.run(None, {"input_image": batch.numpy()})[0],
                                       model(batch).numpy(), atol=1e-4, rtol=1e-4)


def test_meta_pth_restores_all_parameters_and_enforces_structure(tmp_path, small_backbone):
    from models.dinov3_segmentation import DinoV3Backbone

    net = DinoV3Backbone(3).net.eval()
    state = {
        "cls_token": net.embeddings.cls_token,
        "mask_token": net.embeddings.mask_token.squeeze(1),
        "storage_tokens": net.embeddings.register_tokens,
        "rope_embed.periods": net.rope_embeddings.inv_freq.reciprocal(),
    }
    for name, module in (("patch_embed.proj", net.embeddings.patch_embeddings), ("norm", net.norm)):
        state.update({name + "." + key: val for key, val in module.state_dict().items()})
    for index, block in enumerate(net.layer):
        prefix = f"blocks.{index}."
        for name, module in (("attn.proj", block.attention.o_proj), ("norm1", block.norm1),
                             ("norm2", block.norm2), ("mlp.fc1", block.mlp.up_proj), ("mlp.fc2", block.mlp.down_proj)):
            state.update({prefix + name + "." + key: val for key, val in module.state_dict().items()})
        state[prefix + "ls1.gamma"] = block.layer_scale1.lambda1
        state[prefix + "ls2.gamma"] = block.layer_scale2.lambda1
        q, k, v = block.attention.q_proj, block.attention.k_proj, block.attention.v_proj
        state[prefix + "attn.qkv.weight"] = torch.cat([q.weight, k.weight, v.weight])
        with torch.no_grad():
            q.bias.normal_()
            v.bias.normal_()
        state[prefix + "attn.qkv.bias"] = torch.cat([q.bias, torch.full_like(q.bias, 9), v.bias])
        width = q.out_features
        state[prefix + "attn.qkv.bias_mask"] = torch.cat([torch.ones(width), torch.zeros(width), torch.ones(width)])
    path = tmp_path / "공식 백본.pth"
    torch.save(state, path)
    loaded = build_builtin_model(MODEL, 2, 3, backbone_weights=path).backbone.net
    for name, tensor in net.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], tensor, rtol=0, atol=0)

    state.pop("storage_tokens")
    torch.save(state, path)
    with pytest.raises(ValueError, match="storage_tokens"):
        build_builtin_model(MODEL, 2, 3, backbone_weights=path)
