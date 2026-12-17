import json

import torch
from PIL import Image
from huggingface_hub import hf_hub_download
from torch import nn
from transformers import AutoModel

from imgutils.preprocess import parse_pillow_transforms
from imgutils.preprocess.pillow import PillowPadToSize, PillowToTensor, PillowNormalize, PillowCompose

_CATEGORY_MAPS = {
    'general': 0,
    'style': 1,
    'copyright': 3,
    'character': 4,
    'meta': 5,
    'rating': 9,
}


def _apply_rotary_enc_real(xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor):
    cos = freqs_cis.real.float()
    sin = freqs_cis.imag.float()
    shape = [1] * (xq.ndim - 2) + [xq.shape[-2], xq.shape[-1] // 2]
    cos = cos.view(*shape)
    sin = sin.view(*shape)

    def _rotate(x: torch.Tensor) -> torch.Tensor:
        pairs = x.float().reshape(*x.shape[:-1], -1, 2)
        re, im = pairs[..., 0], pairs[..., 1]
        out = torch.stack([re * cos - im * sin, re * sin + im * cos], dim=-1)
        return out.flatten(-2).type_as(x)

    return _rotate(xq), _rotate(xk)


def _patch_rope_for_onnx(model: nn.Module):
    for module in model.modules():
        if getattr(module, 'use_rope', False):
            def _apply_rope(q, k, _module=module):
                return _apply_rotary_enc_real(q, k, _module.freqs_cis)

            module._apply_rope = _apply_rope


class V1ModelWrapper(nn.Module):
    def __init__(self, model: nn.Module, onnx_safe_rope: bool = False):
        super().__init__()
        self.model = model
        if onnx_safe_rope:
            _patch_rope_for_onnx(self.model)

    def forward(self, x: torch.Tensor):
        feats = self.model.forward_feature(x)[-1]
        feats = feats.view(feats.shape[0], feats.shape[1], -1).permute(0, 2, 1)
        embedding = self.model.head_pool(feats)
        logits = self.model.head(embedding)
        prediction = torch.sigmoid(logits)
        return embedding, logits, prediction


class EndpointHandlerV1:
    def __init__(self, repo_id: str = 'pixai-labs/pixai-tagger-v1.0'):
        with open(hf_hub_download(repo_id=repo_id, repo_type='model', filename='config.json'), 'r') as f:
            config = json.load(f)

        self.device = 'cuda' if torch.cuda.is_available() else \
            ('mps' if torch.backends.mps.is_available() else 'cpu')
        self.model = AutoModel.from_pretrained(repo_id, trust_remote_code=True)
        self.model.to(self.device)
        self.model.eval()

        img_size = config['img_size']
        self.img_size = img_size
        self.transform = PillowCompose([
            PillowPadToSize((img_size, img_size), interpolation=Image.BILINEAR, background_color=(0, 0, 0)),
            PillowToTensor(),
            PillowNormalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

        self.tags = config['tags']
        self.tags_split = [(category, int(count)) for category, count in config['tags_split']]
        self.category_thresholds = config.get('category_best_threshold') or {}
        self.character_ip_mapping = {}

    @property
    def preprocess_stages(self):
        return parse_pillow_transforms(self.transform)

    @property
    def categories(self):
        return {
            _CATEGORY_MAPS[category]: category
            for category, _ in self.tags_split
        }


def get_v1_model(model: nn.Module, dummy_input: torch.Tensor):
    wrapped_model = V1ModelWrapper(model, onnx_safe_rope=True)
    with torch.no_grad():
        dummy_embedding, dummy_logits, dummy_preds = wrapped_model(dummy_input)

    return wrapped_model, (dummy_embedding, dummy_logits, dummy_preds)
