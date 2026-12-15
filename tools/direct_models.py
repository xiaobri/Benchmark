"""End-to-end model constructors. The only initial weights are public pretraining."""
from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
from pathlib import Path

import torch
from torch import nn
from torchvision import models

from controlled_training import IMAGE

CHANNELS = "Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T7 T8 P7 P8 Fz Cz Pz".split()
CHECKSUM = {"brainpro": "441c0325b6d47268add48fcb3e787035ebe4566ad68b25ca21a514373c09a730",
            "cbramod": "0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178"}


def load_source(module: str, path: Path):
    if module not in sys.modules:
        spec = importlib.util.spec_from_file_location(module, path)
        lib = importlib.util.module_from_spec(spec)
        sys.modules[module] = lib
        spec.loader.exec_module(lib)
    return sys.modules[module]


def image_model(name: str) -> nn.Module:
    if name == "densenet121":
        net = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        net.features.conv0.stride = (1, 1)
        net.features.pool0 = nn.Identity()
        stem = net.features.conv0
    else:
        net = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1)
        stem = net.features[0][0]
    layer = nn.Conv2d(1, stem.out_channels, stem.kernel_size, stem.stride, stem.padding, bias=False)
    with torch.no_grad():
        layer.weight.copy_(stem.weight.mean(1, keepdim=True))
    if name == "densenet121":
        net.features.conv0 = layer
    else:
        net.features[0][0] = layer
    dim = net.classifier.in_features if name == "densenet121" else net.classifier[1].in_features
    net.classifier = nn.Sequential(nn.Dropout(.3), nn.Linear(dim, 1))
    return net.to(memory_format=torch.channels_last)


class PoolTokens(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x.flatten(1, 2)
        return torch.cat([z.mean(1), z.amax(1)], dim=-1)


def build(name: str) -> nn.Module:
    if name in IMAGE:
        return image_model(name)
    path = Path(os.environ[name.upper()+"_WEIGHTS"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != CHECKSUM[name]:
        raise ValueError("Wrong public weights")
    if name == "cbramod":
        lib = load_source("cbcore", Path(os.environ["CBRAMOD_CORE"])/"__init__.py")
        backbone = lib.CBraMod(seq_len=4)
        backbone.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        backbone.proj_out = nn.Identity()
        return nn.Sequential(nn.Unflatten(2, (4, 200)), backbone, PoolTokens(), nn.LayerNorm(400),
                             nn.Dropout(.3), nn.Linear(400, 1))
    lib = load_source("brainpro_v1", Path(os.environ["BRAINPRO_SOURCE"])/"BrainPro_v1.py")
    state = torch.load(path, map_location="cpu", weights_only=False)["model"]
    model = lib.BrainPro(channel_names=CHANNELS, n_times=800, n_classes=1, branch=2,
                         mode="all", hidden_factor=1, dropout=.3, checkpoint=state)
    if (model.channel_idx == 0).any():
        raise ValueError("BrainPro dropped a channel")
    model.encoders[0] = model.encoders[1] = nn.Identity()
    return model


def forward(model: nn.Module, name: str, data: torch.Tensor) -> torch.Tensor:
    if name in IMAGE:
        data = data.unsqueeze(1).contiguous(memory_format=torch.channels_last)
    return model(data).reshape(-1)
