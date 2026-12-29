# -*- coding: utf-8 -*-
"""Model builders and architecture-agnostic matrix-module adapters.

ResNet-18 uses GroupNorm for DP-safe normalization (BatchNorm is not supported
by Opacus in training mode and its running statistics would be private).
For Transformer models, all Linear projections (Q/K/V/O, fc1/fc2) are discovered
as matrix modules; LayerNorm/bias/embeddings/classifier head are handled outside
the spectral subspace pipeline.
"""
import torch
import torch.nn as nn


def _replace_bn_with_groupnorm(module):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            g = 8
            while child.num_features % g != 0:
                g //= 2
            setattr(module, name, nn.GroupNorm(g, child.num_features))
        else:
            _replace_bn_with_groupnorm(child)


def build_model(name="resnet18", num_classes=10, norm="group", pretrained=False):
    name = str(name).lower()
    if name == "resnet18":
        from torchvision.models import resnet18
        m = resnet18(weights=None, num_classes=num_classes)
        if norm == "group":
            _replace_bn_with_groupnorm(m)
        elif norm != "batch":
            raise ValueError("Unsupported norm: " + str(norm))
        return m
    if name in ("vit_b_16", "vit-b-16"):
        from torchvision.models import vit_b_16, ViT_B_16_Weights
        weights = ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        return vit_b_16(weights=weights, num_classes=num_classes)
    raise ValueError("Unsupported model: " + name)


def default_exclude_modules(model_name):
    name = str(model_name).lower()
    if name == "resnet18":
        return ("fc",)
    if name in ("vit_b_16", "vit-b-16"):
        return ("heads.head", "head")
    return ()


class MatrixModuleAdapter:
    """Expose every Conv2d/Linear weight as an (m, n) matrix.

    Conv2d kernel (C_out, C_in, k_h, k_w) is reshaped to
    (C_out, C_in * k_h * k_w). Linear weights are already 2-D.
    """
    def __init__(self, model, exclude_names=()):
        self.model = model
        self.exclude_names = set(exclude_names or ())
        self.specs = []
        for name, mod in model.named_modules():
            if name in self.exclude_names:
                continue
            if isinstance(mod, nn.Conv2d):
                m = int(mod.out_channels)
                n = int(mod.in_channels * mod.kernel_size[0] * mod.kernel_size[1])
                self.specs.append({"name": name, "module": mod, "kind": "conv", "m": m, "n": n})
            elif isinstance(mod, nn.Linear):
                m = int(mod.out_features)
                n = int(mod.in_features)
                self.specs.append({"name": name, "module": mod, "kind": "linear", "m": m, "n": n})
        spectral_weight_names = {s["name"] + ".weight" for s in self.specs}
        self.nonmatrix = []
        for name, p in model.named_parameters():
            if name in spectral_weight_names:
                continue
            self.nonmatrix.append((name, p))

    def __len__(self):
        return len(self.specs)

    def shapes(self):
        return [(s["m"], s["n"]) for s in self.specs]

    def names(self):
        return [s["name"] for s in self.specs]

    def get_matrix(self, l):
        s = self.specs[l]
        w = s["module"].weight.detach()
        if s["kind"] == "conv":
            return w.reshape(s["m"], s["n"])
        return w

    def set_matrix(self, l, mat):
        s = self.specs[l]
        w = s["module"].weight
        with torch.no_grad():
            w.copy_(mat.detach().to(device=w.device, dtype=w.dtype).reshape_as(w))

    def nonmatrix_names(self):
        return [n for n, _ in self.nonmatrix]

    def get_nonmatrix_cpu(self):
        return [p.detach().clone().cpu() for _, p in self.nonmatrix]

    def set_nonmatrix(self, tensors):
        with torch.no_grad():
            for (_, p), t in zip(self.nonmatrix, tensors):
                p.copy_(t.to(device=p.device, dtype=p.dtype))
