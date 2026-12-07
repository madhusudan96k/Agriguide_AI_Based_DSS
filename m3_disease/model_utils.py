import torch
import torch.nn as nn
from torchvision import models

IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def build_model(arch: str, n_classes: int, pretrained: bool = True) -> nn.Module:
    if arch == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_classes)
    else:
        raise ValueError(f"Unknown arch {arch}")
    return m


def head_params(model: nn.Module):
    return model.fc.parameters() if hasattr(model, "fc") else model.classifier.parameters()


def set_backbone_trainable(model: nn.Module, trainable: bool):
    for p in model.parameters():
        p.requires_grad = trainable
    for p in head_params(model):
        p.requires_grad = True


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    model = build_model(ck["arch"], len(ck["classes"]), pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    return model, ck["classes"]
