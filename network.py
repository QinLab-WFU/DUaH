from argparse import Namespace

import torch
import torch.nn.functional as F
import torchvision
from torch import nn


def build_model(args: Namespace, pretrained=True):
    allowed_items = {"resnet50", "frozen", "double", "normalize"}
    current_items = set(args.backbone.split("_"))

    invalid_items = current_items - allowed_items
    if not invalid_items:
        kwargs = {item: True for item in current_items}
        if kwargs.pop("resnet50", False):
            net = ResNet50Mod(args.n_bits, pretrained, **kwargs).to(args.device)
            return net, 0

    raise NotImplementedError(f"not support: {args.backbone}")


class ResNet50Mod(nn.Module):
    def __init__(self, n_bits, pretrained=True, **kwargs):
        super().__init__()

        self.frozen = kwargs.pop("frozen", False)
        self.double = kwargs.pop("double", False)
        self.normalize = kwargs.pop("normalize", False)

        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = torchvision.models.resnet50(weights=weights)
        dim_feature = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        self.embedding = nn.Linear(dim_feature, n_bits)
        self.uncertainty = nn.Linear(dim_feature, n_bits)

        nn.init.kaiming_normal_(self.embedding.weight, mode="fan_out")
        nn.init.constant_(self.embedding.bias, 0)

        if self.double:
            self.backbone.maxpool2 = nn.AdaptiveMaxPool2d((1, 1))

        if self.frozen:
            for module in filter(lambda m: isinstance(m, nn.BatchNorm2d), self.backbone.modules()):
                module.eval()
                module.train = lambda _: None

    def forward(self, x: torch.Tensor):
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)

        if self.double:
            x = self.backbone.avgpool(x) + self.backbone.maxpool2(x)
        else:
            x = self.backbone.avgpool(x)

        x = torch.flatten(x, 1)

        x_semantic = self.embedding(x)
        x_uncertainty = self.uncertainty(x)

        if self.normalize:
            x_semantic = F.normalize(x_semantic)
            x_uncertainty = F.normalize(x_uncertainty)

        return x_semantic, x_uncertainty


if __name__ == "__main__":
    B, C, K = 4, 10, 8
    device = "cuda:1"

    img = torch.randn(B, 3, 244, 244).to(device=device)

    net = ResNet50Mod(C).to(device)
    out = net(img)
    for x in out:
        print(x.shape)
