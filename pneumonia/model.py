import timm
import torch
from PIL import Image
from timm.data import resolve_model_data_config
from timm.models import load_checkpoint
from torch import nn
from torchvision.transforms import Compose, Normalize, Resize, ToTensor
from torchvision.transforms.functional import InterpolationMode


class RadiographModel(nn.Module):
    def __init__(self, architecture, dropout, pretrained_file=None):
        super().__init__()
        self.encoder = timm.create_model(architecture, pretrained=False)
        if pretrained_file is not None:
            load_checkpoint(self.encoder, str(pretrained_file), strict=True)
        feature_count = self.encoder.get_classifier().in_features
        self.encoder.reset_classifier(0)
        self.encoder.requires_grad_(False)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(feature_count, 1))

    def forward(self, image):
        return self.head(self.encoder(image)).flatten()


def image_transform(model, size):
    cfg = resolve_model_data_config(model.encoder)
    return Compose(
        [
            Resize((size, size), interpolation=InterpolationMode.BILINEAR),
            ToTensor(),
            Normalize(cfg["mean"], cfg["std"]),
        ]
    )


def prepare_image(image: Image.Image, transform):
    return transform(image.convert("RGB"))


def load_artifact(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = RadiographModel(saved["architecture"], saved["dropout"])
    model.load_state_dict(saved["state_dict"], strict=True)
    return model.eval(), image_transform(model, saved["size"]), saved
