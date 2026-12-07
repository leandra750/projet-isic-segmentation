"""Architecture et inférence du modèle U-Net avec encodeur ResNet-34."""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet34


class DecoderBlock(nn.Module):
    """Bloc de décodage avec connexion de saut et dropout spatial."""

    def __init__(self, input_channels, skip_channels, output_channels, dropout=0.10):
        super().__init__()
        self.conv1 = nn.Conv2d(
            input_channels + skip_channels,
            output_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(output_channels)
        self.dropout = nn.Dropout2d(dropout)
        self.conv2 = nn.Conv2d(
            output_channels, output_channels, kernel_size=3, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(output_channels)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.dropout(x)
        return F.relu(self.bn2(self.conv2(x)))


class UNetResNet34(nn.Module):
    """Même architecture que celle utilisée dans le notebook d'entraînement."""

    def __init__(self):
        super().__init__()
        encoder = resnet34(weights=None)
        self.conv1 = encoder.conv1
        self.bn1 = encoder.bn1
        self.relu = encoder.relu
        self.maxpool = encoder.maxpool
        self.layer1 = encoder.layer1
        self.layer2 = encoder.layer2
        self.layer3 = encoder.layer3
        self.layer4 = encoder.layer4

        self.up3 = DecoderBlock(512, 256, 256)
        self.up2 = DecoderBlock(256, 128, 128)
        self.up1 = DecoderBlock(128, 64, 64)
        self.up0 = DecoderBlock(64, 64, 64)
        self.output_layer = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, image):
        output_size = image.shape[-2:]
        skip0 = self.relu(self.bn1(self.conv1(image)))
        skip1 = self.layer1(self.maxpool(skip0))
        skip2 = self.layer2(skip1)
        skip3 = self.layer3(skip2)
        x = self.layer4(skip3)

        x = self.up3(x, skip3)
        x = self.up2(x, skip2)
        x = self.up1(x, skip1)
        x = self.up0(x, skip0)
        x = F.interpolate(x, size=output_size, mode="bilinear", align_corners=False)
        return self.output_layer(x)


def load_unet_model(checkpoint_path, device=None):
    """Charge le checkpoint versionné et renvoie le modèle et son appareil."""
    chemin = Path(checkpoint_path)
    if not chemin.is_file():
        raise FileNotFoundError(f"Checkpoint U-Net introuvable : {chemin}")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    model = UNetResNet34().to(device)
    poids = torch.load(chemin, map_location=device, weights_only=True)
    model.load_state_dict(poids)
    model.eval()
    return model, device


def prepare_images(images_rgb, device):
    """Normalise un lot d'images RGB selon les statistiques ImageNet."""
    images = np.asarray(images_rgb, dtype=np.float32) / 255.0
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError("Les images doivent former un lot RGB de forme (N, H, W, 3).")

    images = np.transpose(images, (0, 3, 1, 2)).copy()
    moyenne = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    ecart_type = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
    images = (images - moyenne) / ecart_type
    return torch.from_numpy(images).to(device)


def seed_inference(seed=42):
    """Fixe les générateurs et cuDNN pour rendre les passes MC reproductibles."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def predict_mc(model, images, repeats=10):
    """Renvoie la probabilité moyenne et son écart-type par dropout Monte-Carlo."""
    if repeats < 1:
        raise ValueError("Le nombre de passes Monte-Carlo doit être supérieur à zéro.")

    model.eval()
    for module in model.modules():
        if isinstance(module, nn.Dropout2d):
            module.train()

    probabilites = torch.stack(
        [torch.sigmoid(model(images)) for _ in range(repeats)], dim=0
    )
    moyenne = probabilites.mean(dim=0)
    incertitude = probabilites.std(dim=0, unbiased=False)
    model.eval()
    return moyenne, incertitude
