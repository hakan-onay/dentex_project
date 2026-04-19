import torch
import torch.nn as nn
import torchvision.models as models


class SimpleAutoencoderBackbone(nn.Module):
    def __init__(self):
        super().__init__()

        encoder = models.resnet50(weights="DEFAULT")
        self.encoder = nn.Sequential(*list(encoder.children())[:-2])

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(2048, 1024, kernel_size=2, stride=2),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, 3, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        z = self.encoder(x)
        out = self.decoder(z)
        out = torch.nn.functional.interpolate(
            out, size=x.shape[-2:], mode="bilinear", align_corners=False
        )
        return out