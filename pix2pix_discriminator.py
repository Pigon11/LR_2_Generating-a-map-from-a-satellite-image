from pathlib import Path

import torch
from torch import nn

from maps_dataset import make_maps_loader
from pix2pix_generator import UNetGenerator


def patch_block(in_channels, out_channels, stride, normalize=True):
    """Свёртка, нормализация и активация."""
    layers = [
        nn.Conv2d(
            in_channels, out_channels, kernel_size=4, stride=stride, padding=1,
            bias=not normalize,
        )
    ]
    if normalize:
        layers.append(nn.BatchNorm2d(out_channels))

    layers.append(nn.LeakyReLU(0.2))
    return nn.Sequential(*layers)


class PatchDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            patch_block(6, 16, stride=2, normalize=False),
            patch_block(16, 32, stride=2),
            patch_block(32, 64, stride=2),
            patch_block(64, 128, stride=1),
            nn.Conv2d(128, 1, kernel_size=4, stride=1, padding=1),
        )

    def forward(self, satellite, candidate_map):
        # Объединяем RGB-снимок и RGB-карту по оси каналов.
        pair = torch.cat((satellite, candidate_map), dim=1)
        return self.layers(pair)


def main():
    torch.set_num_threads(4)
    prepared_dir = Path(__file__).resolve().parent / "data" / "prepared"
    loader = make_maps_loader(prepared_dir, "train")
    satellite, target_map = next(iter(loader))

    generator = UNetGenerator().eval()
    discriminator = PatchDiscriminator().eval()

    with torch.inference_mode():
        generated_map = generator(satellite)
        real_scores = discriminator(satellite, target_map)
        fake_scores = discriminator(satellite, generated_map)

    assert real_scores.shape == fake_scores.shape == (satellite.size(0), 1, 30, 30)
    print(f"Оценки эталонных карт:       {tuple(real_scores.shape)}")
    print(f"Оценки сгенерированных карт: {tuple(fake_scores.shape)}")


if __name__ == "__main__":
    main()