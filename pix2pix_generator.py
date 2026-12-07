from pathlib import Path

import torch
from torch import nn

from maps_dataset import make_maps_loader


def down_block(in_channels, out_channels, normalize=True):
    """Уменьшает высоту и ширину вдвое."""
    layers = [
        nn.Conv2d(
            in_channels, out_channels, kernel_size=4, stride=2, padding=1,
            bias=not normalize,
        )
    ]
    if normalize:
        layers.append(nn.BatchNorm2d(out_channels))

    layers.append(nn.LeakyReLU(0.2))
    return nn.Sequential(*layers)


def up_block(in_channels, out_channels):
    """Удваивает высоту и ширину."""
    return nn.Sequential(
        nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size=4, stride=2, padding=1,
            bias=False,
        ),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
    )


class UNetGenerator(nn.Module):
    def __init__(self):
        super().__init__()

        # Энкодер уменьшает пространственный размер с 256 до 4.
        self.down1 = down_block(3, 16, normalize=False)
        self.down2 = down_block(16, 32)
        self.down3 = down_block(32, 64)
        self.down4 = down_block(64, 128)
        self.down5 = down_block(128, 128)
        self.down6 = down_block(128, 128)

        # После объединения число каналов равно сумме каналов двух ветвей.
        self.up1 = up_block(128, 128)
        self.up2 = up_block(256, 128)
        self.up3 = up_block(256, 64)
        self.up4 = up_block(128, 32)
        self.up5 = up_block(64, 16)

        # Возвращаем три канала RGB со значениями от -1 до 1.
        self.output = nn.Sequential(
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, satellite):
        d1 = self.down1(satellite)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        d6 = self.down6(d5)

        # dim=1 означает, что объединяем признаки по оси каналов.
        u1 = torch.cat((self.up1(d6), d5), dim=1)
        u2 = torch.cat((self.up2(u1), d4), dim=1)
        u3 = torch.cat((self.up3(u2), d3), dim=1)
        u4 = torch.cat((self.up4(u3), d2), dim=1)
        u5 = torch.cat((self.up5(u4), d1), dim=1)

        return self.output(u5)


def main():
    torch.set_num_threads(4)
    prepared_dir = Path(__file__).resolve().parent / "data" / "prepared"
    loader = make_maps_loader(prepared_dir, "train")
    satellite, target_map = next(iter(loader))

    generator = UNetGenerator().eval()
    with torch.inference_mode():
        generated_map = generator(satellite)

    assert generated_map.shape == target_map.shape
    print(f"Пакет снимков:      {tuple(satellite.shape)}")
    print(f"Выход генератора:   {tuple(generated_map.shape)}")
    print(f"Пакет эталонных карт: {tuple(target_map.shape)}")


if __name__ == "__main__":
    main()