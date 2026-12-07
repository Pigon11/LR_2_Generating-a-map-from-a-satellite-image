from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import to_tensor


def load_image_tensor(path):
    """Читает RGB-изображение как тензор C × H × W."""
    with Image.open(path) as image:
        tensor = to_tensor(image.convert("RGB"))

    # to_tensor даёт значения от 0 до 1. Переводим их в диапазон от -1 до 1.
    return tensor.mul(2).sub(1)


class MapsDataset(Dataset):
    def __init__(self, split_dir):
        self.satellite_dir = split_dir / "satellite"
        self.maps_dir = split_dir / "maps"

        satellite_names = {path.name for path in self.satellite_dir.glob("*.png")}
        map_names = {path.name for path in self.maps_dir.glob("*.png")}

        if not satellite_names:
            raise ValueError(f"В {self.satellite_dir} нет снимков. Запусти prepare_maps.py.")
        if satellite_names != map_names:
            raise ValueError(f"Имена файлов снимков и карт в {split_dir} не совпадают.")

        self.names = sorted(satellite_names)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]

        # Пара состоит из двух файлов с одинаковым именем.
        satellite = load_image_tensor(self.satellite_dir / name)
        target_map = load_image_tensor(self.maps_dir / name)
        return satellite, target_map


def make_maps_loader(prepared_dir, split, batch_size=4, seed=42):
    dataset = MapsDataset(prepared_dir / split)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        generator=torch.Generator().manual_seed(seed),
        num_workers=0,
    )


def main():
    prepared_dir = Path(__file__).resolve().parent / "data" / "prepared"
    train_loader = make_maps_loader(prepared_dir, "train")
    val_loader = make_maps_loader(prepared_dir, "val")

    satellite, target_map = next(iter(train_loader))
    print(f"Обучающих пар: {len(train_loader.dataset)}")
    print(f"Проверочных пар: {len(val_loader.dataset)}")
    print(f"Пакетов за эпоху: {len(train_loader)}")
    print(f"Пакет снимков: {tuple(satellite.shape)}")
    print(f"Пакет карт:    {tuple(target_map.shape)}")
    print(f"Диапазон значений снимков: {satellite.min().item():.3f} … {satellite.max().item():.3f}")


if __name__ == "__main__":
    main()