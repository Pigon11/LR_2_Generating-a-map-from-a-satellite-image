from pathlib import Path, PurePosixPath
import tarfile

from PIL import Image

from inspect_map_pair import split_pair


IMAGE_SIZE = 256
SPLITS = ("train", "val")


def main():
    data_dir = Path(__file__).resolve().parent / "data"
    archive_path = data_dir / "maps.tar.gz"
    prepared_dir = data_dir / "prepared"
    if not archive_path.is_file():
        raise SystemExit("Положи файл maps.tar.gz в папку data.")

    counts = dict.fromkeys(SPLITS, 0)
    for split in SPLITS:
        (prepared_dir / split / "satellite").mkdir(parents=True, exist_ok=True)
        (prepared_dir / split / "maps").mkdir(parents=True, exist_ok=True)

    size = (IMAGE_SIZE, IMAGE_SIZE)

    # Автоматически определяем, есть ли у TAR-архива GZIP-сжатие.
    with tarfile.open(archive_path, "r:*") as archive:
        for member in archive:
            path = PurePosixPath(member.name)

            # Обрабатываем JPEG из папок maps/train и maps/val.
            if (
                not member.isfile()
                or len(path.parts) != 3
                or path.parts[0] != "maps"
                or path.parts[1] not in SPLITS
                or path.suffix.lower() != ".jpg"
            ):
                continue

            split = path.parts[1]
            with archive.extractfile(member) as source:
                with Image.open(source) as image:
                    satellite, target_map = split_pair(image.convert("RGB"))

            # У снимка и карты будет одно имя, например 1.png.
            output_name = f"{path.stem}.png"
            satellite = satellite.resize(size, Image.Resampling.BICUBIC)
            target_map = target_map.resize(size, Image.Resampling.BICUBIC)

            satellite.save(prepared_dir / split / "satellite" / output_name)
            target_map.save(prepared_dir / split / "maps" / output_name)
            counts[split] += 1

    print(f"Обучающих пар: {counts['train']}")
    print(f"Проверочных пар: {counts['val']}")
    print(f"Размер снимка и карты: {IMAGE_SIZE} × {IMAGE_SIZE}")


if __name__ == "__main__":
    main()