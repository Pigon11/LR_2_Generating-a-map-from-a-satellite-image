from pathlib import Path
import tarfile

from PIL import Image


def split_pair(image):
    """Разделяет одну пару на снимок и карту."""
    width, height = image.size
    if width != 2 * height:
        raise ValueError(f"Ожидались две квадратные половины, получен размер {image.size}.")

    middle = width // 2

    # crop принимает координаты (слева, сверху, справа, снизу).
    satellite = image.crop((0, 0, middle, height))
    target_map = image.crop((middle, 0, width, height))
    return satellite, target_map


def main():
    root = Path(__file__).resolve().parent
    archive_path = root / "data" / "maps.tar.gz"
    if not archive_path.is_file():
        raise SystemExit("Положи файл maps.tar.gz в папку data.")

    # Читаем один JPEG из архива напрямую.
    with tarfile.open(archive_path, "r:*") as archive:
        with archive.extractfile("maps/train/1.jpg") as source:
            with Image.open(source) as image:
                pair = image.convert("RGB")

    satellite, target_map = split_pair(pair)

    output_dir = root / "data" / "preview"
    output_dir.mkdir(exist_ok=True)
    satellite.save(output_dir / "satellite.png")
    target_map.save(output_dir / "target_map.png")

    print(f"Исходная пара: {pair.width} × {pair.height}")
    print(f"Снимок: {satellite.width} × {satellite.height}")
    print(f"Карта:  {target_map.width} × {target_map.height}")


if __name__ == "__main__":
    main()