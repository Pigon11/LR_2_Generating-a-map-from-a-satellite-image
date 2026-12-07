"""Строит схематическую карту по одному спутниковому снимку."""

import argparse
from pathlib import Path

from PIL import Image, ImageOps
import torch
from torchvision.transforms.functional import to_pil_image, to_tensor

from pix2pix_generator import UNetGenerator


ROOT = Path(__file__).resolve().parent
MODEL_SIZE = 256
FORMATS = {".png", ".bmp", ".jpg", ".jpeg"}


def prepare_image(image):
    """Масштабирует снимок с сохранением пропорций и дополняет его до квадрата."""
    scale = MODEL_SIZE / max(image.size)
    width = max(1, round(image.width * scale))
    height = max(1, round(image.height * scale))
    resized = image.resize((width, height), Image.Resampling.BICUBIC)

    left = (MODEL_SIZE - width) // 2
    top = (MODEL_SIZE - height) // 2
    canvas = Image.new("RGB", (MODEL_SIZE, MODEL_SIZE), (128, 128, 128))
    canvas.paste(resized, (left, top))

    # По этим координатам уберём поля из готовой карты.
    return canvas, (left, top, left + width, top + height)


@torch.inference_mode()
def generate_map(generator, image):
    canvas, bounds = prepare_image(image)

    # Повторяем нормализацию, использованную при обучении.
    tensor = to_tensor(canvas).mul(2).sub(1).unsqueeze(0)
    prediction = generator(tensor)[0]

    # Из диапазона [-1, 1] переходим к целым значениям RGB от 0 до 255.
    pixels = prediction.add(1).mul(127.5).clamp(0, 255).round().to(torch.uint8)
    return to_pil_image(pixels).crop(bounds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", nargs="?", type=Path,
        default=ROOT / "data" / "prepared" / "val" / "satellite" / "1.png",
        help="Путь к спутниковому снимку",
    )
    parser.add_argument(
        "output", nargs="?", type=Path, default=ROOT / "results" / "generated_map.png",
        help="Путь для сохранения карты",
    )
    parser.add_argument(
        "--weights", type=Path, default=ROOT / "models" / "pix2pix_generator.pt",
        help="Файл с весами обученного генератора",
    )
    args = parser.parse_args()

    if args.input.suffix.lower() not in FORMATS or args.output.suffix.lower() not in FORMATS:
        parser.error("Вход и выход должны быть в формате PNG, BMP или JPG.")
    if not args.input.is_file():
        parser.error(f"Исходный снимок не найден: {args.input}")
    if not args.weights.is_file():
        parser.error(f"Веса генератора не найдены: {args.weights}")
    if args.input.resolve() == args.output.resolve():
        parser.error("Укажи отдельный выходной файл для карты.")

    torch.set_num_threads(4)
    generator = UNetGenerator()
    generator.load_state_dict(
        torch.load(args.weights, map_location="cpu", weights_only=True)
    )
    generator.eval()

    try:
        with Image.open(args.input) as source:
            satellite = ImageOps.exif_transpose(source).convert("RGB")
        result = generate_map(generator, satellite)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.save(args.output)
    except OSError as error:
        parser.error(str(error))

    print(f"Исходный снимок: {satellite.width} × {satellite.height}")
    print(f"Сгенерированная карта: {result.width} × {result.height}")
    print(f"Карта сохранена: {args.output}")


if __name__ == "__main__":
    main()
