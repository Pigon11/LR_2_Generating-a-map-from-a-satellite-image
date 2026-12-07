"""Сравнивает pix2pix с базовым методом на проверочной выборке Maps."""

import csv
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import torch

from maps_dataset import MapsDataset, make_maps_loader
from pix2pix_generator import UNetGenerator


SAMPLE_NAMES = {"1.png", "100.png", "500.png"}
METRICS = ("mae_rgb", "psnr_db", "ssim")


def average_training_color(dataset):
    """Находит один базовый RGB-цвет по пикселям обучающих карт."""
    total = np.zeros(3, dtype=np.int64)
    count = 0

    for name in dataset.names:
        with Image.open(dataset.maps_dir / name) as image:
            pixels = np.array(image.convert("RGB"))

        total += pixels.sum(axis=(0, 1), dtype=np.int64)
        count += pixels.shape[0] * pixels.shape[1]

    return np.rint(total / count).astype(np.uint8)


def rgb_batch(tensor):
    """Преобразует пакет из [-1, 1] в RGB-массивы со значениями 0–255."""
    tensor = tensor.add(1).mul(127.5).clamp(0, 255).round()
    return tensor.to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


def score(reference, prediction):
    """Считает три метрики по одной карте."""
    difference = reference.astype(np.int16) - prediction.astype(np.int16)
    return {
        "mae_rgb": float(np.abs(difference).mean()),
        "psnr_db": float(peak_signal_noise_ratio(reference, prediction, data_range=255)),
        "ssim": float(structural_similarity(
            reference, prediction, data_range=255, channel_axis=-1
        )),
    }


def save_example(satellite, prediction, reference, path):
    """Сохраняет слева направо снимок, результат и эталон."""
    height, width = reference.shape[:2]
    preview = Image.new("RGB", (3 * width, height))

    for column, pixels in enumerate((satellite, prediction, reference)):
        preview.paste(Image.fromarray(pixels), (column * width, 0))

    preview.save(path)


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    root = Path(__file__).resolve().parent
    prepared_dir = root / "data" / "prepared"
    weights_path = root / "models" / "pix2pix_generator.pt"
    output_dir = root / "results" / "evaluation"

    if not weights_path.is_file():
        raise SystemExit(f"Веса не найдены: {weights_path}")

    torch.set_num_threads(4)
    generator = UNetGenerator()
    generator.load_state_dict(
        torch.load(weights_path, map_location="cpu", weights_only=True)
    )
    generator.eval()
    val_loader = make_maps_loader(prepared_dir, "val")
    train_dataset = MapsDataset(prepared_dir / "train")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Вычисляю средний цвет по обучающим картам.", flush=True)
    baseline_color = average_training_color(train_dataset)
    names = iter(val_loader.dataset.names)
    results = {"mean_color": [], "pix2pix": []}
    seen = 0

    with torch.inference_mode():
        for batch, (satellite, target_map) in enumerate(val_loader, start=1):
            predictions = rgb_batch(generator(satellite))
            inputs = rgb_batch(satellite)
            references = rgb_batch(target_map)

            for source, prediction, reference in zip(inputs, predictions, references):
                name = next(names)

                # Для всех проверочных снимков базовой картой служит один цвет.
                baseline = np.broadcast_to(baseline_color, reference.shape)
                results["mean_color"].append({"image": name, **score(reference, baseline)})
                results["pix2pix"].append({"image": name, **score(reference, prediction)})

                if name in SAMPLE_NAMES:
                    save_example(source, prediction, reference, output_dir / f"example_{name}")

            seen += satellite.size(0)
            if batch % 50 == 0:
                print(f"Проверено пар: {seen}/{len(val_loader.dataset)}", flush=True)

    records = [
        {"method": method, **row}
        for method, rows in results.items()
        for row in rows
    ]
    write_csv(output_dir / "metrics.csv", ("image", "method", *METRICS), records)

    summary = [
        {"method": method, **{key: mean(row[key] for row in rows) for key in METRICS}}
        for method, rows in results.items()
    ]
    write_csv(output_dir / "summary.csv", ("method", *METRICS), summary)

    print(f"Проверочных пар: {seen}")
    for row in summary:
        print(
            f"{row['method']:<10} | MAE: {row['mae_rgb']:.3f} | "
            f"PSNR: {row['psnr_db']:.3f} дБ | SSIM: {row['ssim']:.5f}"
        )
    print(f"Результаты сохранены: {output_dir}")


if __name__ == "__main__":
    main()
