"""Обучает pix2pix на подготовленных парах спутниковых снимков и карт."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torchvision.utils import save_image

from maps_dataset import make_maps_loader
from pix2pix_discriminator import PatchDiscriminator
from pix2pix_generator import UNetGenerator


LEARNING_RATE = 0.0002
L1_WEIGHT = 100
BATCH_SIZE = 4
HISTORY_FIELDS = ("epoch", "generator_loss", "discriminator_loss", "train_l1", "seconds")


def train_epoch(loader, generator, discriminator, optimizer_g, optimizer_d, epoch):
    """Обновляет D и G по очереди на каждом пакете одной эпохи."""
    generator.train()
    bce = nn.BCEWithLogitsLoss()
    l1 = nn.L1Loss()
    sum_g = sum_d = sum_l1 = 0.0
    started = perf_counter()

    for step, (satellite, target_map) in enumerate(loader, start=1):
        generated_map = generator(satellite)

        # D учится различать две пары с одним и тем же спутниковым снимком.
        # detach оставляет генератор без градиентов на этом шаге.
        discriminator.train().requires_grad_(True)
        optimizer_d.zero_grad()
        real_logits = discriminator(satellite, target_map)
        fake_logits = discriminator(satellite, generated_map.detach())
        loss_d = 0.5 * (
            bce(real_logits, torch.ones_like(real_logits))
            + bce(fake_logits, torch.zeros_like(fake_logits))
        )
        loss_d.backward()
        optimizer_d.step()

        # На шаге G фиксируем веса и статистику нормализации D.
        # Градиент оценки D проходит к карте, которую создал генератор.
        discriminator.eval().requires_grad_(False)
        optimizer_g.zero_grad()
        logits_for_g = discriminator(satellite, generated_map)
        loss_adversarial = bce(logits_for_g, torch.ones_like(logits_for_g))
        loss_l1 = l1(generated_map, target_map)
        loss_g = loss_adversarial + L1_WEIGHT * loss_l1
        loss_g.backward()
        optimizer_g.step()

        batch_size = satellite.size(0)
        sum_g += loss_g.item() * batch_size
        sum_d += loss_d.item() * batch_size
        sum_l1 += loss_l1.item() * batch_size

        if step % 50 == 0:
            print(f"Эпоха {epoch} | пакет {step}/{len(loader)}", flush=True)

    size = len(loader.dataset)
    return {
        "epoch": epoch,
        "generator_loss": sum_g / size,
        "discriminator_loss": sum_d / size,
        "train_l1": sum_l1 / size,
        "seconds": round(perf_counter() - started, 1),
    }


@torch.inference_mode()
def save_preview(generator, example, path):
    """Сохраняет три колонки: снимок, предсказание, эталонная карта."""
    satellite, target_map = example
    generated_map = generator.eval()(satellite)
    images = torch.cat((satellite, generated_map, target_map), dim=0)
    save_image(images, path, nrow=3, normalize=True, value_range=(-1, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=1, help="Сколько эпох должно быть всего")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs должно быть положительным числом.")

    torch.manual_seed(42)
    torch.set_num_threads(4)

    root = Path(__file__).resolve().parent
    prepared_dir = root / "data" / "prepared"
    models_dir = root / "models"
    preview_dir = root / "results" / "preview"
    models_dir.mkdir(exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = models_dir / "pix2pix_checkpoint.pt"
    log_path = models_dir / "pix2pix_training.csv"

    train_loader = make_maps_loader(prepared_dir, "train", batch_size=BATCH_SIZE)
    val_loader = make_maps_loader(prepared_dir, "val", batch_size=1)
    example = next(iter(val_loader))

    generator = UNetGenerator()
    discriminator = PatchDiscriminator()
    optimizer_g = torch.optim.Adam(generator.parameters(), lr=LEARNING_RATE, betas=(0.5, 0.999))
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=LEARNING_RATE, betas=(0.5, 0.999))
    history = []

    # Чекпоинт хранит обе сети, состояния оптимизаторов и порядок перемешивания.
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        generator.load_state_dict(checkpoint["generator"])
        discriminator.load_state_dict(checkpoint["discriminator"])
        optimizer_g.load_state_dict(checkpoint["optimizer_g"])
        optimizer_d.load_state_dict(checkpoint["optimizer_d"])
        train_loader.generator.set_state(checkpoint["loader_state"])
        history = checkpoint["history"]
        print(f"Загружен чекпоинт после эпохи {len(history)}.")

    if len(history) >= args.epochs:
        print(f"Уже пройдено эпох: {len(history)}. Для продолжения увеличь --epochs.")
        return

    for epoch in range(len(history) + 1, args.epochs + 1):
        row = train_epoch(
            train_loader, generator, discriminator, optimizer_g, optimizer_d, epoch
        )
        history.append(row)
        preview_path = preview_dir / f"epoch_{epoch:02d}.png"
        save_preview(generator, example, preview_path)

        # Сохраняем веса G для применения и полный чекпоинт для продолжения.
        weights_path = models_dir / "pix2pix_generator.pt"
        torch.save(generator.state_dict(), weights_path)
        with log_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=HISTORY_FIELDS)
            writer.writeheader()
            writer.writerows(history)

        temporary_path = checkpoint_path.with_suffix(".tmp")
        torch.save({
            "generator": generator.state_dict(),
            "discriminator": discriminator.state_dict(),
            "optimizer_g": optimizer_g.state_dict(),
            "optimizer_d": optimizer_d.state_dict(),
            "loader_state": train_loader.generator.get_state(),
            "history": history,
        }, temporary_path)
        temporary_path.replace(checkpoint_path)

        print(
            f"Эпоха {epoch}/{args.epochs} | "
            f"G: {row['generator_loss']:.5f} | D: {row['discriminator_loss']:.5f} | "
            f"L1: {row['train_l1']:.5f} | {row['seconds']:.1f} с",
            flush=True,
        )
        print(f"Пример карты: {preview_path}")
        print(f"Веса генератора: {weights_path}")
        print(f"Журнал обучения: {log_path}")


if __name__ == "__main__":
    main()
