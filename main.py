"""Pokretanje: python main.py. Samo grafik: python main.py --plot-only."""

import argparse
import csv
import json
import math
import platform
import random
from copy import deepcopy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from client import train_epoch
from data import iid_partitions, load_mnist
from model import MLP
from server import evaluate, run_federated


BASE_DIR = Path(__file__).resolve().parent


def seed_everything(seed, threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def run_baseline(model, train_dataset, test_loader, args):
    loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(args.seed),
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
    history = [{"round": 0, **evaluate(model, test_loader)}]
    for round_number in range(1, args.rounds + 1):
        for _ in range(args.local_epochs):
            train_epoch(model, loader, optimizer)
        metrics = evaluate(model, test_loader)
        history.append({"round": round_number, **metrics})
        print(f"Central {round_number:02d}/{args.rounds}: "
              f"loss={metrics['test_loss']:.4f}, accuracy={metrics['test_accuracy']:.2%}", flush=True)
    return history


def plot_results(csv_path: Path, image_path: Path):
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("CSV nema rezultate za crtanje.")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for method, label, color in [
        ("centralized", "Centralized SGD", "#2563eb"),
        ("fedavg", "FedAvg", "#ea580c"),
    ]:
        subset = sorted(
            (row for row in rows if row["method"] == method),
            key=lambda row: int(row["round"]),
        )
        rounds = [int(row["round"]) for row in subset]
        axes[0].plot(rounds, [100 * float(row["test_accuracy"]) for row in subset],
                     marker="o", markersize=3, label=label, color=color)
        axes[1].plot(rounds, [float(row["test_loss"]) for row in subset],
                     marker="o", markersize=3, label=label, color=color)
    axes[0].set_ylabel("Test accuracy (%)")
    axes[1].set_ylabel("Test cross-entropy loss")
    for axis in axes:
        axis.set_xlabel("Round / centralized epoch group")
        axis.grid(alpha=0.2)
        axis.legend()
    fig.suptitle("MNIST: centralized SGD vs. FedAvg")
    fig.tight_layout()
    fig.savefig(image_path, dpi=160)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="FedAvg from scratch, CPU i MNIST.")
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--clients", type=int, default=5)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--train-size", type=int, default=10_000)
    parser.add_argument("--test-size", type=int, default=10_000)
    parser.add_argument("--client-sizes", type=int, nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--data-dir", type=Path, default=BASE_DIR / "data")
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "outputs")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if not args.plot_only:
        for name in ("rounds", "clients", "local_epochs", "batch_size", "threads"):
            if getattr(args, name) < 1:
                parser.error(f"--{name.replace('_', '-')} mora biti pozitivan")
        if not math.isfinite(args.lr) or args.lr <= 0:
            parser.error("--lr mora biti pozitivan konacan broj")
        if not 1 <= args.train_size <= 60_000 or not 1 <= args.test_size <= 10_000:
            parser.error("train-size: 1..60000; test-size: 1..10000")
        if args.clients > args.train_size:
            parser.error("Ne moze biti vise klijenata nego train primera")
        if args.client_sizes is not None:
            if (len(args.client_sizes) != args.clients or min(args.client_sizes) <= 0
                    or sum(args.client_sizes) != args.train_size):
                parser.error("client-sizes: po jedan pozitivan broj po klijentu; zbir = train-size")
    return args


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "results.csv"
    image_path = args.output_dir / "learning_curves.png"
    if args.plot_only:
        plot_results(csv_path, image_path)
        print(f"Grafik: {image_path}")
        return

    seed_everything(args.seed, args.threads)
    train_dataset, test_dataset = load_mnist(
        args.data_dir, args.train_size, args.test_size, args.seed
    )
    partitions = iid_partitions(train_dataset, args.clients, args.seed, args.client_sizes)
    test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False, num_workers=0)
    initial_model = MLP()
    central_model, global_model = deepcopy(initial_model), deepcopy(initial_model)
    sizes = [len(partition) for partition in partitions]
    print(f"CPU | seed={args.seed} | train={len(train_dataset)} | test={len(test_dataset)}")
    print(f"Klijentske particije: {sizes}", flush=True)

    config = {name: str(value) if isinstance(value, Path) else value
              for name, value in vars(args).items()}
    config.update({
        "dataset": "MNIST", "device": "cpu", "partition_sizes": sizes,
        "python_version": platform.python_version(), "torch_version": str(torch.__version__),
        "numpy_version": np.__version__, "matplotlib_version": matplotlib.__version__,
        "train_examples_per_method": len(train_dataset) * args.rounds * args.local_epochs,
        "model": "MLP(784, 64, 10), ReLU, no BatchNorm",
    })
    (args.output_dir / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    partition_info = []
    labels = train_dataset.tensors[1]
    for client_id, partition in enumerate(partitions):
        partition_info.append({
            "client_id": client_id,
            "num_examples": len(partition),
            "train_subset_indices": partition.indices,
            "class_counts": torch.bincount(labels[partition.indices], minlength=10).tolist(),
        })
    (args.output_dir / "partitions.json").write_text(
        json.dumps(partition_info, indent=2), encoding="utf-8"
    )

    central_history = run_baseline(central_model, train_dataset, test_loader, args)
    fed_history = run_federated(
        global_model, partitions, test_loader,
        rounds=args.rounds, local_epochs=args.local_epochs,
        batch_size=args.batch_size, lr=args.lr, seed=args.seed,
    )
    fields = ["method", "round", "test_loss", "test_accuracy", "train_examples_seen"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for method, history in [("centralized", central_history), ("fedavg", fed_history)]:
            for row in history:
                writer.writerow({
                    "method": method, **row,
                    "train_examples_seen": row["round"] * args.local_epochs * len(train_dataset),
                })
    torch.save({"centralized": central_model.state_dict(), "fedavg": global_model.state_dict()},
               args.output_dir / "models.pt")
    plot_results(csv_path, image_path)
    print(f"Rezultati: {csv_path}\nGrafik: {image_path}")


if __name__ == "__main__":
    main()
