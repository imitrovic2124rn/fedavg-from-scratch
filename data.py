"""MNIST train/test skupovi i nasumicne, disjunktne IID particije."""

from collections.abc import Sequence
from numbers import Integral
from pathlib import Path

import torch
from torch.utils.data import Dataset, Subset, TensorDataset


def load_mnist(root: str | Path, train_size=10_000, test_size=10_000, seed=42):
    # Lazy import: testovi agregacije ne zahtevaju MNIST ni pristup internetu.
    from torchvision.datasets import MNIST

    if not 1 <= train_size <= 60_000 or not 1 <= test_size <= 10_000:
        raise ValueError("train_size: 1..60000, test_size: 1..10000")
    train_raw = MNIST(root=str(root), train=True, download=True)
    test_raw = MNIST(root=str(root), train=False, download=True)

    def select(raw, size, selection_seed):
        generator = torch.Generator().manual_seed(selection_seed)
        indices = torch.randperm(len(raw), generator=generator)[:size]
        # Pretvaramo samo izabrane slike, radi brzeg CPU treninga.
        images = raw.data[indices].float().unsqueeze(1) / 255.0
        images = (images - 0.1307) / 0.3081  # Standardne MNIST train konstante.
        return TensorDataset(images, raw.targets[indices].clone())

    # Zvanicni MNIST train i test su odvojeni pre bilo kakvog uzorkovanja.
    return select(train_raw, train_size, seed), select(test_raw, test_size, seed + 1)


def iid_partitions(
    dataset: Dataset,
    num_clients: int = 5,
    seed: int = 42,
    client_sizes: Sequence[int] | None = None,
) -> list[Subset]:
    """Izmesaj indekse i podeli ih bez preklapanja, bez sortiranja po klasi.

    IID ovde znaci nasumicno uzorkovanje iz istog train skupa. Konacne
    particije mogu imati razlicite frekvencije klasa; nisu tacno stratifikovane.
    """
    if not 1 <= num_clients <= len(dataset):
        raise ValueError("Broj klijenata mora biti izmedju 1 i velicine skupa.")

    if client_sizes is None:
        base, remainder = divmod(len(dataset), num_clients)
        sizes = [base + (i < remainder) for i in range(num_clients)]
    else:
        sizes = list(client_sizes)
        if len(sizes) != num_clients:
            raise ValueError("Potreban je po jedan broj primera za svakog klijenta.")
        if any(not isinstance(n, Integral) or isinstance(n, bool) or n <= 0 for n in sizes):
            raise ValueError("Sve particije moraju imati pozitivan ceo broj primera.")
        if sum(sizes) != len(dataset):
            raise ValueError("Zbir client_sizes mora biti jednak velicini train skupa.")

    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator).tolist()
    partitions = []
    start = 0
    for size in sizes:
        partitions.append(Subset(dataset, indices[start : start + size]))
        start += size
    return partitions
