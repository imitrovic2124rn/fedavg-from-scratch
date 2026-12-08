"""Lokalni SGD. Klijent uvek trenira svoju kopiju globalnog modela."""

from copy import deepcopy

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


def train_epoch(model, loader, optimizer, device="cpu"):
    model.train()
    criterion = nn.CrossEntropyLoss()
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(inputs), labels)
        loss.backward()
        optimizer.step()


def local_train(
    global_model: nn.Module,
    dataset: Dataset,
    *,
    epochs: int = 1,
    batch_size: int = 64,
    lr: float = 0.05,
    seed: int = 42,
    device: str = "cpu",
) -> tuple[dict[str, torch.Tensor], int]:
    if len(dataset) == 0 or epochs < 1 or batch_size < 1 or lr <= 0:
        raise ValueError("Potrebni su neprazan skup i pozitivni epochs, batch_size i lr.")

    # Ključno: ni parametri ni train/eval stanje globalnog modela se ne menjaju.
    local_model = deepcopy(global_model).to(device)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )
    # Novi optimizer u svakom pozivu; nema deljenog momentum stanja.
    optimizer = torch.optim.SGD(local_model.parameters(), lr=lr)
    for _ in range(epochs):
        train_epoch(local_model, loader, optimizer, device)

    # state_dict() sam po sebi sadrzi reference. Vracamo nezavisne CPU kopije.
    state = {
        name: tensor.detach().cpu().clone()
        for name, tensor in local_model.state_dict().items()
    }
    return state, len(dataset)
