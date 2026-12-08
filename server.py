"""Server: ponderisana agregacija, evaluacija i federativne runde."""

from collections.abc import Mapping, Sequence
from numbers import Integral

import torch
from torch import nn

from client import local_train


def aggregate(
    updates: Sequence[tuple[Mapping[str, torch.Tensor], int]],
) -> dict[str, torch.Tensor]:
    """FedAvg: w_new = sum((n_k / sum(n_j)) * w_k).

    Prihvata samo floating-point parametre/bufere. MLP nema BatchNorm
    niti celobrojne brojače koji bi zahtevali posebnu politiku agregacije.
    Ulazni state_dict objekti ostaju nepromenjeni.
    """
    if not updates:
        raise ValueError("Nema klijentskih rezultata za agregaciju.")
    if any(not isinstance(n, Integral) or isinstance(n, bool) or n <= 0 for _, n in updates):
        raise ValueError("Broj primera svakog klijenta mora biti pozitivan ceo broj.")
    reference = updates[0][0]
    if not reference:
        raise ValueError("state_dict ne sme biti prazan.")
    for state, _ in updates:
        if set(state) != set(reference):
            raise ValueError("Klijenti moraju imati iste nazive parametara.")
        for name, tensor in state.items():
            if tensor.shape != reference[name].shape or tensor.dtype != reference[name].dtype:
                raise ValueError(f"Neuskladjen oblik ili dtype: {name}")
            if not tensor.is_floating_point():
                raise ValueError(f"Ocekivan floating-point tensor: {name}")
            if not torch.isfinite(tensor).all():
                raise ValueError(f"NaN ili infinity u parametru: {name}")

    total_examples = sum(n for _, n in updates)
    averaged = {}
    for name, tensor in reference.items():
        # Novi akumulator: nikad ne koristimo parametre prvog klijenta in-place.
        value = torch.zeros_like(tensor, device="cpu")
        for state, num_examples in updates:
            value.add_(state[name].detach().cpu(), alpha=num_examples / total_examples)
        averaged[name] = value
    return averaged


@torch.no_grad()
def evaluate(model, loader, device="cpu") -> dict[str, float]:
    """Loss i accuracy se racunaju po primeru, a ne prosekom batch proseka."""
    previous_mode = model.training
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss, correct, total = 0.0, 0, 0
    try:
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            logits = model(inputs)
            total_loss += criterion(logits, labels).item()
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    finally:
        model.train(previous_mode)
    if total == 0:
        raise ValueError("Test skup ne sme biti prazan.")
    return {"test_loss": total_loss / total, "test_accuracy": correct / total}


def run_federated(
    global_model,
    client_datasets,
    test_loader,
    *,
    rounds=15,
    local_epochs=1,
    batch_size=64,
    lr=0.05,
    seed=42,
    device="cpu",
):
    if rounds < 1 or not client_datasets or any(len(d) == 0 for d in client_datasets):
        raise ValueError("Potrebne su runde i neprazne klijentske particije.")
    global_model.to(device)
    history = [{"round": 0, **evaluate(global_model, test_loader, device)}]
    for round_number in range(1, rounds + 1):
        updates = []
        for client_id, dataset in enumerate(client_datasets):
            # Globalni model je isti za SVE klijente u ovoj rundi.
            updates.append(local_train(
                global_model,
                dataset,
                epochs=local_epochs,
                batch_size=batch_size,
                lr=lr,
                seed=seed + round_number * len(client_datasets) + client_id,
                device=device,
            ))
        # Tek kada svi zavrse, server postavlja tezine sledece runde.
        global_model.load_state_dict(aggregate(updates))
        metrics = evaluate(global_model, test_loader, device)
        history.append({"round": round_number, **metrics})
        print(f"FedAvg  {round_number:02d}/{rounds}: "
              f"loss={metrics['test_loss']:.4f}, accuracy={metrics['test_accuracy']:.2%}", flush=True)
    return history
