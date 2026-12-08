import math
from copy import deepcopy

import torch
from torch import nn
from torch.utils.data import DataLoader

import server
from client import train_epoch
from data import iid_partitions
from server import evaluate, run_federated
from test_client import toy_data


def test_evaluation_weights_last_short_batch_by_examples():
    probabilities = torch.tensor([[0.8, 0.2], [0.25, 0.75], [0.6, 0.4]])
    dataset = torch.utils.data.TensorDataset(probabilities.log(), torch.tensor([0, 1, 1]))
    model = nn.Identity()
    metrics = evaluate(model, DataLoader(dataset, batch_size=2))
    assert math.isclose(metrics["test_accuracy"], 2 / 3)
    assert math.isclose(metrics["test_loss"], -math.log(0.8 * 0.75 * 0.4) / 3, rel_tol=1e-6)
    assert model.training


def test_single_client_fedavg_equals_ordinary_sgd_for_one_round():
    torch.manual_seed(8)
    global_model = nn.Linear(2, 2)
    ordinary_model = deepcopy(global_model)
    dataset = toy_data()
    test_loader = DataLoader(dataset, batch_size=3)
    # Server koristi seed + round * broj_klijenata + client_id = 42 + 1.
    ordinary_loader = DataLoader(dataset, batch_size=2, shuffle=True,
                                generator=torch.Generator().manual_seed(43))
    optimizer = torch.optim.SGD(ordinary_model.parameters(), lr=0.05)
    train_epoch(ordinary_model, ordinary_loader, optimizer)
    history = run_federated(global_model, [dataset], test_loader,
                            rounds=1, batch_size=2, lr=0.05, seed=42)
    assert [row["round"] for row in history] == [0, 1]
    for name, value in global_model.state_dict().items():
        torch.testing.assert_close(value, ordinary_model.state_dict()[name])


def test_all_clients_in_a_round_start_from_same_global_weights(monkeypatch):
    torch.manual_seed(9)
    model = nn.Linear(2, 2)
    partitions = iid_partitions(toy_data(), 2)
    starts = []
    original_local_train = server.local_train

    def observe(global_model, *args, **kwargs):
        starts.append(deepcopy(global_model.state_dict()))
        return original_local_train(global_model, *args, **kwargs)

    monkeypatch.setattr(server, "local_train", observe)
    history = run_federated(model, partitions, DataLoader(toy_data(), batch_size=4),
                            rounds=2, batch_size=2)
    assert len(history) == 3
    for offset in [0, 2]:
        for name in starts[offset]:
            torch.testing.assert_close(starts[offset][name], starts[offset + 1][name],
                                       rtol=0, atol=0)
    assert any(not torch.equal(starts[0][name], starts[2][name]) for name in starts[0])
