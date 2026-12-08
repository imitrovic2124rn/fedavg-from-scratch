from copy import deepcopy

import torch
from torch import nn
from torch.utils.data import TensorDataset

from client import local_train


def toy_data():
    return TensorDataset(
        torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 0.0]]),
        torch.tensor([0, 1, 0, 1]),
    )


def test_local_training_does_not_change_global_model():
    torch.manual_seed(10)
    global_model = nn.Linear(2, 2)
    global_model.eval()
    before = deepcopy(global_model.state_dict())
    state, count = local_train(global_model, toy_data(), batch_size=2, lr=0.1)
    assert count == 4
    assert not global_model.training
    for name, tensor in global_model.state_dict().items():
        torch.testing.assert_close(tensor, before[name], rtol=0, atol=0)
        assert tensor.data_ptr() != state[name].data_ptr()
        assert tensor.grad_fn is None
    assert all(parameter.grad is None for parameter in global_model.parameters())
    assert any(not torch.equal(state[name], before[name]) for name in state)


def test_previous_client_does_not_affect_next_client():
    torch.manual_seed(20)
    global_model = nn.Linear(2, 2)
    clean_copy = deepcopy(global_model)
    local_train(global_model, toy_data(), epochs=3, lr=0.2, seed=100)
    actual, _ = local_train(global_model, toy_data(), lr=0.05, seed=7)
    expected, _ = local_train(clean_copy, toy_data(), lr=0.05, seed=7)
    for name in actual:
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)
