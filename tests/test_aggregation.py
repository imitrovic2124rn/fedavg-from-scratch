from copy import deepcopy

import pytest
import torch

from server import aggregate


def test_weighted_average_manual_example():
    # n1=1, n2=3: [2,4] * 1/4 + [10,12] * 3/4 = [8,10].
    first = {"weight": torch.tensor([2.0, 4.0]), "bias": torch.tensor(-2.0)}
    second = {"weight": torch.tensor([10.0, 12.0]), "bias": torch.tensor(6.0)}
    result = aggregate([(first, 1), (second, 3)])
    torch.testing.assert_close(result["weight"], torch.tensor([8.0, 10.0]))
    torch.testing.assert_close(result["bias"], torch.tensor(4.0))


def test_single_client_returns_same_values_as_independent_copy():
    state = {"weight": torch.tensor([[1.0, -3.0], [2.0, 4.0]])}
    result = aggregate([(state, 57)])
    torch.testing.assert_close(result["weight"], state["weight"])
    assert result["weight"].data_ptr() != state["weight"].data_ptr()
    result["weight"].zero_()
    assert state["weight"][0, 0].item() == 1.0


def test_different_partition_sizes_are_not_equal_client_weights():
    updates = [({"w": torch.tensor([value])}, count)
               for value, count in [(1.0, 2), (5.0, 3), (9.0, 5)]]
    # (1*2 + 5*3 + 9*5) / 10 = 6.2, a ne (1+5+9)/3 = 5.
    torch.testing.assert_close(aggregate(updates)["w"], torch.tensor([6.2]))


def test_aggregation_does_not_mutate_clients_or_keep_shared_storage():
    updates = [({"w": torch.tensor([2.0, 3.0])}, 2),
               ({"w": torch.tensor([4.0, 7.0])}, 5)]
    before = deepcopy(updates)
    result = aggregate(updates)
    for (state, _), (saved, _) in zip(updates, before):
        torch.testing.assert_close(state["w"], saved["w"])
        assert result["w"].data_ptr() != state["w"].data_ptr()


@pytest.mark.parametrize("count", [0, -1, 1.5, True])
def test_invalid_counts_are_rejected(count):
    with pytest.raises(ValueError):
        aggregate([({"w": torch.tensor([1.0])}, count)])


@pytest.mark.parametrize("updates", [
    [],
    [({}, 1)],
    [({"w": torch.tensor([1.0])}, 1), ({"other": torch.tensor([2.0])}, 1)],
    [({"w": torch.tensor([1.0])}, 1), ({"w": torch.tensor([2.0, 3.0])}, 1)],
    [({"w": torch.tensor([1])}, 1)],
    [({"w": torch.tensor([float("nan")])}, 1)],
])
def test_invalid_states_are_rejected(updates):
    with pytest.raises(ValueError):
        aggregate(updates)
