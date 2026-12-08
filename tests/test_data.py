import pytest
import torch
from torch.utils.data import TensorDataset

from data import iid_partitions


def dataset():
    return TensorDataset(torch.arange(11).float().reshape(-1, 1), torch.arange(11))


@pytest.mark.parametrize("sizes", [None, [1, 3, 7]])
def test_partitions_cover_train_set_exactly_once(sizes):
    partitions = iid_partitions(dataset(), 3, seed=42, client_sizes=sizes)
    indices = [index for partition in partitions for index in partition.indices]
    assert sorted(indices) == list(range(11))
    assert len(indices) == len(set(indices))
    assert [len(p) for p in partitions] == (sizes or [4, 4, 3])


def test_partition_seed_is_reproducible():
    a = iid_partitions(dataset(), 3, seed=1)
    b = iid_partitions(dataset(), 3, seed=1)
    c = iid_partitions(dataset(), 3, seed=2)
    assert [p.indices for p in a] == [p.indices for p in b]
    assert [p.indices for p in a] != [p.indices for p in c]


@pytest.mark.parametrize("sizes", [[0, 4, 7], [1, 2, 3], [5, 6]])
def test_invalid_partition_sizes_are_rejected(sizes):
    with pytest.raises(ValueError):
        iid_partitions(dataset(), 3, client_sizes=sizes)
