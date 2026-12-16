import numpy as np
import pytest
import torch

from scripts.study import choose, inner, network, optimizers, probability, verify_order


def test_paired_indices():
    rows = [
        {
            "filename_group": str(i // 2),
            "label": str(i // 2 % 2),
            "split": "train" if i < 100 else "test",
        }
        for i in range(120)
    ]
    train, tune = inner(rows)
    assert set(train // 2).isdisjoint(tune // 2)
    assert sorted([*train, *tune]) == list(range(100))


@pytest.mark.parametrize("kind", ["MLP", "TabM"])
def test_hidden(kind):
    model = network(kind, 17, 0.2)
    mu, aux = optimizers(model, "Muon", 0.01)
    weights = set(mu.param_groups[0]["params"])
    assert len(weights) == 2
    assert {tuple(p.shape) for p in weights} == {(128, 17), (128, 128)}
    assert weights.isdisjoint(aux.param_groups[0]["params"])
    assert weights.union(aux.param_groups[0]["params"]) == set(model.parameters())
    logits = model(torch.randn(5, 17))
    assert probability(logits).shape == (5,)
    assert torch.allclose(probability(logits), logits.reshape(5, -1).sigmoid().mean(1))


def test_index_reconciliation():
    rows = [{"sha256": "b"}, {"sha256": "a"}]
    assert verify_order(rows, ["a", "b"]) == [1, 0]
    with pytest.raises(ValueError):
        verify_order(rows, ["a"])


def test_selection_only_uses_validation():
    candidates = {
        "a": {"val": {"f2": 0.97, "specificity": 0.88}, "test": {"f2": 1}},
        "b": {"val": {"f2": 0.98, "specificity": 0.8}, "test": {"f2": 0}},
    }
    assert choose(candidates) == "b"


def test_probability_is_not_sigmoid_of_average():
    logits = torch.tensor([[[1.0], [5.0]]])
    assert not np.isclose(probability(logits).item(), logits.mean().sigmoid().item())
