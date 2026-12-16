import numpy as np
import torch
from sklearn.decomposition import PCA

from scripts.optimizer_pilot import (
    build_network,
    fit_projection,
    grouped_parts,
    make_optimizers,
    select_threshold,
)


def test_pilot_partitions_keep_groups_together():
    rows = [
        {"filename_group": str(i), "label": "NORMAL" if i % 2 else "PNEUMONIA"}
        for i in range(60)
        for _ in range(2)
    ]
    parts = grouped_parts(rows)
    assert sorted(np.concatenate(parts)) == list(range(len(rows)))
    sets = [{rows[i]["filename_group"] for i in part} for part in parts]
    assert sum(map(len, sets)) == 60


def test_projection_matches_svd_and_uses_only_fit():
    x = np.random.default_rng(42).normal(size=(37, 55)).astype("float32")
    fit = np.arange(30)
    transform = fit_projection(x, fit)
    reference = PCA(n_components=0.95, svd_solver="full").fit(x[fit])
    assert len(transform["scale"]) == reference.n_components_
    np.testing.assert_allclose(transform["mean"], x[fit].mean(0), atol=1e-6)
    basis = transform["basis"]
    expected = reference.components_
    np.testing.assert_allclose(basis.T @ basis, expected.T @ expected, atol=2e-5)
    assert 0.95 <= transform["explained"] <= 1.00001


def test_muon_only_updates_hidden_matrices():
    net = build_network(12)
    opt, aux = make_optimizers(net, "Muon", 0.01)
    hidden = {net[0].weight, net[3].weight}
    assert set(opt.param_groups[0]["params"]) == hidden
    assert set(aux.param_groups[0]["params"]) == set(net.parameters()) - hidden
    originals = [p.detach().clone() for p in net.parameters()]
    net(torch.randn(16, 12)).sum().backward()
    opt.step()
    for p, original in zip(net.parameters(), originals):
        assert torch.isfinite(p).all()
        assert torch.equal(p, original) == (p not in hidden)
    for p in hidden:
        p.grad.zero_()
    opt.step()
    assert all(torch.isfinite(p).all() for p in hidden)


def test_f2_threshold_keeps_tied_scores_together():
    y = np.array([0, 1, 0, 1])
    scores = np.array([0.1, 0.3, 0.3, 0.9])
    assert select_threshold(y, scores) == 0.3


def test_group_bootstrap_respects_duplicates_and_ties():
    from sklearn.metrics import fbeta_score, roc_auc_score

    from scripts.summarize_pilot import bootstrap_metrics

    y = np.array([True, False, False, True, True])
    scores = np.array([0.6, 0.6, 0.8, 0.9, 0.2])
    weights = np.array([[1, 1, 1, 1, 1], [2, 1, 1, 0, 3]])
    actual = bootstrap_metrics(y, scores, 0.6, weights)
    for row, counts in zip(actual, weights):
        labels = np.repeat(y, counts)
        probs = np.repeat(scores, counts)
        np.testing.assert_allclose(
            row, [roc_auc_score(labels, probs), fbeta_score(labels, probs >= 0.6, beta=2)]
        )
