"""Unit check: the sync-free loss variants (multihead.sync_free) equal the original ones; lazy metrics match."""

import torch

from avex.training.metrics_tracker import MetricsTracker
from avex.training.multihead_strategy import index_set_bce, index_set_ce, multihot_ce

torch.manual_seed(0)
B, C, K = 16, 50, 3
for trial in range(4):
    logits = torch.randn(B, C, requires_grad=True)
    tgt = torch.randint(-1, C, (B, K))
    active = torch.rand(B, K) < 0.7
    active[:, 0] = True
    if trial == 3:
        tgt[:] = -1
    cv = active & (tgt >= 0)
    for fn, kw in ((index_set_ce, {}), (index_set_bce, {}), (index_set_bce, {"negative": torch.rand(B) < 0.2})):
        for rule in ("any", "all"):
            a = fn(logits, tgt, cv, active, rule, **kw)
            (ga,) = torch.autograd.grad(a[0], logits)
            b = fn(logits, tgt, cv, active, rule, nosync=True, **kw)
            (gb,) = torch.autograd.grad(b[0], logits)
            assert torch.allclose(a[0], b[0], atol=1e-6), (fn.__name__, a[0], b[0])
            assert torch.allclose(ga, gb, atol=1e-7), fn.__name__
            assert torch.equal(a[1], b[1]) and torch.allclose(a[2].float(), b[2].float()), fn.__name__
    mh = (torch.rand(B, C) < 0.05).float()
    v = torch.rand(B) < 0.6
    a = multihot_ce(logits, mh, v)
    b = multihot_ce(logits, mh, v, nosync=True)
    assert torch.allclose(a[0], b[0], atol=1e-6) and torch.allclose(a[1].float(), b[1].float())
print("loss equivalence ok")
res = []
for lazy in (False, True):
    mt = MetricsTracker(["accuracy"], training_mode="multihead")
    mt.lazy = lazy
    for i in range(3):
        mt.update_batch_metrics(
            torch.tensor(1.0 + i), torch.tensor(0.5) * 4 if lazy else 2.0, 4, {"loss_x": torch.tensor(2.0) if lazy else 2.0}
        )
    res.append((mt.get_batch_metrics(), mt.get_component_metrics()))
    print(lazy, res[-1])
assert res[0] == res[1], res
print("metrics ok")
