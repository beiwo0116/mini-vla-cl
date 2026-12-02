import numpy as np
import torch

from mini_vla_cl.data.cache import EmbeddedTransition
from mini_vla_cl.model.policy import FusionPolicy, RgbLangPolicy
from mini_vla_cl.train.bc import train_one_epoch


def _row(action: int) -> EmbeddedTransition:
    return EmbeddedTransition(
        image_emb=np.random.RandomState(0).randn(512).astype(np.float32),
        text_emb=np.random.RandomState(1).randn(512).astype(np.float32),
        action=action,
        skill_id="goto",
    )


def _rgb_row(action: int, seed: int) -> EmbeddedTransition:
    rng = np.random.RandomState(seed)
    return EmbeddedTransition(
        image_emb=np.zeros(512, dtype=np.float32),
        text_emb=rng.randn(512).astype(np.float32),
        action=action,
        skill_id="pickup",
        rgb=rng.randint(0, 256, size=(84, 84, 3), dtype=np.uint8),
    )


def test_one_epoch_loss_decreases():
    torch.manual_seed(0)
    rows = [_row(i % 7) for i in range(64)]
    policy = FusionPolicy()
    opt = torch.optim.Adam(policy.parameters(), lr=1e-3)
    loss1 = train_one_epoch(policy, rows, opt, batch_size=16, device="cpu")
    loss2 = train_one_epoch(policy, rows, opt, batch_size=16, device="cpu")
    assert loss2 < loss1


def test_rgb_lang_policy_film_loss_decreases():
    torch.manual_seed(0)
    rows = [_rgb_row(i % 4, seed=i) for i in range(32)]
    policy = RgbLangPolicy()
    opt = torch.optim.Adam(policy.parameters(), lr=1e-3)
    loss1 = train_one_epoch(policy, rows, opt, batch_size=8, device="cpu")
    loss2 = train_one_epoch(policy, rows, opt, batch_size=8, device="cpu")
    assert loss2 < loss1
    assert policy.film1.proj.weight.grad is not None
    assert policy.film2.proj.weight.grad is not None
