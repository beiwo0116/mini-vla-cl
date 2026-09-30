import torch
from torch import Tensor, nn

from mini_vla_cl.config import EMBED_DIM, N_ACTIONS


class FusionPolicy(nn.Module):
    def __init__(
        self,
        embed_dim: int = EMBED_DIM,
        hidden: int = 256,
        n_actions: int = N_ACTIONS,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, image_emb: Tensor, text_emb: Tensor) -> Tensor:
        x = torch.cat([image_emb, text_emb], dim=-1)
        return self.net(x)


class RgbLangPolicy(nn.Module):
    """Trainable conv tower on MiniGrid RGB + frozen CLIP text embedding."""

    uses_rgb = True

    def __init__(
        self,
        text_dim: int = EMBED_DIM,
        hidden: int = 256,
        n_actions: int = N_ACTIONS,
    ) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.head = nn.Sequential(
            nn.Linear(64 * 4 * 4 + text_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, rgb: Tensor, text_emb: Tensor) -> Tensor:
        if rgb.dtype != torch.float32:
            x = rgb.float() / 255.0
        else:
            x = rgb
        if x.ndim == 4 and x.shape[-1] == 3:
            x = x.permute(0, 3, 1, 2)
        vis = self.cnn(x).flatten(1)
        return self.head(torch.cat([vis, text_emb], dim=-1))
