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


class FiLMBlock(nn.Module):
    """Feature-wise Linear Modulation conditioned on frozen text embeddings."""

    def __init__(self, text_dim: int, channels: int) -> None:
        super().__init__()
        self.proj = nn.Linear(text_dim, channels * 2)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, feat: Tensor, text_emb: Tensor) -> Tensor:
        gamma, beta = self.proj(text_emb).chunk(2, dim=-1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return feat * (1.0 + gamma) + beta


class RgbLangPolicy(nn.Module):
    """Trainable conv tower with FiLM language conditioning on MiniGrid RGB."""

    uses_rgb = True

    def __init__(
        self,
        text_dim: int = EMBED_DIM,
        hidden: int = 256,
        n_actions: int = N_ACTIONS,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.ReLU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 64),
        )
        self.film1 = FiLMBlock(text_dim, 64)
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=3, padding=0),
            nn.GroupNorm(8, 64),
        )
        self.film2 = FiLMBlock(text_dim, 64)
        self.conv4 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, 32),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d((7, 7))
        self.act = nn.ReLU()
        self.head = nn.Sequential(
            nn.Linear(32 * 7 * 7 + text_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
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
        h = self.conv1(x)
        h = self.act(self.film1(self.conv2(h), text_emb))
        h = self.act(self.film2(self.conv3(h), text_emb))
        vis = self.pool(self.conv4(h)).flatten(1)
        return self.head(torch.cat([vis, text_emb], dim=-1))
