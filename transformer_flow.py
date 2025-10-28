"""
adapted from https://github.com/apple/ml-tarflow/tree/main
"""
import abc
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class Permutation(nn.Module, metaclass=abc.ABCMeta):

    def __init__(self, seq_length: int):
        super().__init__()
        self.seq_length = seq_length

    @abc.abstractmethod
    def forward(self, x: Tensor, dim: int = 1, inverse: bool = False) -> Tensor:
        ...


class PermutationIdentity(Permutation):
    def forward(self, x: Tensor, dim: int = 1, inverse: bool = False) -> Tensor:
        return x


class PermutationFlip(Permutation):
    def forward(self, x: Tensor, dim: int = 1, inverse: bool = False) -> Tensor:
        return x.flip(dims=[dim])


class Attention(nn.Module):

    def __init__(self, input_dim: int, head_dim: int):
        assert input_dim % head_dim == 0

        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.qkv = nn.Linear(input_dim, input_dim * 3)
        self.proj = nn.Linear(input_dim, input_dim)
        self.num_heads = input_dim // head_dim
        self.sqrt_scale = head_dim ** (-0.25)
        self.sample = False
        self.k_cache: dict[str, list[Tensor]] = {'cond': [], 'uncond': []}
        self.v_cache: dict[str, list[Tensor]] = {'cond': [], 'uncond': []}

    def forward(
        self,
        x: Tensor,
        mask: Tensor | None = None,
        which_cache: str = 'cond'
    ) -> Tensor:
        """
        """
        B, T, C = x.size()
        x = self.norm(x.float()).type(x.dtype)
        q, k, v = self.qkv(x).reshape(B, T, 3 * self.num_heads, -1).transpose(1, 2).chunk(3, dim=1)  # (b, h, t, d)

        if self.sample:
            self.k_cache[which_cache].append(k)
            self.v_cache[which_cache].append(v)
            k = torch.cat(self.k_cache[which_cache], dim=2) # note that sequence dimension is now 2
            v = torch.cat(self.v_cache[which_cache], dim=2)

        scale = self.sqrt_scale**2
        if mask is not None:
            mask = mask.bool()
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)
        x = x.transpose(1, 2).reshape(B, T, C)
        x = self.proj(x)
        return x


class MLP(nn.Module):
    def __init__(self, embed_dim: int, expansion: int):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        self.main = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * expansion),
            nn.GELU(),
            nn.Linear(embed_dim * expansion, embed_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.main(self.norm(x.float()).type(x.dtype))


class AttentionBlock(nn.Module):
    def __init__(self, embed_dim: int, head_dim: int, expansion: int = 4):
        super().__init__()
        self.attention = Attention(embed_dim, head_dim)
        self.mlp = MLP(embed_dim, expansion)

    def forward(
        self,
        x: Tensor,
        attn_mask: Tensor | None = None,
        which_cache: str = 'cond'
    ) -> Tensor:
        x = x + self.attention(x, attn_mask, which_cache)
        x = x + self.mlp(x)
        return x


class MetaBlock(nn.Module):
    attn_mask: Tensor

    def __init__(
        self,
        input_dim: int,
        input_len: int,
        embed_dim: int,
        permutation: Permutation,
        num_layers: int = 1,
        head_dim: int = 64,
        expansion: int = 4,
        num_classes: int = 0,
    ):
        super().__init__()
        self.proj_in = nn.Linear(input_dim, embed_dim)
        self.pos_embed = nn.Parameter(torch.randn(input_len, embed_dim) * 1e-2)
        self.class_embed = nn.Parameter(torch.randn(num_classes, 1, embed_dim) * 1e-2)
        self.attn_blocks = nn.ModuleList([
            AttentionBlock(embed_dim, head_dim, expansion)
            for _ in range(num_layers)
        ])
        output_dim = input_dim * 2
        self.proj_out = nn.Linear(embed_dim, output_dim)
        self.proj_out.weight.data.fill_(0.0)
        self.permutation = permutation
        self.register_buffer(name='attn_mask', tensor=torch.tril(torch.ones(input_len, input_len)))

    def forward(self, x: Tensor, y: Tensor | None = None) -> tuple[Tensor, Tensor]:
        x = self.permutation(x)
        pos_embed = self.permutation(self.pos_embed, dim=0)

        x_in = x

        x = self.proj_in(x) + pos_embed

        if y is None:
            c = self.class_embed.mean(dim=0)
        else:
            if (y < 0).any():
                m = (y < 0).float().view(-1, 1, 1)
                c = (1 - m) * self.class_embed[y] + m * self.class_embed.mean(dim=0)
            else:
                c = self.class_embed[y]
        x = x + c

        for block in self.attn_blocks:
            x = block(x, self.attn_mask)

        x = self.proj_out(x)

        x = torch.cat(
            tensors=[
                torch.zeros_like(x[:, :1]),
                x[:, :-1]
            ],
            dim=1,
        )

        xa, xb = x.chunk(2, dim=-1)

        scale = xa.float().neg().exp().type(xa.dtype)

        x = (x_in - xb) * scale
        x = self.permutation(x, inverse=True)
        logdet = -xa.mean(dim=[1, 2])
        return x, logdet

    def reverse_step(
        self,
        x: Tensor,
        pos_embed: Tensor,
        i: int,
        y: Tensor | None = None,
        which_cache: str = 'cond',
    ) -> tuple[Tensor, Tensor]:
        """
        Args:
            x: (b, T, d)
            pos_embed: (T, d)
            i: current time step
            y: (b,) or None
            which_cache: 'cond' or 'uncond'
        Returns:
            xa: (b, 1, d/2)
            xb: (b, 1, d/2)
        """
        x_in = x[:, i : i + 1]  # get i-th patch but keep the sequence dimension
        x = self.proj_in(x_in) + pos_embed[i : i + 1]
        if y is None:
            c = + self.class_embed.mean(dim=0)
        else:
            c = self.class_embed[y]
        x = x + c

        for block in self.attn_blocks:
            x = block(x, which_cache=which_cache)  # here we use kv caching, so no attn_mask
        x = self.proj_out(x)

        xa, xb = x.chunk(2, dim=-1)
        return xa, xb

    def set_sample_mode(self, flag: bool = True):
        for m in self.modules():
            if isinstance(m, Attention):
                m.sample = flag
                m.k_cache = {'cond': [], 'uncond': []}
                m.v_cache = {'cond': [], 'uncond': []}

    def reverse(
        self,
        x: Tensor,
        y: Tensor | None,
        guidance: float = 0,
        annealed_guidance: bool = False,
    ) -> Tensor:
        """
        """
        x = self.permutation(x)
        pos_embed = self.permutation(self.pos_embed, dim=0)
        self.set_sample_mode(True)
        T = x.size(1)
        for i in range(x.size(1) - 1):
            za, zb = self.reverse_step(x=x, pos_embed=pos_embed, i=i, y=y, which_cache='cond')

            if guidance > 0:
                za_u, zb_u = self.reverse_step(x=x, pos_embed=pos_embed, i=i, y=None, which_cache='uncond')

                if annealed_guidance:
                    g = (i + 1) / (T - 1) * guidance
                else:
                    g = guidance

                za = za + g * (za - za_u)
                zb = zb + g * (zb - zb_u)

            scale = za[:, 0].float().exp().type(za.dtype)  # get rid of the sequence dimension
            x[:, i + 1] = x[:, i + 1] * scale + zb[:, 0]
        self.set_sample_mode(False)
        return self.permutation(x, inverse=True)


class Model(nn.Module):

    def __init__(
        self,
        input_dim: int,
        input_len: int,
        embed_dim: int,
        num_blocks: int,
        layers_per_block: int,
        num_classes: int,
    ):
        super().__init__()
        permutations = [
            PermutationIdentity(input_len),
            PermutationFlip(input_len),
        ]

        block_list = []
        for block_idx in range(num_blocks):
            block_list.append(
                MetaBlock(
                    input_dim=input_dim,
                    embed_dim=embed_dim,
                    input_len=input_len,
                    permutation=permutations[block_idx % 2],
                    num_layers=layers_per_block,
                    num_classes=num_classes,
                )
            )
        self.block_list = nn.ModuleList(block_list)

    def forward(
        self,
        x: Tensor,
        y: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        sum_logdet = torch.zeros((), device=x.device)
        for block in self.block_list:
            x, logdet = block(x, y)
            sum_logdet = sum_logdet + logdet
        return x, sum_logdet

    def get_loss(self, z: Tensor, sum_logdet: Tensor):
        return 0.5 * z.pow(2).mean() - sum_logdet.mean()

    def reverse(
        self,
        x: Tensor,
        y: Tensor | None,
        guidance: float = 0,
        annealed_guidance: bool = False,
    ) -> Tensor | list[Tensor]:
        for block in reversed(self.block_list):
            x = block.reverse(x, y, guidance, annealed_guidance)
        return x
