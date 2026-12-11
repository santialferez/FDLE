"""Small Transformer models, datasets and lab utilities for Session 5."""

import math
import socket
import time
from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F


def load_holmes():
    """Return the excerpt, character encoder/decoder and vocabulary size."""
    corpus = (Path(__file__).with_name("data") / "holmes_mini.txt").read_bytes().decode("utf-8")
    alphabet = sorted(set(corpus))
    stoi = {char: i for i, char in enumerate(alphabet)}

    def encode(text):
        return [stoi[char] for char in text]

    def decode(ids):
        return "".join(alphabet[i] for i in ids)

    return corpus, encode, decode, len(alphabet)


def garments(n, seed):
    """Offline proxy: ten geometric silhouettes with jitter and pixel noise."""
    rng = torch.Generator().manual_seed(seed)
    y = torch.arange(n) % 10
    order = torch.randperm(n, generator=rng)
    y = y[order]
    axis = torch.arange(28) - 13.5
    cy, cx = torch.meshgrid(axis, axis, indexing="ij")
    dx, dy = torch.randint(-2, 3, (2, n, 1, 1), generator=rng)
    x, row = cx - dx, cy - dy
    label = y[:, None, None]
    width = 4 + label.remainder(5)
    body = (x.abs() <= width) & (row >= -7) & (row <= 8)
    sleeves = (x.abs() <= width + 3) & (row >= -8) & (row <= -3 + label.remainder(3))
    collar = (x.abs() <= 2 + label.remainder(2)) & (row < -5)
    pockets = (x.abs() >= 3) & (row >= 2 + label.div(5, rounding_mode="floor")) & (row <= 4)
    fabric = (body | sleeves) & ~collar & ~(pockets & (label >= 5))
    pixels = (0.8 * fabric + 0.14 * torch.rand(n, 28, 28, generator=rng)).unsqueeze(1)
    return pixels, y


_VISION_NAMES = ("FashionMNIST", "MNIST", "KMNIST")
_KANA = ("o", "ki", "su", "tsu", "na", "ha", "ma", "ya", "re", "wo")


def load_vision_subset(name="FashionMNIST", fast=False, data_dir="./data"):
    """Return seeded (images, labels) splits, label names and the actual dataset name.

    Images are float tensors in [0, 1] with shape (N, 1, 28, 28). The quick
    trial uses 800/200 images; the full trial uses 4,000/1,000. If the dataset
    cannot be loaded, generate similarly shaped synthetic splits offline.
    """
    if name not in _VISION_NAMES:
        raise ValueError(f"Choose one of {_VISION_NAMES}; got {name!r}.")

    n_train, n_val = (800, 200) if fast else (4000, 1000)
    timeout = socket.getdefaulttimeout()
    try:
        from torchvision import datasets

        dataset_cls = getattr(datasets, name)
        if name == "FashionMNIST":
            class FashionMNIST(dataset_cls):
                mirrors = [
                    "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
                ]

            dataset_cls = FashionMNIST

        socket.setdefaulttimeout(15)
        train = dataset_cls(data_dir, train=True, download=True)
        val = dataset_cls(data_dir, train=False, download=True)
    except (ImportError, OSError, RuntimeError) as error:
        print(f"{name} unavailable ({type(error).__name__}).")
        return (garments(n_train, 42), garments(n_val, 43),
                [f"Shape {i}" for i in range(10)], "synthetic geometric garments")
    finally:
        socket.setdefaulttimeout(timeout)

    def subset(dataset, n, seed):
        indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[:n]
        return dataset.data[indices, None].float() / 255, dataset.targets[indices]

    class_names = _KANA if name == "KMNIST" else train.classes
    return subset(train, n_train, 42), subset(val, n_val, 43), list(class_names), name


@contextmanager
def _training_seed(device, seed=42):
    """Match the CPU reference and seed CUDA without forcing deterministic kernels."""
    torch.manual_seed(seed)
    if torch.device(device).type == "cuda":
        torch.cuda.manual_seed_all(seed)
        yield
        return

    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def scaled_dot_product_attention(Q, K, V, mask=None):
    # From (B, T, D) to (B, h, T, d_k) after projection.
    d_k = Q.size(-1)
    scores = Q @ K.transpose(-2, -1)  # (B, h, Tq, Tk)
    scores = scores / math.sqrt(d_k)
    if mask is not None:               # True blocks a key
        scores = scores.masked_fill(mask, -torch.inf)
    # Normalize each query across the keys.
    A = scores.softmax(dim=-1)         # (B, h, Tq, Tk)
    # V has shape (B, h, Tk, d_v).
    Z = A @ V                          # (B, h, Tq, d_v)
    return Z, A


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        if num_heads < 1 or d_model % num_heads:
            raise ValueError("num_heads must divide d_model")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x, key_padding_mask=None, return_weights=False):
        B, T, D = x.shape

        def split_heads(projected):
            # (B, T, D) → (B, h, T, d_k)
            return projected.reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        Q = split_heads(self.q_proj(x))                     # (B, h, T, d_k)
        K = split_heads(self.k_proj(x))                     # (B, h, T, d_k)
        V = split_heads(self.v_proj(x))                     # (B, h, T, d_k)
        mask = None if key_padding_mask is None else key_padding_mask[:, None, None, :]
        Z, A = scaled_dot_product_attention(Q, K, V, mask)  # (B, h, T, d_k)
        # Concatenate the heads: (B, h, T, d_k) → (B, T, D).
        merged = Z.transpose(1, 2).reshape(B, T, D)
        output = self.out_proj(merged)
        return (output, A) if return_weights else output


class EncoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, num_heads)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(),
                                 nn.Linear(d_ff, d_model))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask=None):      # (B, T, D)
        x = x + self.drop(self.attn(self.norm1(x), key_padding_mask))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


def _subsequent_mask(size, device):
    """Boolean keep mask with shape (size, size)."""
    future = torch.ones(size, size, dtype=torch.bool, device=device).triu(diagonal=1)
    return ~future


def _causal_attention(Q, K, V):
    scores = (Q @ K.transpose(-2, -1)) / math.sqrt(Q.size(-1))
    keep = _subsequent_mask(Q.size(-2), Q.device)
    scores = scores.masked_fill(~keep, float("-inf"))
    weights = scores.softmax(dim=-1)
    return weights @ V, weights


class CausalSelfAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)

    def forward(self, x, past=None):
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.heads, D // self.heads)
        Q, K, V = qkv.permute(2, 0, 3, 1, 4)
        if past is None:
            mixed, _ = _causal_attention(Q, K, V)
        else:
            assert T == 1, "Cached decode takes one new token at a time."
            K = torch.cat((past[0], K), dim=-2)
            V = torch.cat((past[1], V), dim=-2)
            scores = (Q @ K.transpose(-2, -1)) / math.sqrt(Q.size(-1))
            mixed = scores.softmax(dim=-1) @ V
        return self.out(mixed.transpose(1, 2).reshape(B, T, D)), (K, V)


class TinyGPTBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.attn = CausalSelfAttention(width, heads)
        self.ffn = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(),
                                 nn.Linear(4 * width, width))

    def forward(self, x, past=None):
        update, present = self.attn(self.norm1(x), past)
        x = x + update
        x = x + self.ffn(self.norm2(x))
        return x, present


class TinyGPT(nn.Module):
    block_size = 64  # Training context. Sinusoidal positions can extend at inference.

    def __init__(self, vocab_size, width=64, heads=4, depth=2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, width)
        frequencies = torch.exp(torch.arange(0, width, 2) * (-math.log(10000) / width))
        self.register_buffer("frequencies", frequencies)
        self.blocks = nn.ModuleList(TinyGPTBlock(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab_size)

    def forward(self, x):
        inputs, targets = x[:, :-1], x[:, 1:]
        logits, _ = self.decode_tokens(inputs)
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss

    def decode_tokens(self, tokens, cache=None):
        offset = 0 if cache is None else cache[0][0].size(-2)
        positions = torch.arange(offset, offset + tokens.size(1), device=tokens.device)
        angles = positions[:, None] * self.frequencies
        pos = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)
        x = self.embed(tokens) + pos
        present = []
        for i, block in enumerate(self.blocks):
            x, kv = block(x, None if cache is None else cache[i])
            present.append(kv)
        return self.head(self.norm(x)), present


def text_batch(split, batch_size, rng, device, block_size=TinyGPT.block_size):
    """Draw (batch_size, block_size + 1) windows for next-token training."""
    starts = torch.randint(len(split) - block_size, (batch_size, 1), generator=rng)
    return split[starts + torch.arange(block_size + 1)].to(device)


def fit_tiny_gpt(gpt, corpus, encode, device, fast=False):
    """Fit the supplied model on the first 90% of the corpus, then evaluate it."""
    encoded = torch.tensor(encode(corpus), dtype=torch.long)
    cut = int(0.9 * len(encoded))
    train_text, val_text = encoded[:cut], encoded[cut:]
    train_rng = torch.Generator().manual_seed(42)
    val_rng = torch.Generator().manual_seed(43)
    optimizer = torch.optim.AdamW(gpt.parameters(), lr=0.003)
    steps = 35 if fast else 500
    train_window = []
    gpt.to(device).train()
    with _training_seed(device):
        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            _, loss = gpt(text_batch(train_text, 12, train_rng, device, gpt.block_size))
            loss.backward()
            optimizer.step()
            train_window.append(loss.detach())
            if (step + 1) % (steps // 5) == 0:
                recent_loss = torch.stack(train_window[-20:]).mean().item()
                print(f"step {step + 1:3d} · train cross-entropy {recent_loss:.4f}")

        gpt.eval()
        with torch.no_grad():
            losses = [gpt(text_batch(val_text, 12, val_rng, device, gpt.block_size))[1]
                      for _ in range(10)]
            val_loss = torch.stack(losses).mean().item()
    train_loss = torch.stack(train_window[-20:]).mean().item()
    return train_loss, val_loss, math.exp(val_loss)


@torch.inference_mode()
def generate_greedy(model, prompt, steps, use_cache, device):
    """Return full IDs, per-step logits and synchronized step times in ms."""
    ids, cache = prompt.to(device), None
    _sync(device)
    elapsed, scores = [], []
    for _ in range(steps):
        start = time.perf_counter()
        inputs = ids[:, -1:] if use_cache and cache is not None else ids
        logits, present = model.decode_tokens(inputs, cache)
        cache = present if use_cache else None
        last = logits[:, -1, :]
        ids = torch.cat((ids, last.argmax(dim=-1, keepdim=True)), dim=-1)
        scores.append(last)
        _sync(device)
        elapsed.append(1000 * (time.perf_counter() - start))
    return ids, torch.stack(scores), elapsed


@torch.inference_mode()
def benchmark_kv_cache(model, prompt, device, fast=False):
    """Return median uncached and cached runs, each over the same token budget."""
    steps = 64 if fast else 128
    model.eval()
    for use_cache in (False, True):
        generate_greedy(model, prompt, 3, use_cache, device)

    # Alternate which implementation goes first to reduce timing-order effects.
    runs = {False: [], True: []}
    for order in [(False, True), (True, False), (False, True)]:
        for use_cache in order:
            runs[use_cache].append(generate_greedy(model, prompt, steps, use_cache, device))
    plain, cached = (sorted(runs[mode], key=lambda run: sum(run[2]))[1] for mode in runs)
    return plain, cached, steps


def gemma_cache_gb(batch=1, context=4000):
    """Estimate the full BF16 KV cache for Gemma 2 9B in decimal GB."""
    # Batch × context × layers × KV heads × head width × K/V × bytes per value.
    return batch * context * 42 * 8 * 256 * 2 * 2 / 1e9


def plot_causal_weights(weights):
    """Show attention weights for the first batch item and first head."""
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    heatmap = ax.imshow(weights[0, 0].detach().cpu(), vmin=0, vmax=1, cmap="Blues")
    ax.set(xlabel="Key position", ylabel="Query position",
           xticks=range(weights.size(-1)), yticks=range(weights.size(-2)))
    fig.colorbar(heatmap, ax=ax, label="Attention weight")
    fig.tight_layout()
    plt.show()
    return fig


def plot_kv_latency(plain, cached, steps):
    """Show the sliding median of cached and uncached step times."""
    fig, ax = plt.subplots(figsize=(7, 3))
    for label, run in [("Full prefix", plain), ("KV cache", cached)]:
        smoothed = torch.tensor(run[2]).unfold(0, 8, 1).median(dim=-1).values
        ax.plot(range(8, steps + 1), smoothed, label=label)
    ax.set(xlabel="Generated token", ylabel="Latency (ms)", title="Sliding 8-step median")
    ax.legend()
    fig.tight_layout()
    plt.show()
    return fig


class PatchEmbedding(nn.Module):
    """Project disjoint patches and add learned class and position embeddings."""

    def __init__(self, patch, width, image_size=28):
        super().__init__()
        if image_size % patch:
            raise ValueError("Patch size must divide the image size.")
        self.grid = image_size // patch
        self.proj = nn.Conv2d(1, width, kernel_size=patch, stride=patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, width))
        self.pos_embed = nn.Parameter(torch.randn(1, self.grid**2 + 1, width) * 0.02)

    def forward(self, x, patch_order=None):
        tokens = self.proj(x).flatten(2).transpose(1, 2)
        if patch_order is not None:
            tokens = tokens.gather(1, patch_order[..., None].expand_as(tokens))
        cls = self.cls_token.expand(x.size(0), -1, -1)
        return torch.cat((cls, tokens), dim=1) + self.pos_embed


def fit_vit(model_cls_or_fn, train_images, device, patch=7, pooling="cls",
            augment=False, fast=False):
    """Train a MiniViT-compatible constructor and return the model and seconds."""
    with _training_seed(device):
        model = model_cls_or_fn(patch=patch, pooling=pooling).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
        shuffle_rng = torch.Generator().manual_seed(42)
        shift_rng = torch.Generator().manual_seed(43)
        inputs, labels = train_images
        epochs = 2 if fast else 6
        _sync(device)
        start = time.perf_counter()
        for epoch in range(epochs):
            model.train()
            order = torch.randperm(len(labels), generator=shuffle_rng)
            for indices in order.split(96):
                x, y = inputs[indices].to(device), labels[indices].to(device)
                if augment:
                    dy, dx = torch.randint(-3, 4, (2,), generator=shift_rng).tolist()
                    x = torch.roll(x, shifts=(dy, dx), dims=(-2, -1))
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(x), y)
                loss.backward()
                optimizer.step()
            if (epoch + 1) == epochs:
                print(f"P={patch} · last training batch cross-entropy {loss.item():.4f}")
        _sync(device)
        return model.eval(), time.perf_counter() - start


@torch.inference_mode()
def validate_vit(model, val_images, device, transform="clean"):
    """Return accuracy and predictions on clean, patch-shuffled or shifted images."""
    if transform not in ("clean", "shuffle", "shift"):
        raise ValueError(f"Unknown vision transform: {transform!r}.")
    model.eval()
    images, labels = val_images
    preds = []
    rng = torch.Generator().manual_seed(44)
    n_patches = model.patch_embed.grid ** 2
    for x in images.split(128):
        order = None
        if transform == "shuffle":
            order = torch.rand(len(x), n_patches, generator=rng).argsort(dim=1).to(device)
        elif transform == "shift":
            x = torch.roll(x, shifts=3, dims=-1)
        preds.append(model(x.to(device), patch_order=order).argmax(dim=-1).cpu())
    preds = torch.cat(preds)
    return (preds == labels).double().mean().item(), preds


@torch.inference_mode()
def plot_vit_examples(model, val_images, preds, class_names, device):
    """Show a mistake and a correct example with final-layer [CLS] weights."""
    images, labels = val_images
    correct = (preds == labels).nonzero().flatten()
    wrong = (preds != labels).nonzero().flatten()
    examples = [("Correct", correct), ("Mistake", wrong)]
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.2))
    for ax, (kind, indices) in zip(axes, examples):
        ax.axis("off")
        if len(indices) == 0:
            ax.set_title(f"No {kind.lower()} example in this run")
            continue
        i = indices[0].item()
        ax.imshow(images[i, 0], cmap="gray")
        ax.set_title(f"{kind}: {class_names[preds[i]]}\nTrue: {class_names[labels[i]]}")
        if kind == "Correct":
            model.eval()
            tokens = model.blocks[:-1](model.patch_embed(images[i:i + 1].to(device)))
            last = model.blocks[-1]
            _, weights = last.attn(last.norm1(tokens), return_weights=True)
            grid = model.patch_embed.grid
            attention = weights[0, :, 0, 1:].mean(dim=0).cpu().reshape(grid, grid)
            overlay = ax.imshow(attention, extent=(-0.5, 27.5, 27.5, -0.5),
                                interpolation="nearest", cmap="magma", alpha=0.55)
            for boundary in range(28 // grid, 28, 28 // grid):
                ax.axhline(boundary - 0.5, color="white", lw=0.5, alpha=0.6)
                ax.axvline(boundary - 0.5, color="white", lw=0.5, alpha=0.6)
            fig.colorbar(overlay, ax=ax, shrink=0.7, label="Mean [CLS] attention")
    fig.tight_layout()
    plt.show()
    return fig
