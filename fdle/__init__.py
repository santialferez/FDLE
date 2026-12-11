"""Course helpers for Foundations of Deep Learning for Engineering."""

from .eval import bootstrap_ci, classification_metrics, cross_validate
from .text import SimpleVocab, make_text_loaders, tokenize
from .train import ResultsTable, count_params, evaluate, fit, get_device, set_seed
from .transformers import (
    CausalSelfAttention, EncoderBlock, MultiHeadSelfAttention, PatchEmbedding, TinyGPT,
    TinyGPTBlock, benchmark_kv_cache, fit_tiny_gpt, fit_vit, garments, gemma_cache_gb,
    generate_greedy, load_holmes, load_vision_subset, plot_causal_weights, plot_kv_latency,
    plot_vit_examples, scaled_dot_product_attention, text_batch, validate_vit,
)
from .viz import plot_confusion, plot_cv_scores, plot_history, show_source

__all__ = [
    "set_seed", "get_device", "count_params", "evaluate", "fit", "ResultsTable",
    "cross_validate", "bootstrap_ci", "classification_metrics",
    "plot_history", "plot_cv_scores", "plot_confusion", "show_source",
    "tokenize", "SimpleVocab", "make_text_loaders",
    "load_holmes", "load_vision_subset", "garments", "scaled_dot_product_attention",
    "MultiHeadSelfAttention", "EncoderBlock", "CausalSelfAttention", "TinyGPTBlock",
    "TinyGPT", "text_batch", "fit_tiny_gpt", "generate_greedy", "benchmark_kv_cache",
    "gemma_cache_gb", "plot_causal_weights", "plot_kv_latency", "PatchEmbedding",
    "fit_vit", "validate_vit", "plot_vit_examples",
]
