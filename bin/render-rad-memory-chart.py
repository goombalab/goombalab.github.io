"""Regenerate the memory chart for the Retrieval-Aware Distillation post."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


def render(output):
    max_tokens = 12_000
    head_size = 64

    def state_kib(ssm_heads, state_size):
        return ssm_heads * head_size * state_size * 2 / 1024

    def kv_kib_per_token(kv_heads):
        return kv_heads * head_size * 4 / 1024

    standard_state = state_kib(384, 64)
    standard_kv = kv_kib_per_token(32)
    retrieval_state = state_kib(492, 8)
    retrieval_kv = kv_kib_per_token(10)
    architectures = [
        ("Pure Transformer", 0, kv_kib_per_token(128), "#1f77b4"),
        ("Standard Hybrid (25%)", standard_state, standard_kv, "#ff7f0e"),
        ("Retrieval-Aware Hybrid (2%)", retrieval_state, retrieval_kv, "#2ca02c"),
    ]

    fig, ax = plt.subplots(figsize=(10, 6), dpi=100, facecolor="white")
    for name, state, kv, color in architectures:
        ax.plot([0, max_tokens], [state, state + kv * max_tokens],
                label=name, color=color, linewidth=2)

    budget = 20_000
    start = (budget - standard_state) / standard_kv
    end = (budget - retrieval_state) / retrieval_kv
    ax.annotate("", xy=(end, budget), xytext=(start, budget),
                arrowprops={"arrowstyle": "<->", "color": "#555", "linestyle": "--"})
    ax.text((start + end) / 2, budget + 2_500,
            f"~{end / start:.0f}× longer sequences,\nsame memory usage",
            ha="center", va="bottom", color="#444")

    ax.set(
        title="Memory Usage vs. Sequence Length",
        xlabel="Sequence length (tokens)",
        ylabel="Memory usage (KiB)",
        xlim=(0, max_tokens),
        ylim=(0, 105_000),
    )
    ax.xaxis.set_major_locator(MultipleLocator(2_000))
    ax.yaxis.set_major_locator(MultipleLocator(20_000))
    ax.set_axisbelow(True)
    ax.grid(linestyle="--", linewidth=0.7, alpha=0.6)
    ax.legend(loc="lower right")
    fig.tight_layout(pad=1.5)
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    default_output = (
        Path(__file__).resolve().parents[1]
        / "assets/img/2026-04-15-retrieval-aware-distillation/memory-footprint.png"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=default_output)
    render(parser.parse_args().output)
