"""P4 · Gráficas a partir de summary.csv / runs.jsonl.

TODO(P4): una figura por pregunta de investigación:
  - TTFT vs prompt_tokens, con y sin prefix caching.
  - KV cache teórico vs memoria GPU medida, en función de top_k * chunk_size.
  - Accuracy / faithfulness vs chunk_size para cada top_k (con y sin reranker).
  - Accuracy vs ratio de compresión.
"""
from __future__ import annotations

from pathlib import Path


def plot_xy(summary_csv: str | Path, x: str, y: str, hue: str | None = None, out: str | Path | None = None):
    import matplotlib.pyplot as plt
    import pandas as pd

    df = pd.read_csv(summary_csv)
    fig, ax = plt.subplots(figsize=(6, 4))
    groups = df.groupby(hue) if hue else [(None, df)]
    for name, g in groups:
        g = g.sort_values(x)
        ax.plot(g[x], g[y], marker="o", label=f"{hue}={name}" if hue else None)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    if hue:
        ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = out or Path(summary_csv).with_name(f"{y}_vs_{x}.png")
    fig.savefig(out, dpi=150)
    return out
