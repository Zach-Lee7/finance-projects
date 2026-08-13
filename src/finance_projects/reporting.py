from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from finance_projects import REPORTS


def ensure_reports() -> Path:
    REPORTS.mkdir(parents=True, exist_ok=True)
    return REPORTS


def savefig(name: str) -> Path:
    path = ensure_reports() / name
    plt.tight_layout()
    plt.savefig(path, dpi=140, bbox_inches="tight")
    plt.close()
    return path


def write_markdown(name: str, body: str) -> Path:
    path = ensure_reports() / name
    ensure_reports()
    path.write_text(body.strip() + "\n", encoding="utf-8")
    return path


def df_to_md(df: pd.DataFrame, floatfmt: str = "{:.4g}") -> str:
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(["index", *cols]) + " |"
    sep = "| " + " | ".join(["---"] * (len(cols) + 1)) + " |"
    lines = [header, sep]
    for idx, row in df.iterrows():
        cells = [str(idx)]
        for v in row.tolist():
            if isinstance(v, float):
                cells.append(floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
