"""
results.py
----------
All output-generation logic:
  - Per-checkpoint CSV logs (per-item and summary)
  - Full debug CSV per dataset (written once at the end of the run)
  - Evolution line plots per metric
  - Excel workbook with colour-coded comparison tables
  - Collapse-ratio / reasoning-tier stacked bar charts
"""

from __future__ import annotations

import json
import os
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils.dataframe import dataframe_to_rows  # noqa: F401

import config

matplotlib.use("Agg")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_json(obj: Any) -> str:
    try:
        return json.dumps(obj, ensure_ascii=False)
    except Exception:
        return str(obj)


def _ensure(*dirs: str) -> None:
    for d in dirs:
        os.makedirs(d, exist_ok=True)


# ---------------------------------------------------------------------------
# Per-checkpoint CSV saving
# ---------------------------------------------------------------------------

def save_checkpoint_csvs(
    checkpoint_num: int,
    checkpoint_dir_name: str,
    result_rows: list[dict],
    active_metric_names: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Write per-item and summary CSVs for one checkpoint.

    Returns (unnorm_summary_df, norm_summary_df) with a ``Checkpoint`` column
    already set, ready to be appended to the global summary list.
    """
    _ensure(config.UNNORM_DIR, config.NORM_DIR)

    unnorm_rows: list[dict] = []
    norm_rows: list[dict] = []

    for row in result_rows:
        wc = row.get("word_count", 0) or 0
        norm_factor = 100.0 / wc if wc > 0 else 0.0

        base = {
            "Dataset": row["dataset"],
            "Status": row["status"],
            "Problem ID": row["pid"],
            "Word Count": wc,
        }

        unnorm_item = dict(base)
        norm_item = dict(base)

        for mname in active_metric_names:
            mdata = row.get("metrics", {}).get(mname, {})
            count = mdata.get("example_count", 0) or 0
            detected = mdata.get("detected", False)
            analysis = mdata.get("reasoning", "")
            examples_str = "; ".join(
                e.get("excerpt", "") for e in mdata.get("examples", []) if isinstance(e, dict)
            )

            unnorm_item[f"{mname}_count"] = count
            unnorm_item[f"{mname}_detected"] = detected
            unnorm_item[f"{mname}_analysis"] = analysis
            unnorm_item[f"{mname}_examples"] = examples_str

            norm_item[f"{mname}_count"] = count * norm_factor
            norm_item[f"{mname}_detected"] = detected
            norm_item[f"{mname}_analysis"] = analysis
            norm_item[f"{mname}_examples"] = examples_str

        unnorm_rows.append(unnorm_item)
        norm_rows.append(norm_item)

    unnorm_df = pd.DataFrame(unnorm_rows)
    norm_df = pd.DataFrame(norm_rows)

    # Aggregation columns: example counts
    count_cols = [f"{m}_count" for m in active_metric_names if f"{m}_count" in unnorm_df.columns]
    # Binary metrics: fraction detected
    detected_cols = [f"{m}_detected" for m in active_metric_names if f"{m}_detected" in unnorm_df.columns]

    def _summarise(df: pd.DataFrame) -> pd.DataFrame:
        agg: dict[str, str] = {c: "mean" for c in count_cols if c in df.columns}
        agg.update({c: "mean" for c in detected_cols if c in df.columns})
        if "Word Count" in df.columns:
            agg["Word Count"] = "mean"
        summary = df.groupby(["Dataset", "Status"]).agg(agg).reset_index()
        summary["Checkpoint"] = checkpoint_num
        return summary

    unnorm_summary = _summarise(unnorm_df)
    norm_summary = _summarise(norm_df)

    for data_df, base_dir, summary_df in [
        (unnorm_df, config.UNNORM_DIR, unnorm_summary),
        (norm_df, config.NORM_DIR, norm_summary),
    ]:
        ckpt_out = os.path.join(base_dir, checkpoint_dir_name)
        _ensure(ckpt_out)
        data_df.to_csv(os.path.join(ckpt_out, "detailed_metrics_log.csv"), index=False)
        summary_df.to_csv(os.path.join(ckpt_out, "summary_metrics.csv"), index=False)

    return unnorm_summary, norm_summary


# ---------------------------------------------------------------------------
# Full debug log (written once at the end across all checkpoints)
# ---------------------------------------------------------------------------

def write_debug_logs(all_results: list[dict]) -> None:
    """
    Write one consolidated CSV per dataset containing every evaluated item
    across all checkpoints.
    """
    _ensure(config.LOG_DIR)

    by_dataset: dict[str, list[dict]] = {}
    for r in all_results:
        ds = r.get("dataset", "unknown")
        by_dataset.setdefault(ds, []).append(r)

    for ds, records in by_dataset.items():
        rows = []
        for rec in records:
            row = {
                "timestamp": rec.get("timestamp"),
                "run_id": rec.get("run_id"),
                "checkpoint": rec.get("checkpoint"),
                "dataset": rec.get("dataset"),
                "problem_id": rec.get("pid"),
                "status": rec.get("status"),
                "true_label": rec.get("true_label"),
                "predicted_label": rec.get("pred_label"),
                "question": rec.get("question"),
                "word_count": rec.get("word_count"),
                "reasoning": rec.get("reasoning"),
            }
            for mname, mdata in (rec.get("metrics") or {}).items():
                row[f"{mname}_type"] = mdata.get("type")
                row[f"{mname}_detected"] = mdata.get("detected")
                row[f"{mname}_example_count"] = mdata.get("example_count")
                row[f"{mname}_analysis"] = mdata.get("reasoning")
                row[f"{mname}_examples"] = _safe_json(mdata.get("examples", []))
            rows.append(row)

        out_path = os.path.join(config.LOG_DIR, f"{ds}_full_debug_{config.RUN_ID}.csv")
        pd.DataFrame(rows).to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"[OK] Debug log → {out_path}  ({len(rows)} rows)")


# ---------------------------------------------------------------------------
# Comparison tables + Excel + evolution plots
# ---------------------------------------------------------------------------

def generate_comparison_tables(base_dir: str, label: str) -> None:
    """Combine per-checkpoint summary CSVs, build Excel workbook and line plots."""
    print(f"\n{'='*60}\nGenerating comparison tables: {label}\n{'='*60}")

    ckpt_dirs = [
        d for d in _glob(os.path.join(base_dir, "checkpoint-*")) if os.path.isdir(d)
    ]
    if not ckpt_dirs:
        print(f"[WARN] No checkpoint-* dirs in {base_dir}")
        return

    frames: list[pd.DataFrame] = []
    for d in ckpt_dirs:
        f = os.path.join(d, "summary_metrics.csv")
        if os.path.exists(f):
            frames.append(pd.read_csv(f))

    if not frames:
        return

    combined = pd.concat(frames, ignore_index=True)
    combined.sort_values(["Dataset", "Checkpoint"], inplace=True)
    combined.to_csv(os.path.join(base_dir, "all_checkpoints_summary.csv"), index=False)

    # Identify metric count columns dynamically
    metric_cols = [c for c in combined.columns if c.endswith("_count")]

    wb = Workbook()
    wb.remove(wb.active)

    for col in metric_cols:
        if "Status" in combined.columns:
            for status in combined["Status"].unique():
                _build_excel_sheet(wb, combined[combined["Status"] == status], col, f"{col[:25]}_{status[:4]}")
                _build_evolution_plot(combined[combined["Status"] == status], col, base_dir, suffix=status.lower())
        else:
            _build_excel_sheet(wb, combined, col, col[:31])
            _build_evolution_plot(combined, col, base_dir)

    if wb.sheetnames:
        path = os.path.join(base_dir, "checkpoint_comparison.xlsx")
        wb.save(path)
        print(f"[OK] Excel → {path}")


def _build_excel_sheet(wb: Workbook, df: pd.DataFrame, metric_col: str, title: str) -> None:
    if metric_col not in df.columns or "Checkpoint" not in df.columns or "Dataset" not in df.columns:
        return
    try:
        pivot = df.pivot_table(index="Checkpoint", columns="Dataset", values=metric_col, aggfunc="mean")
    except Exception:
        return
    if pivot.empty or 0 not in pivot.index:
        return

    baseline = pivot.loc[0]
    diff = pivot.sub(baseline, axis=1)

    ws = wb.create_sheet(title=title[:31])
    ws.cell(1, 1, "Checkpoint").font = Font(bold=True)
    for ci, ds in enumerate(pivot.columns, 2):
        c = ws.cell(1, ci, ds)
        c.font = Font(bold=True)
        c.alignment = Alignment(horizontal="center")

    max_pos = float(diff.max().max() or 1)
    max_neg = float(abs(diff.min().min()) or 1)

    for ri, ckpt in enumerate(pivot.index, 2):
        ws.cell(ri, 1, f"ckpt-{ckpt}").font = Font(bold=True)
        for ci, ds in enumerate(pivot.columns, 2):
            val = pivot.loc[ckpt, ds]
            d = diff.loc[ckpt, ds]
            cell = ws.cell(ri, ci)
            cell.alignment = Alignment(horizontal="center")
            if pd.isna(val):
                cell.value = "N/A"
                continue
            cell.value = f"{val:.3f}" if ckpt == 0 else f"{val:.3f} ({d:+.3f})"
            if ckpt != 0 and not pd.isna(d):
                if d > 0:
                    g = int(150 + 105 * min(d / max_pos, 1))
                    cell.fill = PatternFill(start_color=f"00{g:02X}00", end_color=f"00{g:02X}00", fill_type="solid")
                elif d < 0:
                    r = int(150 + 105 * min(abs(d) / max_neg, 1))
                    cell.fill = PatternFill(start_color=f"{r:02X}0000", end_color=f"{r:02X}0000", fill_type="solid")


def _build_evolution_plot(df: pd.DataFrame, metric_col: str, base_dir: str, suffix: str = "") -> None:
    if metric_col not in df.columns:
        return
    try:
        pivot = df.pivot_table(index="Checkpoint", columns="Dataset", values=metric_col, aggfunc="mean")
    except Exception:
        return
    if pivot.empty:
        return

    fig, ax = plt.subplots(figsize=(12, 6))
    for ds in pivot.columns:
        ax.plot(pivot.index, pivot[ds], marker="o", label=ds, linewidth=2)
    ax.set_xlabel("Checkpoint")
    ax.set_ylabel(metric_col)
    ax.set_title(f"{metric_col} – evolution across checkpoints" + (f" ({suffix})" if suffix else ""))
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    fname = f"evolution_{metric_col}{'_' + suffix if suffix else ''}.png"
    plt.savefig(os.path.join(base_dir, fname), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Reasoning-tier / collapse-ratio stacked bar chart
# ---------------------------------------------------------------------------

def generate_tier_plots(base_dir: str) -> None:
    """
    Produce a stacked bar chart per dataset showing the distribution of
    reasoning complexity tiers across checkpoints.

    Tiers are derived from the counting metrics present in the data:
        1. Collapsed      – no examples from any counting metric
        2. Elimination    – at least one neg_constraint example, no branchiness
        3. Exploration    – at least one branchiness example
    """
    import glob as _glob_mod
    log_files = _glob_mod.glob(os.path.join(base_dir, "checkpoint-*", "detailed_metrics_log.csv"))
    if not log_files:
        return

    frames: list[pd.DataFrame] = []
    for path in log_files:
        try:
            ckpt_num = int(os.path.basename(os.path.dirname(path)).split("-")[-1])
            df = pd.read_csv(path)
            df["Checkpoint"] = ckpt_num
            frames.append(df)
        except Exception:
            continue

    if not frames:
        return

    full = pd.concat(frames, ignore_index=True)

    branch_col = "branchiness_count" if "branchiness_count" in full.columns else None
    neg_col = "neg_constraint_count" if "neg_constraint_count" in full.columns else None

    def _tier(row: pd.Series) -> str:
        b = row.get(branch_col, 0) or 0 if branch_col else 0
        n = row.get(neg_col, 0) or 0 if neg_col else 0
        if b >= 3:
            return "3b. Heavy Exploration (branch≥3)"
        if b > 0:
            return "3a. Light Exploration (branch≥1)"
        if n >= 2:
            return "2b. Rigorous Elimination (neg≥2)"
        if n > 0:
            return "2a. Simple Elimination (neg=1)"
        return "1. Collapsed (no markers)"

    full["Tier"] = full.apply(_tier, axis=1)

    tier_order = [
        "1. Collapsed (no markers)",
        "2a. Simple Elimination (neg=1)",
        "2b. Rigorous Elimination (neg≥2)",
        "3a. Light Exploration (branch≥1)",
        "3b. Heavy Exploration (branch≥3)",
    ]
    colors = ["#d62728", "#ff7b00", "#fde802", "#74c476", "#006d2c"]

    for ds in full["Dataset"].unique():
        ds_df = full[full["Dataset"] == ds]
        counts = ds_df.groupby(["Checkpoint", "Tier"]).size().unstack(fill_value=0)
        pct = counts.div(counts.sum(axis=1), axis=0) * 100
        for t in tier_order:
            if t not in pct.columns:
                pct[t] = 0
        pct = pct[tier_order]

        fig, ax = plt.subplots(figsize=(10, 6))
        pct.plot(kind="bar", stacked=True, ax=ax, color=colors, width=0.75, edgecolor="black", linewidth=0.4)
        ax.set_title(f"Reasoning Tier Distribution – {ds}", fontsize=13, fontweight="bold")
        ax.set_xlabel("Checkpoint")
        ax.set_ylabel("% of items")
        ax.legend(title="Tier", bbox_to_anchor=(1.02, 1), loc="upper left")
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        plt.xticks(rotation=0)
        for container in ax.containers:
            labels = [f"{v.get_height():.1f}%" if v.get_height() > 5 else "" for v in container]
            ax.bar_label(container, labels=labels, label_type="center", color="white", fontsize=8, fontweight="bold")
        plt.tight_layout()
        path = os.path.join(base_dir, f"tier_distribution_{ds}.png")
        plt.savefig(path, dpi=150)
        plt.close(fig)
        print(f"[OK] Tier plot → {path}")


# ---------------------------------------------------------------------------
# Convenience
# ---------------------------------------------------------------------------

def _glob(pattern: str) -> list[str]:
    import glob as _g
    return _g.glob(pattern)
