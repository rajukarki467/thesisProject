"""Shared loading, summary, and plotting helpers for experiment notebooks (04-10)."""

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.run_context import VARIANT_INPUT_DIMS, method_dir_name, resolve_eval_run_dir

DATASETS = ("standard", "pantomkins")
ALPHAS = (0.1, 0.5, 1.0)


def resolve_project_root(default="/home/raju/thesisProject") -> Path:
    cwd = Path.cwd().resolve()
    root = cwd.parent if cwd.name == "notebooks" else cwd
    if not (root / "src").is_dir():
        root = Path(default).resolve()
    return root


def _resolve_alpha_exp_dir(alpha_dir: Path, resolved_seed: int | None) -> Path:
    if (alpha_dir / "logs").is_dir() or (alpha_dir / "checkpoints").is_dir() or resolved_seed is None:
        return alpha_dir
    return alpha_dir / f"seed_{resolved_seed}"


def resolve_notebook_run(
    project_root: Path,
    run_id: str | None = None,
    variant: str | None = None,
    seed: int | None = None,
) -> tuple[str, dict[str, Path], str, int | None]:
    """Resolve `results/` (or one `runs/<RUN_ID>/`) and unambiguous `(variant, seed)` for notebooks."""
    explicit_run_id = run_id or os.environ.get("RUN_ID", "").strip() or None
    if explicit_run_id is not None:
        rid, run_paths = resolve_eval_run_dir(project_root, run_id=explicit_run_id)
    else:
        direct_results = Path(project_root) / "results"
        has_direct = direct_results.is_dir() and any(
            (direct_results / v).is_dir() for v in VARIANT_INPUT_DIMS
        )
        if has_direct:
            rid = "results"
            run_paths = {
                "results_dir": direct_results,
                "plots_dir": direct_results,
                "partitions_dir": Path(project_root) / "data" / "partitions_variants",
            }
        else:
            rid, run_paths = resolve_eval_run_dir(project_root, run_id=None)

    results_dir = run_paths["results_dir"]
    if not results_dir.is_dir():
        raise FileNotFoundError(f"No results directory in {rid}: {results_dir}")

    variants = sorted(
        p.name for p in results_dir.iterdir()
        if p.is_dir() and p.name in VARIANT_INPUT_DIMS
    )
    if not variants:
        raise FileNotFoundError(f"No variant directories under {results_dir}")
    if variant is None:
        if len(variants) > 1:
            raise ValueError(
                f"Multiple variants found in RUN_ID={rid}: {variants}. "
                "Set VARIANT explicitly to avoid mixing runs."
            )
        selected_variant = variants[0]
    else:
        selected_variant = variant

    var_dir = results_dir / selected_variant
    seeds_set: set[int] = set()
    for p in var_dir.glob("*/*/alpha_*/seed_*"):
        if p.is_dir() and p.name.startswith("seed_"):
            try:
                seeds_set.add(int(p.name.split("_", 1)[1]))
            except ValueError:
                pass
    for meta_p in var_dir.glob("*/*/alpha_*/logs/experiment_metadata.json"):
        if meta_p.is_file() and meta_p.stat().st_size > 0:
            try:
                s_val = json.loads(meta_p.read_text(encoding="utf-8")).get("seed")
                if s_val is not None:
                    seeds_set.add(int(s_val))
            except Exception:
                pass
    seeds = sorted(seeds_set)
    if seed is None and len(seeds) > 1:
        raise ValueError(
            f"Multiple seeds found under {var_dir}: {seeds}. "
            "Set SEED explicitly to avoid mixing runs."
        )
    selected_seed = seed if seed is not None else (seeds[0] if seeds else None)
    return rid, run_paths, selected_variant, selected_seed


def experiment_dir(
    project_root: Path,
    dataset: str,
    model_name: str,
    algorithm: str,
    alpha: float,
    run_id: str | None = None,
    variant: str | None = None,
    seed: int | None = None,
) -> Path:
    _, run_paths, resolved_variant, resolved_seed = resolve_notebook_run(
        project_root, run_id=run_id, variant=variant, seed=seed
    )
    alpha_dir = (
        run_paths["results_dir"]
        / resolved_variant
        / dataset
        / method_dir_name(model_name, algorithm)
        / f"alpha_{alpha}"
    )
    return _resolve_alpha_exp_dir(alpha_dir, resolved_seed)


def find_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for name in candidates:
        if name in df.columns:
            return name
    return None


def load_model_experiments(
    project_root: Path,
    model_name: str,
    algorithm: str,
    run_id: str | None = None,
    variant: str | None = None,
    seed: int | None = None,
) -> tuple[dict, pd.DataFrame]:
    """Load all dataset/alpha artifacts for a (model, algorithm) pair within `results/` or one RUN_ID."""
    rid, run_paths, resolved_variant, resolved_seed = resolve_notebook_run(
        project_root, run_id=run_id, variant=variant, seed=seed
    )
    print(f"RUN_ID={rid} | variant={resolved_variant} | seed={resolved_seed}")

    results = {}
    summary_rows = []
    required = [
        "logs/round_metrics.csv",
        "logs/client_metrics.csv",
        "logs/experiment_metadata.json",
        "communication/communication_metrics.csv",
        "checkpoints/best_model.pt",
    ]

    for ds in DATASETS:
        for alpha in ALPHAS:
            alpha_dir = (
                run_paths["results_dir"]
                / resolved_variant
                / ds
                / method_dir_name(model_name, algorithm)
                / f"alpha_{alpha}"
            )
            exp_dir = _resolve_alpha_exp_dir(alpha_dir, resolved_seed)
            ok = all((exp_dir / rel).is_file() for rel in required)
            print(f"{'DONE   ' if ok else 'MISSING'}  {ds:10s} | alpha={alpha} | {exp_dir}")

            entry = {"path": exp_dir}
            for key, rel in [
                ("round_metrics", "logs/round_metrics.csv"),
                ("client_metrics", "logs/client_metrics.csv"),
                ("client_summary", "logs/client_summary.csv"),
                ("system_metrics", "logs/system_metrics.csv"),
                ("communication", "communication/communication_metrics.csv"),
                ("confusion_matrix", "logs/confusion_matrix.csv"),
                ("metadata", "logs/experiment_metadata.json"),
                ("test_metrics", "logs/test_metrics.json"),
            ]:
                p = exp_dir / rel
                if p.is_file() and p.stat().st_size > 0:
                    entry[key] = pd.read_csv(p) if p.suffix == ".csv" else json.loads(p.read_text())
            results[(ds, alpha)] = entry

            rm = entry.get("round_metrics")
            comm = entry.get("communication")
            meta = entry.get("metadata", {})
            test = entry.get("test_metrics") or meta.get("test_metrics") or {}

            row = {
                "dataset": ds,
                "alpha": alpha,
                "rounds": len(rm) if rm is not None else 0,
                "best_train_acc": np.nan,
                "best_val_acc": np.nan,
                "best_val_loss": np.nan,
                "test_acc": test.get("accuracy", np.nan),
                "test_loss": test.get("loss", np.nan),
                "f1_macro": meta.get("f1_macro", test.get("f1_macro", np.nan)),
                "total_comm_mb": meta.get("total_communication_mb", np.nan),
                "total_train_time_s": meta.get("total_training_time_seconds", np.nan),
                "inference_latency_ms": meta.get("inference_latency_ms", np.nan),
                "mean_client_power_w": meta.get("mean_client_power_watts", np.nan),
                "total_energy_j": meta.get("total_energy_joules", np.nan),
            }
            if rm is not None and not rm.empty:
                tr_acc = find_column(rm, ["global_train_accuracy", "mean_train_accuracy"])
                va_acc = find_column(rm, ["validation_accuracy", "val_accuracy"])
                va_loss = find_column(rm, ["validation_loss", "val_loss"])
                if tr_acc:
                    row["best_train_acc"] = float(rm[tr_acc].max())
                if va_acc:
                    row["best_val_acc"] = float(rm[va_acc].max())
                if va_loss:
                    row["best_val_loss"] = float(rm[va_loss].min())
            if pd.isna(row["total_comm_mb"]) and comm is not None and not comm.empty:
                if "total_bytes" in comm.columns:
                    row["total_comm_mb"] = float(comm["total_bytes"].sum()) / (1024 ** 2)
                elif "total_mb" in comm.columns:
                    row["total_comm_mb"] = float(comm["total_mb"].sum())
            summary_rows.append(row)

    return results, pd.DataFrame(summary_rows)


def plot_train_val_curves(results: dict, title_prefix: str):
    """Plot Train & Validation Accuracy and Loss across datasets and alphas."""
    fig, axes = plt.subplots(2, len(DATASETS), figsize=(7 * len(DATASETS), 9), squeeze=False)
    for col_idx, ds in enumerate(DATASETS):
        ax_acc, ax_loss = axes[0, col_idx], axes[1, col_idx]
        for alpha in ALPHAS:
            rm = results.get((ds, alpha), {}).get("round_metrics")
            if rm is None or rm.empty:
                continue
            rounds = rm["round"] if "round" in rm.columns else np.arange(1, len(rm) + 1)
            va_acc = find_column(rm, ["validation_accuracy", "val_accuracy"])
            tr_acc = find_column(rm, ["global_train_accuracy", "mean_train_accuracy"])
            va_loss = find_column(rm, ["validation_loss", "val_loss"])
            tr_loss = find_column(rm, ["global_train_loss", "mean_train_loss"])

            if va_acc:
                ax_acc.plot(rounds, rm[va_acc], marker="o", label=f"Val (a={alpha})")
            if tr_acc:
                ax_acc.plot(rounds, rm[tr_acc], linestyle="--", alpha=0.7, label=f"Train (a={alpha})")
            if va_loss:
                ax_loss.plot(rounds, rm[va_loss], marker="s", label=f"Val (a={alpha})")
            if tr_loss:
                ax_loss.plot(rounds, rm[tr_loss], linestyle="--", alpha=0.7, label=f"Train (a={alpha})")

        ax_acc.set_title(f"{title_prefix} — {ds} Accuracy")
        ax_acc.set_xlabel("Round")
        ax_acc.set_ylabel("Accuracy")
        ax_loss.set_title(f"{title_prefix} — {ds} Loss")
        ax_loss.set_xlabel("Round")
        ax_loss.set_ylabel("Loss")
        for ax in (ax_acc, ax_loss):
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=8, ncol=2)
            ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()


def plot_system_and_comm_curves(results: dict, title_prefix: str):
    """Plot cumulative communication, round execution time, and simulated energy across rounds."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
    for (ds, alpha), entry in results.items():
        rm = entry.get("round_metrics")
        comm = entry.get("communication")
        sys_df = entry.get("system_metrics")
        label = f"{ds}, a={alpha}"

        if comm is not None and not comm.empty:
            x = comm["round"] if "round" in comm.columns else np.arange(1, len(comm) + 1)
            if "cumulative_mb" in comm.columns:
                y_comm = comm["cumulative_mb"]
            elif "total_mb" in comm.columns:
                y_comm = comm["total_mb"].cumsum()
            elif "total_bytes" in comm.columns:
                y_comm = comm["total_bytes"].cumsum() / (1024 ** 2)
            else:
                y_comm = None
            if y_comm is not None:
                axes[0].plot(x, y_comm, marker=".", label=label)

        if rm is not None and not rm.empty:
            x = rm["round"] if "round" in rm.columns else np.arange(1, len(rm) + 1)
            t_col = find_column(rm, ["round_time_seconds", "round_wall_clock_time_seconds"])
            if t_col:
                axes[1].plot(x, rm[t_col], marker=".", label=label)

        if sys_df is not None and not sys_df.empty and "cumulative_energy_joules" in sys_df.columns:
            axes[2].plot(sys_df["round"], sys_df["cumulative_energy_joules"], marker=".", label=label)

    for ax, title, ylabel in [
        (axes[0], f"{title_prefix}: Cumulative Communication", "Cumulative MB"),
        (axes[1], f"{title_prefix}: Round Execution Time", "Seconds"),
        (axes[2], f"{title_prefix}: Cumulative Simulated Energy", "Joules (J)"),
    ]:
        ax.set_title(title)
        ax.set_xlabel("Round")
        ax.set_ylabel(ylabel)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    plt.show()


def plot_client_breakdown(results: dict, title_prefix: str, alpha: float = 0.5):
    """Plot per-client train/val accuracy, train time, communication, latency & power at `alpha`."""
    for ds in DATASETS:
        cs = results.get((ds, alpha), {}).get("client_summary")
        if cs is None or cs.empty:
            print(f"No client_summary.csv for {ds} alpha={alpha} yet (re-run training to populate).")
            continue
        x = np.arange(len(cs))
        labels = [f"C{c}" for c in cs["client_id"]]
        fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))

        w = 0.35
        axes[0].bar(x - w / 2, cs["avg_train_accuracy"], w, label="Train Acc")
        axes[0].bar(x + w / 2, cs["avg_validation_accuracy"], w, label="Val Acc")
        axes[0].set_title(f"{ds} (a={alpha}): Client Accuracy")
        axes[0].set_ylim(0, 1.05)
        axes[0].legend(fontsize=8)

        axes[1].bar(x, cs["avg_training_time_seconds"], color="#4C72B0")
        axes[1].set_title(f"{ds} (a={alpha}): Client Train Time (s)")

        axes[2].bar(x, cs["avg_total_client_latency_seconds"], color="#8172B3")
        axes[2].set_title(f"{ds} (a={alpha}): Client Latency (s)")

        axes[3].bar(x, cs["avg_simulated_power_watts"], color="#DD8452")
        axes[3].set_title(f"{ds} (a={alpha}): Client Sim Power (W)")

        for ax in axes:
            ax.set_xticks(x)
            ax.set_xticklabels(labels)
            ax.grid(axis="y", alpha=0.3)
        fig.suptitle(f"{title_prefix} — Per-Client Breakdown ({ds}, alpha={alpha})", fontsize=13)
        fig.tight_layout()
        plt.show()


def plot_client_comm_wait_capacity(results: dict, title_prefix: str, alpha: float = 0.5):
    """Visualize client uplink/downlink time, straggler idle wait time, and processing capacity."""
    for ds in DATASETS:
        cs = results.get((ds, alpha), {}).get("client_summary")
        if cs is None or cs.empty:
            continue
        if "avg_idle_wait_time_seconds" not in cs.columns or "avg_download_time_seconds" not in cs.columns:
            print(f"No wait/uplink-downlink columns for {ds} alpha={alpha} yet (re-run training to populate).")
            continue

        x = np.arange(len(cs))
        labels = [f"C{c}" for c in cs["client_id"]]
        dl = cs["avg_download_time_seconds"].values
        tr = cs["avg_training_time_seconds"].values
        ul = cs["avg_upload_time_seconds"].values
        rtt = cs["avg_rtt_latency_seconds"].values if "avg_rtt_latency_seconds" in cs.columns else np.zeros_like(dl)
        wt = cs["avg_idle_wait_time_seconds"].values

        fig, axes = plt.subplots(1, 3, figsize=(19, 4.8))

        # 1. Synchronization timeline showing who waits vs straggler
        y_pos = np.arange(len(cs))
        axes[0].barh(y_pos, dl, label="Downlink (s)", color="#4C72B0")
        axes[0].barh(y_pos, tr, left=dl, label="Train/Process (s)", color="#C44E52")
        axes[0].barh(y_pos, ul, left=dl + tr, label="Uplink (s)", color="#55A868")
        axes[0].barh(y_pos, rtt, left=dl + tr + ul, label="Net RTT (s)", color="#8172B3")
        axes[0].barh(y_pos, wt, left=dl + tr + ul + rtt, label="Idle Wait (s)", color="#CCCCCC", hatch="//", edgecolor="#666666")
        barrier = (dl + tr + ul + rtt + wt).max() if len(dl) else 0.0
        axes[0].axvline(barrier, color="black", linestyle="--", linewidth=1.2, label=f"Sync Barrier ({barrier:.3f}s)")
        axes[0].set_yticks(y_pos)
        axes[0].set_yticklabels(labels)
        axes[0].invert_yaxis()
        axes[0].set_xlabel("Seconds per Round")
        axes[0].set_title(f"{ds} (a={alpha}): Timeline & Straggler Wait")
        axes[0].legend(fontsize=7, loc="lower right")
        axes[0].grid(axis="x", alpha=0.3)

        # 2. Downlink vs Uplink communication time
        w = 0.35
        axes[1].bar(x - w / 2, dl, w, label="Downlink (s)", color="#4C72B0")
        axes[1].bar(x + w / 2, ul, w, label="Uplink (s)", color="#55A868")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(labels)
        axes[1].set_ylabel("Seconds")
        axes[1].set_title(f"{ds} (a={alpha}): Downlink vs Uplink Time")
        axes[1].legend(fontsize=8)
        axes[1].grid(axis="y", alpha=0.3)

        # 3. Processing throughput & device power/capacity
        ax_tp = axes[2]
        ax_pw = ax_tp.twinx()
        if "avg_throughput_samples_per_sec" in cs.columns:
            ax_tp.bar(x - 0.18, cs["avg_throughput_samples_per_sec"], 0.36, label="Throughput (samples/s)", color="#64B5CD")
        ax_pw.bar(x + 0.18, cs["avg_simulated_power_watts"], 0.36, label="Avg Power (W)", color="#DD8452")
        if "device_capacity_watts" in cs.columns:
            ax_pw.plot(x, cs["device_capacity_watts"], color="#8C564B", linestyle="--", marker="o", label="Capacity TDP (W)")
        ax_tp.set_xticks(x)
        ax_tp.set_xticklabels(labels)
        ax_tp.set_ylabel("Throughput (samples/s)")
        ax_pw.set_ylabel("Power / Capacity (W)")
        ax_tp.set_title(f"{ds} (a={alpha}): Processing Capacity & Power")
        ax_tp.grid(axis="y", alpha=0.3)
        l1, lb1 = ax_tp.get_legend_handles_labels()
        l2, lb2 = ax_pw.get_legend_handles_labels()
        ax_tp.legend(l1 + l2, lb1 + lb2, fontsize=7, loc="upper right")

        fig.suptitle(f"{title_prefix} — Client Uplink/Downlink, Wait Time & Processing Capacity ({ds}, alpha={alpha})", fontsize=13)
        fig.tight_layout()
        plt.show()
