"""Reanalyze stored pools. No new embeddings and no new consensus fits.

The outcome is consensus fidelity minus the fidelity of the embedding a
prespecified unsupervised rule would have returned. Latent scores are
outcomes only.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
OUT = RESULTS / "checkpoint10" / "diagnostic"


def _rule(frame: pd.DataFrame, name: str) -> pd.Series:
    hit = frame.loc[frame["rule"].eq(name)]
    if hit.empty:
        raise KeyError(name)
    return hit.iloc[0]


def _num(row: pd.Series, column: str) -> float:
    if column not in row.index:
        return float("nan")
    value = row[column]
    if pd.isna(value):
        return float("nan")
    return float(value)


def _col(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(float("nan"), index=frame.index)
    return frame[column]


def trained_pools() -> pd.DataFrame:
    rows = []
    for path in sorted((RESULTS / "checkpoint9" / "cross_objective").glob("*/seed*/consensus.csv")):
        consensus = pd.read_csv(path)
        candidates = pd.read_csv(path.with_name("candidates.csv"))
        diversity = pd.read_csv(path.with_name("diversity_summary.csv"))
        best = _rule(consensus, "best_trust")
        full = _rule(consensus, "full_comds")
        quality = _rule(consensus, "full_quality")
        fixed = _rule(consensus, "fixed_objective_comds")
        local = _rule(consensus, "full_locomds")
        between = diversity.loc[diversity["relation"].eq("between_config")].iloc[0]
        within = diversity.loc[diversity["relation"].eq("within_config")]
        within_row = within.iloc[0] if len(within) else None
        comparable = candidates.loc[candidates["loss_comparable"].astype(bool)]
        spans = comparable.groupby("config_id")["native_loss"].agg(lambda s: (s.max() - s.min()) / max(abs(s.min()), 1e-8))
        trust = candidates["trustworthiness"]
        rows.append(
            {
                "study": "checkpoint9",
                "pool": f"{path.parts[-3]}/{path.parts[-2]}",
                "family": "trained",
                "n": int(len(candidates)),
                "trust_max": float(trust.max()),
                "trust_gap": float(trust.max() - trust.min()),
                "trust_std": float(trust.std()),
                "near_best_fraction": float((trust >= trust.max() - 0.02).mean()),
                "widest_loss_span": float(spans.max()) if len(spans) else 0.0,
                "within_overlap": float(within_row["overlap_k15"]) if within_row is not None else float("nan"),
                "between_overlap": float(between["overlap_k15"]),
                "within_global": float(within_row["global_disagreement"]) if within_row is not None else float("nan"),
                "between_global": float(between["global_disagreement"]),
                "between_local": float(between["local_disagreement"]),
                "between_rank": float(between["rank_correlation"]),
                "best_balanced": _num(best, "intrinsic_triplet_balanced"),
                "full_balanced": _num(full, "intrinsic_triplet_balanced"),
                "quality_balanced": _num(quality, "intrinsic_triplet_balanced"),
                "fixed_balanced": _num(fixed, "intrinsic_triplet_balanced"),
                "locomds_balanced": _num(local, "intrinsic_triplet_balanced"),
                "oracle_balanced": float(_col(candidates, "intrinsic_triplet_balanced").max()),
                "best_trust": _num(best, "trustworthiness"),
                "full_trust": _num(full, "trustworthiness"),
                "quality_trust": _num(quality, "trustworthiness"),
                "best_purity": _num(best, "eval_label_purity"),
                "full_purity": _num(full, "eval_label_purity"),
                "best_height": _num(best, "height_triplet_accuracy"),
                "full_height": _num(full, "height_triplet_accuracy"),
                "oracle_height": float(_col(candidates, "height_triplet_accuracy").max()),
                "best_preservation_k30": float(candidates.loc[candidates["trustworthiness"].idxmax(), "preservation_k30"]),
                "full_preservation_k30": _num(full, "preservation_k30"),
            }
        )
    for dataset in ("s_curve", "swiss", "digits"):
        root = RESULTS / "checkpoint8" / "natural_diversity" / dataset
        consensus = pd.read_csv(root / "consensus.csv")
        candidates = pd.read_csv(root / "candidates.csv")
        regime = pd.read_csv(root / "regime.csv").iloc[0]
        methods = pd.read_csv(root / "method_summary.csv")
        best = _rule(consensus, "best_trust")
        full = _rule(consensus, "unrestricted")
        primary = candidates.loc[candidates["primary"].astype(bool)] if "primary" in candidates.columns else candidates
        trust = primary["trustworthiness"]
        rows.append(
            {
                "study": "checkpoint8",
                "pool": dataset,
                "family": "trained",
                "n": int(len(primary)),
                "trust_max": float(trust.max()),
                "trust_gap": float(trust.max() - trust.min()),
                "trust_std": float(trust.std()),
                "near_best_fraction": float((trust >= trust.max() - 0.02).mean()),
                "widest_loss_span": float(methods["span"].max()),
                "within_overlap": float(regime["within_overlap"]),
                "between_overlap": float(regime["between_overlap"]),
                "within_global": float(regime["within_disagreement"]),
                "between_global": float(regime["between_disagreement"]),
                "between_local": float("nan"),
                "between_rank": float("nan"),
                "best_balanced": _num(best, "intrinsic_triplet_balanced"),
                "full_balanced": _num(full, "intrinsic_triplet_balanced"),
                "quality_balanced": float("nan"),
                "fixed_balanced": _num(full, "intrinsic_triplet_balanced"),
                "locomds_balanced": _num(_rule(consensus, "unrestricted_locomds"), "intrinsic_triplet_balanced"),
                "oracle_balanced": float("nan"),
                "best_trust": _num(best, "trustworthiness"),
                "full_trust": _num(full, "trustworthiness"),
                "quality_trust": float("nan"),
                "best_purity": _num(best, "eval_label_purity"),
                "full_purity": _num(full, "eval_label_purity"),
                "best_height": _num(best, "height_triplet_accuracy"),
                "full_height": _num(full, "height_triplet_accuracy"),
                "oracle_height": float("nan"),
                "best_preservation_k30": float("nan"),
                "full_preservation_k30": _num(full, "neighborhood_preservation"),
            }
        )
    parametric = pd.read_csv(RESULTS / "checkpoint6" / "parametric.csv")
    for dataset, part in parametric.groupby("dataset"):
        best = part.loc[part["rule"].str.startswith("best_")].sort_values("trustworthiness", ascending=False).iloc[0]
        full = part.loc[part["rule"].eq("unrestricted_comds")].iloc[0]
        local = part.loc[part["rule"].eq("unrestricted_locomds")].iloc[0]
        rows.append(
            {
                "study": "checkpoint6",
                "pool": str(dataset),
                "family": "trained",
                "n": int(full["n_views"]),
                "trust_max": float("nan"),
                "trust_gap": float("nan"),
                "trust_std": float("nan"),
                "near_best_fraction": float("nan"),
                "widest_loss_span": float("nan"),
                "within_overlap": float("nan"),
                "between_overlap": float("nan"),
                "within_global": float("nan"),
                "between_global": float("nan"),
                "between_local": float("nan"),
                "between_rank": float("nan"),
                "best_balanced": float(best["intrinsic_triplet_balanced"]),
                "full_balanced": float(full["intrinsic_triplet_balanced"]),
                "quality_balanced": float(part.loc[part["rule"].eq("quality_weighted_comds"), "intrinsic_triplet_balanced"].iloc[0]),
                "fixed_balanced": float("nan"),
                "locomds_balanced": float(local["intrinsic_triplet_balanced"]),
                "oracle_balanced": float("nan"),
                "best_trust": float(best["trustworthiness"]),
                "full_trust": float(full["trustworthiness"]),
                "quality_trust": float(part.loc[part["rule"].eq("quality_weighted_comds"), "trustworthiness"].iloc[0]),
                "best_purity": float(best["neighbor_purity"]) if dataset == "gaussian" else float("nan"),
                "full_purity": float(full["neighbor_purity"]) if dataset == "gaussian" else float("nan"),
                "best_height": float("nan"),
                "full_height": float("nan"),
                "oracle_height": float("nan"),
                "best_preservation_k30": float("nan"),
                "full_preservation_k30": float("nan"),
                "best_rule": str(best["rule"]),
            }
        )
    frame = pd.DataFrame(rows)
    frame["delta_balanced"] = frame["full_balanced"] - frame["best_balanced"]
    frame["delta_quality_balanced"] = frame["quality_balanced"] - frame["best_balanced"]
    frame["delta_fixed_balanced"] = frame["fixed_balanced"] - frame["best_balanced"]
    frame["delta_locomds_balanced"] = frame["locomds_balanced"] - frame["best_balanced"]
    frame["delta_trust"] = frame["full_trust"] - frame["best_trust"]
    frame["delta_height"] = frame["full_height"] - frame["best_height"]
    frame["selection_gap"] = frame["oracle_balanced"] - frame["best_balanced"]
    frame["delta_purity"] = frame["full_purity"] - frame["best_purity"]
    frame["delta_preservation_k30"] = frame["full_preservation_k30"] - frame["best_preservation_k30"]
    return frame


def planted_cells() -> pd.DataFrame:
    files = sorted((RESULTS / "checkpoint7" / "quality_diversity" / "by_rep").glob("*.csv"))
    detail = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    keep = detail.loc[detail["rule"].isin(["best", "unrestricted", "full_gibbs", "trimmed"])]
    rows = []
    keys = ["quality", "diversity", "score_kind", "replication"]
    for key, part in keep.groupby(keys):
        best = part.loc[part["rule"].eq("best")].iloc[0]
        full = part.loc[part["rule"].eq("unrestricted")].iloc[0]
        gibbs = part.loc[part["rule"].eq("full_gibbs")].iloc[0]
        trimmed = part.loc[part["rule"].eq("trimmed")].iloc[0]
        rows.append(
            {
                "quality": key[0],
                "diversity": key[1],
                "score_kind": key[2],
                "replication": key[3],
                "disagreement": float(full["retained_disagreement"]),
                "score_error_spearman": float(full["score_error_spearman"]),
                "best_balanced": float(best["intrinsic_triplet_balanced"]),
                "full_balanced": float(full["intrinsic_triplet_balanced"]),
                "gibbs_balanced": float(gibbs["intrinsic_triplet_balanced"]),
                "trimmed_balanced": float(trimmed["intrinsic_triplet_balanced"]),
                "best_error": float(best["mean_true_error"]),
                "pool_error": float(full["pool_mean_error"]),
            }
        )
    frame = pd.DataFrame(rows)
    frame["delta_balanced"] = frame["full_balanced"] - frame["best_balanced"]
    frame["delta_gibbs"] = frame["gibbs_balanced"] - frame["best_balanced"]
    return frame


def complementary_conditions() -> pd.DataFrame:
    # The exported header has a blank top level. Rebuild from the third row labels.
    raw = pd.read_csv(RESULTS / "checkpoint4" / "complementary" / "summary.csv", header=None)
    raw.columns = [
        "condition",
        "rule",
        "scheme",
        "kind",
        "balanced_mean",
        "balanced_std",
        "balanced_count",
        "u_mean",
        "u_std",
        "u_count",
        "v_mean",
        "v_std",
        "v_count",
        "trust_mean",
        "trust_std",
        "trust_count",
        "procrustes_mean",
        "procrustes_std",
        "procrustes_count",
    ]
    raw = raw.iloc[3:].copy()
    for column in ("balanced_mean", "trust_mean", "u_mean", "v_mean"):
        raw[column] = pd.to_numeric(raw[column])
    diversity = pd.read_csv(RESULTS / "checkpoint4" / "complementary" / "diversity_summary.csv")
    rows = []
    for condition, part in raw.groupby("condition"):
        best = part.loc[(part["rule"].eq("best")) & (part["kind"].eq("comds"))].iloc[0]
        full = part.loc[(part["rule"].eq("all")) & (part["scheme"].eq("uniform")) & (part["kind"].eq("comds"))].iloc[0]
        local = part.loc[(part["rule"].eq("all")) & (part["scheme"].eq("uniform")) & (part["kind"].eq("locomds"))].iloc[0]
        overlap = diversity.loc[diversity["condition"].eq(condition)]
        rows.append(
            {
                "condition": condition,
                "between_overlap": float(overlap.loc[~overlap["same_source"].astype(bool), "mean"].iloc[0]),
                "within_overlap": float(overlap.loc[overlap["same_source"].astype(bool), "mean"].iloc[0]),
                "best_balanced": float(best["balanced_mean"]),
                "full_balanced": float(full["balanced_mean"]),
                "locomds_balanced": float(local["balanced_mean"]),
                "best_trust": float(best["trust_mean"]),
                "full_trust": float(full["trust_mean"]),
                "delta_balanced": float(full["balanced_mean"] - best["balanced_mean"]),
                "delta_locomds": float(local["balanced_mean"] - best["balanced_mean"]),
                "delta_trust": float(full["trust_mean"] - best["trust_mean"]),
            }
        )
    return pd.DataFrame(rows)


def _scatter(path: Path, xs, ys, labels, title: str, xlabel: str, ylabel: str) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.axhline(0.0, color="0.6", linewidth=0.8)
    for x, y, label in zip(xs, ys, labels):
        ax.scatter(x, y, s=36)
        ax.annotate(label, (x, y), fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    trained = trained_pools()
    planted = planted_cells()
    complementary = complementary_conditions()
    trained.to_csv(OUT / "trained_pools.csv", index=False)
    planted.to_csv(OUT / "planted_replications.csv", index=False)
    complementary.to_csv(OUT / "complementary_conditions.csv", index=False)

    informative = planted.loc[planted["score_kind"].eq("informative")]
    cell = (
        informative.groupby(["quality", "diversity"], sort=False)
        .agg(
            n=("delta_balanced", "size"),
            disagreement=("disagreement", "mean"),
            delta_balanced=("delta_balanced", "mean"),
            delta_gibbs=("delta_gibbs", "mean"),
            n_positive=("delta_balanced", lambda s: int((s > 0).sum())),
        )
        .reset_index()
    )
    cell.to_csv(OUT / "planted_informative_cells.csv", index=False)

    real = trained.loc[trained["between_overlap"].notna()].copy()
    _scatter(
        OUT / "trained_disagreement.png",
        real["between_overlap"],
        real["delta_balanced"],
        real["pool"].str.replace("seed", ""),
        "Trained pools",
        "Between-configuration 15-neighborhood overlap",
        "Full CoMDS minus best-trust embedding, balanced triplet",
    )
    scale = real.loc[real["between_local"].notna()]
    _scatter(
        OUT / "local_vs_global.png",
        scale["between_global"],
        scale["between_local"],
        scale["pool"].str.replace("seed", ""),
        "Checkpoint 9 disagreement scales",
        "Between-configuration global distance disagreement",
        "Between-configuration local distance disagreement",
    )
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.axhline(0.0, color="0.6", linewidth=0.8)
    colors = {
        "high": "C0",
        "mostly_high": "C2",
        "mixed": "C1",
        "severe": "C3",
        "shared": "C4",
    }
    markers = {"identical": "o", "moderate": "s", "complementary": "D", "harmful": "X"}
    for _, row in cell.iterrows():
        ax.scatter(
            row["disagreement"],
            row["delta_balanced"],
            c=colors[row["quality"]],
            marker=markers[row["diversity"]],
            s=46,
        )
    for quality, color in colors.items():
        ax.scatter([], [], c=color, marker="o", label=quality)
    for diversity, marker in markers.items():
        ax.scatter([], [], c="0.3", marker=marker, label=diversity)
    ax.legend(fontsize=7, ncol=2, frameon=False)
    ax.set_title("Planted pools, informative score")
    ax.set_xlabel("Mean pairwise disagreement of the full pool")
    ax.set_ylabel("Full CoMDS minus best embedding, balanced triplet")
    fig.tight_layout()
    fig.savefig(OUT / "planted_disagreement.png", dpi=140)
    plt.close(fig)
    print("trained deltas")
    cols = ["study", "pool", "delta_balanced", "delta_trust", "delta_fixed_balanced", "delta_locomds_balanced", "between_overlap", "trust_gap", "widest_loss_span", "selection_gap"]
    print(trained[cols].round(3).to_string(index=False))
    print("\ncomplementary")
    print(complementary.round(3).to_string(index=False))
    print("\nplanted informative cells")
    print(cell.round(3).to_string(index=False))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
