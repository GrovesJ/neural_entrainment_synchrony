"""Plot synchrony-demo CSV results with comparable axes.

Example:

    python experiments/plotting.py results/syncopation_drive_matched_120hz.csv \
        --outdir figures/drive_matched_120hz

Include a separate figure grouped by rhythm (for rhythm-only CSVs):

    python experiments/plotting.py results/syncopation_rhythm_128hz_n20_p3_updated.csv \
        --outdir figures/rhythm_128hz --include-rhythms

Combined results from current versions include their foreground rhythm pattern.
For older combined CSVs, use a matching rhythm-only CSV to identify patterns:

    python experiments/plotting.py results/syncopation_combined_128hz_meter_beat_n20_p3_updated.csv \
        --outdir figures/combined_128hz --include-rhythms \
        --sort-by xcorr_peak_lag_exc \
        --rhythm-reference results/syncopation_64hz_meter_n10_p3.csv

Sort all rhythms by a CSV metric (highest first by default):

    python experiments/plotting.py results/syncopation_rhythm_128hz_n20_p3_updated.csv \
        --outdir figures/rhythm_128hz --include-rhythms \
        --sort-by rate_exc_hz --sort-order descending
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PANELS = (
    ("plv_exc_bar", "plv_inh_bar", "PLV to bar (0.5 Hz)", 0.0, 1.0),
    ("vs_exc_bar", "vs_inh_bar", "Vector strength to bar (0.5 Hz)", 0.0, 1.0),
    ("corr_exc", "corr_inh", "Mean pairwise correlation", 0.0, None),
    ("rate_exc_hz", "rate_inh_hz", "Firing rate (Hz)", 0.0, None),
)


def _series(
    rows: pd.DataFrame, key: str, group_column: str, groups: list
) -> tuple[np.ndarray, np.ndarray]:
    means = []
    sems = []
    for group in groups:
        values = pd.to_numeric(
            rows.loc[rows[group_column] == group, key], errors="coerce"
        ).dropna()
        means.append(float(values.mean()) if not values.empty else np.nan)
        sems.append(
            float(values.std(ddof=1) / np.sqrt(len(values)))
            if len(values) > 1
            else 0.0
        )
    return np.asarray(means), np.asarray(sems)


def _shared_limits(df: pd.DataFrame) -> dict[str, tuple[float, float]]:
    limits: dict[str, tuple[float, float]] = {}
    for exc_key, inh_key, _title, lower, fixed_upper in PANELS:
        if fixed_upper is not None:
            limits[exc_key] = (lower, fixed_upper)
            continue
        values = pd.concat(
            [pd.to_numeric(df[exc_key], errors="coerce"),
             pd.to_numeric(df[inh_key], errors="coerce")]
        ).dropna()
        upper = max(float(values.max()) * 1.1, 1.0) if not values.empty else 1.0
        limits[exc_key] = (lower, upper)
    return limits


def _plot_groups(
    rows: pd.DataFrame,
    outdir: Path,
    stem: str,
    subtitle: str,
    limits: dict[str, tuple[float, float]],
    *,
    group_column: str,
    groups: list,
    labels: list[str],
    xlabel: str,
    rotate_labels: bool = False,
) -> Path:
    fig, axes = plt.subplots(
        1, len(PANELS),
        figsize=(max(18.0, 1.8 * len(groups)), 7.0 if rotate_labels else 5.2),
        squeeze=False,
    )
    x = np.arange(len(groups))
    for index, (exc_key, inh_key, title, _lower, _upper) in enumerate(PANELS):
        ax = axes[0, index]
        exc_mean, exc_sem = _series(rows, exc_key, group_column, groups)
        inh_mean, inh_sem = _series(rows, inh_key, group_column, groups)
        width = 0.36
        ax.bar(x - width / 2, exc_mean, width, yerr=exc_sem, capsize=3,
               color="tab:blue", label="excitatory")
        ax.bar(x + width / 2, inh_mean, width, yerr=inh_sem, capsize=3,
               color="tab:red", label="inhibitory")
        ax.set_xticks(x, labels)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        lower, upper = limits[exc_key]
        ax.set_ylim(lower, upper)
        ax.grid(axis="y", alpha=0.3)
        if rotate_labels:
            ax.tick_params(axis="x", labelrotation=90, labelsize=7)
            for label in ax.get_xticklabels():
                label.set_horizontalalignment("right")
    axes[0, 0].set_ylabel("mean +/- SEM")
    axes[0, 0].legend()
    fig.suptitle(f"{subtitle} (shared axes across conditions)", fontsize=13)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    path = outdir / f"{stem}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_condition(
    rows: pd.DataFrame,
    outdir: Path,
    stem: str,
    subtitle: str,
    limits: dict[str, tuple[float, float]],
) -> Path:
    levels = sorted(rows["lhl"].dropna().astype(int).unique())
    return _plot_groups(
        rows,
        outdir,
        stem,
        subtitle,
        limits,
        group_column="lhl",
        groups=levels,
        labels=[str(level) for level in levels],
        xlabel="LHL",
    )


def _rhythm_pattern_column(rows: pd.DataFrame) -> str:
    for column in ("rhythm_onsets", "foreground_onsets", "stimulus_onsets"):
        if column in rows.columns:
            return column

    if "combined_onsets" not in rows.columns:
        raise ValueError(
            "Cannot create a grouped per-rhythm chart: CSV needs a rhythm_onsets "
            "column or a combined_onsets column from a rhythm-only condition."
        )

    if "background" in rows.columns:
        background = pd.to_numeric(rows["background"], errors="coerce")
        if background.isna().any() or background.ne(0).any():
            raise ValueError(
                "combined_onsets includes the foreground and background. "
                "Export the foreground pattern as rhythm_onsets to plot "
                "individual rhythms for this condition."
            )
    return "combined_onsets"


def _rhythm_groups(
    rows: pd.DataFrame,
    pattern_column: str,
    *,
    sort_by: str | None = None,
    sort_order: str = "descending",
) -> pd.DataFrame:
    rhythm_rows = rows.copy()
    rhythm_rows["_rhythm_group"] = (
        rhythm_rows["lhl"].astype(str) + ":" + rhythm_rows[pattern_column].astype(str)
    )
    group_columns = ["lhl", pattern_column, "_rhythm_group"]
    groups = rhythm_rows[group_columns].drop_duplicates()
    if sort_by is None:
        return groups.sort_values(["lhl", pattern_column]).reset_index(drop=True)

    if sort_by not in rhythm_rows.columns:
        available = [
            column for column in rhythm_rows.columns
            if pd.api.types.is_numeric_dtype(rhythm_rows[column])
        ]
        raise ValueError(
            f"Unknown sort metric {sort_by!r}. Choose a numeric CSV column, "
            f"for example: {', '.join(available)}"
        )
    values = pd.to_numeric(rhythm_rows[sort_by], errors="coerce")
    if values.notna().sum() == 0:
        raise ValueError(f"Sort metric {sort_by!r} has no numeric values")
    rhythm_rows["_sort_value"] = values
    means = rhythm_rows.groupby("_rhythm_group")["_sort_value"].mean()
    groups["_sort_value"] = groups["_rhythm_group"].map(means)
    return groups.sort_values(
        ["_sort_value", "lhl", pattern_column],
        ascending=[sort_order == "ascending", True, True],
        na_position="last",
    ).reset_index(drop=True)


def attach_rhythm_reference(
    rows: pd.DataFrame, rhythm_reference: pd.DataFrame
) -> pd.DataFrame:
    reference_column = _rhythm_pattern_column(rhythm_reference)
    required = {"lhl", "seed", "offbeat_count", "wnbd"}
    missing = required - set(rhythm_reference.columns)
    if missing:
        raise ValueError(
            "Rhythm reference is missing required columns: "
            + ", ".join(sorted(missing))
        )
    if not {"lhl", "seed"}.issubset(rows.columns):
        raise ValueError("Combined results need lhl and seed columns to match rhythms")

    # Each seed sees the same generated rhythm order in both CSVs.
    reference = rhythm_reference.copy()
    reference["_pattern_order"] = reference.groupby(
        ["lhl", "seed"], sort=False
    ).cumcount()
    reference = reference[
        ["lhl", "seed", "_pattern_order", reference_column, "offbeat_count", "wnbd"]
    ].rename(columns={
        reference_column: "rhythm_onsets",
        "offbeat_count": "_reference_offbeat_count",
        "wnbd": "_reference_wnbd",
    })

    target = rows.copy()
    target_groups = ["lhl", "seed"]
    if "condition" in target.columns:
        target_groups.insert(0, "condition")
    target["_pattern_order"] = target.groupby(
        target_groups, sort=False
    ).cumcount()
    matched = target.merge(
        reference,
        on=["lhl", "seed", "_pattern_order"],
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    if matched["_merge"].ne("both").any():
        raise ValueError(
            "Some combined rows could not be matched to the rhythm reference "
            "by LHL, seed, and pattern order."
        )
    if "offbeat_count" in matched.columns and not matched[
        "offbeat_count"
    ].eq(matched["_reference_offbeat_count"]).all():
        raise ValueError(
            "Rhythm reference patterns do not match combined rows "
            "(offbeat_count differs)."
        )
    if "wnbd" in matched.columns and not np.isclose(
        matched["wnbd"].to_numpy(float),
        matched["_reference_wnbd"].to_numpy(float),
        rtol=0.0,
        atol=1e-12,
        equal_nan=True,
    ).all():
        raise ValueError(
            "Rhythm reference patterns do not match combined rows (WNBD differs)."
        )
    return matched.drop(columns=[
        "_pattern_order",
        "_reference_offbeat_count",
        "_reference_wnbd",
        "_merge",
    ])


def plot_rhythm_condition(
    rows: pd.DataFrame,
    outdir: Path,
    stem: str,
    subtitle: str,
    limits: dict[str, tuple[float, float]],
    *,
    sort_by: str | None = None,
    sort_order: str = "descending",
) -> Path:
    pattern_column = _rhythm_pattern_column(rows)
    if rows[pattern_column].isna().any():
        raise ValueError(f"{pattern_column} contains missing rhythm patterns")

    rhythm_rows = rows.copy()
    rhythm_rows["_rhythm_group"] = (
        rhythm_rows["lhl"].astype(str) + ":" + rhythm_rows[pattern_column].astype(str)
    )
    rhythm_groups = _rhythm_groups(
        rhythm_rows,
        pattern_column,
        sort_by=sort_by,
        sort_order=sort_order,
    )
    groups = rhythm_groups["_rhythm_group"].tolist()
    labels = [
        f"LHL {int(level)}: {pattern}"
        for level, pattern in zip(rhythm_groups["lhl"], rhythm_groups[pattern_column])
    ]
    return _plot_groups(
        rhythm_rows,
        outdir,
        f"{stem}_by_rhythm",
        f"{subtitle}: by rhythm",
        limits,
        group_column="_rhythm_group",
        groups=groups,
        labels=labels,
        xlabel="Rhythm (LHL: onset pattern)",
        rotate_labels=True,
    )


def plot_csv(
    csv_path: Path,
    outdir: Path,
    *,
    include_rhythms: bool = False,
    rhythm_reference: Path | None = None,
    sort_by: str | None = None,
    sort_order: str = "descending",
) -> list[Path]:
    pattern_columns = {
        "combined_onsets", "rhythm_onsets", "foreground_onsets", "stimulus_onsets"
    }
    df = pd.read_csv(csv_path, dtype={column: str for column in pattern_columns})
    required = {"lhl", "condition"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"{csv_path} is missing required columns: {', '.join(sorted(missing))}"
        )
    if rhythm_reference is not None:
        if not include_rhythms:
            raise ValueError("--rhythm-reference requires --include-rhythms")
        if not any(
            column in df
            for column in ("rhythm_onsets", "foreground_onsets", "stimulus_onsets")
        ):
            reference = pd.read_csv(
                rhythm_reference,
                dtype={column: str for column in pattern_columns},
            )
            df = attach_rhythm_reference(df, reference)

    if sort_by is not None and not include_rhythms:
        raise ValueError("--sort-by requires --include-rhythms")
    if sort_order not in {"ascending", "descending"}:
        raise ValueError("sort_order must be 'ascending' or 'descending'")

    condition_rows = [
        (condition, df[df["condition"].astype(str) == condition])
        for condition in df["condition"].dropna().astype(str).unique()
    ]
    if include_rhythms:
        for _condition, rows in condition_rows:
            _rhythm_pattern_column(rows)

    outdir.mkdir(parents=True, exist_ok=True)
    limits = _shared_limits(df)
    paths = []
    for condition, rows in condition_rows:
        paths.append(plot_condition(
            rows,
            outdir,
            f"{csv_path.stem}_{condition}",
            f"{csv_path.stem}: {condition}",
            limits,
        ))
        if include_rhythms:
            paths.append(plot_rhythm_condition(
                rows,
                outdir,
                f"{csv_path.stem}_{condition}",
                f"{csv_path.stem}: {condition}",
                limits,
                sort_by=sort_by,
                sort_order=sort_order,
            ))
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--outdir", type=Path, default=Path("figures") / "replotted")
    parser.add_argument(
        "--include-rhythms",
        action="store_true",
        help="Add one grouped chart with a separate bar group for each rhythm",
    )
    parser.add_argument(
        "--rhythm-reference",
        type=Path,
        help="Rhythm-only CSV used to identify foreground patterns in combined results",
    )
    parser.add_argument(
        "--sort-by",
        metavar="COLUMN",
        help=(
            "Sort all rhythms by the mean of this numeric CSV column "
            "(e.g. xcorr_peak_lag_exc, xcorr_corrected_exc, corr_exc, rate_exc_hz)"
        ),
    )
    parser.add_argument(
        "--sort-order",
        choices=("ascending", "descending"),
        default="descending",
        help="Sort direction for --sort-by (default: descending)",
    )
    args = parser.parse_args()
    for path in plot_csv(
        args.csv,
        args.outdir,
        include_rhythms=args.include_rhythms,
        rhythm_reference=args.rhythm_reference,
        sort_by=args.sort_by,
        sort_order=args.sort_order,
    ):
        print(f"Saved figure to {path}")


if __name__ == "__main__":
    main()
