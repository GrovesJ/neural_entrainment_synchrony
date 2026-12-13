"""Compare population activity across independently seeded network instances.

Example:
    python experiments/interseed_synchrony.py --n-networks 20 --meter beat

Pass ``--params-json`` with a flat ``model.Params`` mapping to select an
operating point. The same generated input spike trains are replayed in every
network; network seeds vary independently.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
for _path in (_ROOT, _SRC):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from src import model, stimuli
from experiments.persistence import ScheduledRhythm
from experiments.sweep import MEDIUM_ENTRAINMENT_PARAMS, _build_meter, _thal_count


def _scheduled_input(
    rhythm: stimuli.Rhythm,
    stimulus_duration_s: float,
    total_duration_s: float,
    name: str,
) -> ScheduledRhythm:
    return ScheduledRhythm(
        (
            (0.0, stimulus_duration_s, rhythm),
            (stimulus_duration_s, total_duration_s, None),
        ),
        name=name,
    )


class _FixedSeedInput:
    def __init__(self, schedule: ScheduledRhythm, seed: int):
        self.schedule = schedule
        self.seed = seed

    def spike_generator_group(
        self, duration: float, n_neurons: int = 100, seed: int = 0
    ) -> object:
        del seed  # Use one fixed realization across all network instances.
        return self.schedule.spike_generator_group(
            duration, n_neurons=n_neurons, seed=self.seed
        )


def _population_rates(
    result: model.Result,
    duration_s: float,
    bin_ms: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bin_s = bin_ms / 1000.0
    n_bins = int(math.ceil(duration_s / bin_s))
    edges = np.arange(n_bins + 1, dtype=float) * bin_s
    edges[-1] = duration_s
    widths = np.diff(edges)
    times = (edges[:-1] + edges[1:]) / 2.0

    excitatory = result.spike_indices < result.n_exc
    exc_counts = np.histogram(result.spike_times[excitatory], bins=edges)[0]
    inh_counts = np.histogram(result.spike_times[~excitatory], bins=edges)[0]
    exc_rate = exc_counts / (result.n_exc * widths)
    inh_rate = inh_counts / (result.n_inh * widths)
    return times, exc_rate, inh_rate


def _mean_pairwise_correlation(traces: np.ndarray) -> tuple[float, int]:
    correlations: list[float] = []
    for first in range(traces.shape[0]):
        for second in range(first + 1, traces.shape[0]):
            left = traces[first]
            right = traces[second]
            if np.std(left) == 0.0 or np.std(right) == 0.0:
                continue
            value = float(np.corrcoef(left, right)[0, 1])
            if np.isfinite(value):
                correlations.append(value)
    if not correlations:
        return float("nan"), 0
    return float(np.mean(correlations)), len(correlations)


def _shuffle_test(
    traces: np.ndarray,
    n_shuffles: int,
    rng: np.random.Generator,
) -> tuple[float, float, float, float, float, int]:
    observed, n_pairs = _mean_pairwise_correlation(traces)
    if n_pairs == 0:
        return (
            observed,
            float("nan"),
            float("nan"),
            float("nan"),
            float("nan"),
            n_pairs,
        )

    null = np.empty(n_shuffles, dtype=float)
    n_samples = traces.shape[1]
    for index in range(n_shuffles):
        offsets = rng.integers(1, n_samples, size=traces.shape[0])
        shifted = np.stack(
            [np.roll(trace, int(offset)) for trace, offset in zip(traces, offsets)]
        )
        null[index], _ = _mean_pairwise_correlation(shifted)

    finite_null = null[np.isfinite(null)]
    if finite_null.size == 0:
        return (
            observed,
            float("nan"),
            float("nan"),
            float("nan"),
            float("nan"),
            n_pairs,
        )
    p_value = (
        1 + int(np.count_nonzero(finite_null >= observed))
    ) / (finite_null.size + 1)
    low, high = np.quantile(finite_null, [0.025, 0.975])
    return (
        observed,
        float(np.mean(finite_null)),
        float(low),
        float(high),
        float(p_value),
        n_pairs,
    )


def _epoch_rows(
    times: np.ndarray,
    rates: Mapping[str, np.ndarray],
    stimulus_duration_s: float,
    total_duration_s: float,
    n_shuffles: int,
    rng: np.random.Generator,
) -> list[dict[str, object]]:
    epochs = (
        ("stimulus", 0.0, stimulus_duration_s),
        ("post_offset", stimulus_duration_s, total_duration_s),
    )
    rows: list[dict[str, object]] = []
    for epoch, start, stop in epochs:
        selected = (times >= start) & (times < stop)
        if np.count_nonzero(selected) < 3:
            raise ValueError(
                f"{epoch} window needs at least 3 rate bins for correlation"
            )
        for population, population_rates in rates.items():
            (
                observed,
                null_mean,
                null_low,
                null_high,
                p_value,
                n_pairs,
            ) = _shuffle_test(
                population_rates[:, selected], n_shuffles, rng
            )
            rows.append({
                "epoch": epoch,
                "population": population,
                "n_pairs": n_pairs,
                "observed_mean_pairwise_r": observed,
                "shuffle_mean_r": null_mean,
                "shuffle_95ci_low": null_low,
                "shuffle_95ci_high": null_high,
                "shuffle_p_upper": p_value,
            })
    return rows


def run_interseed_experiment(
    *,
    pattern: Sequence[int] = stimuli.PATTERNS_16[0],
    parameter_overrides: Mapping[str, object] | None = None,
    n_networks: int = 5,
    base_seed: int = 42,
    input_seed: int | None = None,
    stimulus_duration_s: float = 8.0,
    gap_duration_s: float = 4.0,
    step_duration: float = 0.125,
    rate_on: float = 40.0,
    rate_off: float = 0.0,
    jitter_ms: float = 1.0,
    meter: str = "none",
    meter_rate_on: float | None = None,
    dt: float = 0.1,
    bg_noise: float = 3.4,
    bin_ms: float = 5.0,
    n_shuffles: int = 1000,
    shuffle_seed: int = 2026,
    output: Path = _ROOT / "results" / "interseed_synchrony.csv",
) -> tuple[list[dict[str, object]], Path]:
    """Run one operating point over independent network seeds.

    Population rates are compared in the stimulus-on and silent post-offset
    epochs. The null independently circular-shifts each network's rate trace.
    """
    if n_networks < 2:
        raise ValueError("n_networks must be at least 2")
    if n_shuffles < 1:
        raise ValueError("n_shuffles must be at least 1")
    if stimulus_duration_s <= 0 or gap_duration_s <= 0:
        raise ValueError("stimulus_duration_s and gap_duration_s must be positive")
    if dt <= 0 or bin_ms <= 0:
        raise ValueError("dt and bin_ms must be positive")
    if not pattern or any(value not in (0, 1) for value in pattern):
        raise ValueError("pattern must be a non-empty sequence of zeros and ones")

    total_duration_s = stimulus_duration_s + gap_duration_s
    input_seed = base_seed if input_seed is None else input_seed
    rate_on_meter = rate_on if meter_rate_on is None else meter_rate_on
    rhythm = stimuli.Rhythm(
        tuple(pattern),
        step_duration=step_duration,
        rate_on=rate_on,
        rate_off=rate_off,
        jitter_ms=jitter_ms,
        name="interseed stimulus",
    )
    stimulus = _scheduled_input(
        rhythm, stimulus_duration_s, total_duration_s, "scheduled stimulus"
    )
    background_rhythm = (
        _build_meter(meter, step_duration, rate_on_meter)
        if meter != "none"
        else None
    )
    background = (
        _scheduled_input(
            background_rhythm,
            stimulus_duration_s,
            total_duration_s,
            "scheduled background",
        )
        if background_rhythm is not None
        else None
    )
    shared_stimulus = _FixedSeedInput(stimulus, input_seed)
    shared_background = (
        _FixedSeedInput(background, input_seed + 1)
        if background is not None
        else None
    )

    parameter_values = dict(MEDIUM_ENTRAINMENT_PARAMS)
    if parameter_overrides is not None:
        parameter_values.update(parameter_overrides)
    parameter_values.setdefault("n_thal", _thal_count(parameter_values))
    parameter_values.update({
        "duration": total_duration_s * 1000.0,
        "dt": dt,
        "bg_noise": bg_noise,
        "v_neurons": 1,
    })

    times: np.ndarray | None = None
    rates: dict[str, list[np.ndarray]] = {"exc": [], "inh": []}
    for seed in range(base_seed, base_seed + n_networks):
        parameter_values["seed"] = seed
        params = model.Params(**parameter_values)
        result = model.simulate(
            params,
            stimulus=shared_stimulus,  # type: ignore[arg-type]
            background=shared_background,  # type: ignore[arg-type]
        )
        current_times, exc_rate, inh_rate = _population_rates(
            result, total_duration_s, bin_ms
        )
        if times is None:
            times = current_times
        rates["exc"].append(exc_rate)
        rates["inh"].append(inh_rate)

    assert times is not None
    rate_arrays = {
        population: np.stack(traces)
        for population, traces in rates.items()
    }
    rng = np.random.default_rng(shuffle_seed)
    rows = _epoch_rows(
        times,
        rate_arrays,
        stimulus_duration_s,
        total_duration_s,
        n_shuffles,
        rng,
    )
    parameters_json = json.dumps(
        {key: value for key, value in parameter_values.items() if key != "seed"},
        sort_keys=True,
    )
    for row in rows:
        row.update({
            "n_networks": n_networks,
            "base_seed": base_seed,
            "input_seed": input_seed,
            "stimulus_duration_s": stimulus_duration_s,
            "gap_duration_s": gap_duration_s,
            "pattern": "".join(str(value) for value in pattern),
            "step_duration_s": step_duration,
            "rate_on_hz": rate_on,
            "meter": meter,
            "meter_rate_on_hz": rate_on_meter if meter != "none" else 0.0,
            "bin_ms": bin_ms,
            "n_shuffles": n_shuffles,
            "shuffle_seed": shuffle_seed,
            "parameters_json": parameters_json,
        })

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    rates_path = output.with_name(f"{output.stem}_rates.csv")
    with rates_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["seed", "time_s", "epoch", "exc_hz", "inh_hz"])
        for seed_index in range(n_networks):
            seed = base_seed + seed_index
            for sample_index, time_s in enumerate(times):
                epoch = "stimulus" if time_s < stimulus_duration_s else "post_offset"
                writer.writerow([
                    seed,
                    float(time_s),
                    epoch,
                    float(rate_arrays["exc"][seed_index, sample_index]),
                    float(rate_arrays["inh"][seed_index, sample_index]),
                ])
    return rows, rates_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pattern", default="1000100010001000",
                        help="Binary onset sequence, one character per step")
    parser.add_argument("--params-json", type=Path,
                        help="Flat JSON mapping of model.Params names to values")
    parser.add_argument("--n-networks", type=int, default=5)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--input-seed", type=int,
                        help="Shared input seed (defaults to --base-seed)")
    parser.add_argument("--stimulus-duration", type=float, default=8.0,
                        help="Stimulus-on duration in seconds")
    parser.add_argument("--gap", type=float, default=4.0,
                        help="Silent post-offset duration in seconds")
    parser.add_argument("--step-duration", type=float, default=0.125)
    parser.add_argument("--rate-on", type=float, default=40.0)
    parser.add_argument("--rate-off", type=float, default=0.0)
    parser.add_argument("--jitter-ms", type=float, default=1.0)
    parser.add_argument("--meter", choices=("none", "beat", "downbeat", "beats13", "accent"),
                        default="none")
    parser.add_argument("--meter-rate-on", type=float)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--bg-noise", type=float, default=3.4)
    parser.add_argument("--bin-ms", type=float, default=5.0)
    parser.add_argument("--n-shuffles", type=int, default=1000)
    parser.add_argument("--shuffle-seed", type=int, default=2026)
    parser.add_argument("--output", type=Path,
                        default=_ROOT / "results" / "interseed_synchrony.csv")
    args = parser.parse_args(argv)

    params = None
    if args.params_json is not None:
        with args.params_json.open(encoding="utf-8") as handle:
            params = json.load(handle)
        if not isinstance(params, dict):
            parser.error("--params-json must contain a JSON object")

    if not args.pattern or any(value not in "01" for value in args.pattern):
        parser.error("--pattern must be a non-empty binary string")
    try:
        rows, rates_path = run_interseed_experiment(
            pattern=tuple(int(value) for value in args.pattern),
            parameter_overrides=params,
            n_networks=args.n_networks,
            base_seed=args.base_seed,
            input_seed=args.input_seed,
            stimulus_duration_s=args.stimulus_duration,
            gap_duration_s=args.gap,
            step_duration=args.step_duration,
            rate_on=args.rate_on,
            rate_off=args.rate_off,
            jitter_ms=args.jitter_ms,
            meter=args.meter,
            meter_rate_on=args.meter_rate_on,
            dt=args.dt,
            bg_noise=args.bg_noise,
            bin_ms=args.bin_ms,
            n_shuffles=args.n_shuffles,
            shuffle_seed=args.shuffle_seed,
            output=args.output,
        )
    except ValueError as exc:
        parser.error(str(exc))

    for row in rows:
        print(
            f"{row['epoch']:>10} {row['population']}: "
            f"observed r={row['observed_mean_pairwise_r']:.3f}, "
            f"shuffle p={row['shuffle_p_upper']:.4g}"
        )
    print(f"Summary: {args.output}")
    print(f"Population-rate traces: {rates_path}")


if __name__ == "__main__":
    main()
