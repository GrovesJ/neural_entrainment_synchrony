"""Standalone spectrogram visualization for simulation runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def bin_population_spikes(
    spike_times: np.ndarray,
    spike_indices: np.ndarray,
    n_exc: int,
    n_inh: int,
    duration_s: float,
    bin_size_s: float = 0.0004,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bin E and I spikes, returning time and population rates."""
    n_bins = max(1, int(np.ceil(duration_s / bin_size_s)))
    bin_edges = np.arange(n_bins + 1, dtype=float) * bin_size_s
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) * 0.5

    exc_counts = np.zeros(n_bins, dtype=np.int32)
    inh_counts = np.zeros(n_bins, dtype=np.int32)
    if spike_times.size:
        exc_mask = spike_indices < n_exc
        inh_mask = spike_indices >= n_exc

        exc_bins = np.floor(spike_times[exc_mask] / bin_size_s).astype(np.int64)
        inh_bins = np.floor(
            (spike_times[inh_mask] / bin_size_s)
        ).astype(np.int64)
        exc_bins = exc_bins[(exc_bins >= 0) & (exc_bins < n_bins)]
        inh_bins = inh_bins[(inh_bins >= 0) & (inh_bins < n_bins)]
        np.add.at(exc_counts, exc_bins, 1)
        np.add.at(inh_counts, inh_bins, 1)

    exc_hz = exc_counts * (1000.0 / n_exc) / (bin_size_s * 1000.0)
    inh_hz = inh_counts * (1000.0 / n_inh) / (bin_size_s * 1000.0)
    return bin_centers, exc_hz, inh_hz


def short_time_spectrum(
    times: np.ndarray,
    values: np.ndarray,
    *,
    window_s: float = 1.0,
    step_s: float = 0.1,
    max_hz: float = 500.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a Hann-windowed short-time FFT without discarding the bins first."""
    if times.size < 2:
        return np.array([0.0]), np.array([0.0]), np.zeros((1, 1))

    bin_size_s = float(np.median(np.diff(times)))
    window_bins = max(8, int(round(window_s / bin_size_s)))
    step_bins = max(1, int(round(step_s / bin_size_s)))
    if values.size < window_bins:
        window_bins = values.size

    values = np.asarray(values, dtype=float)
    values = values - np.mean(values)
    window = np.hanning(window_bins)
    starts = np.arange(0, values.size - window_bins + 1, step_bins)
    if starts.size == 0:
        starts = np.array([0])

    frequencies = np.fft.rfftfreq(window_bins, d=bin_size_s)
    keep = (frequencies <= max_hz) | np.isclose(
        frequencies, max_hz, rtol=1e-12, atol=0.0
    )
    frequencies = frequencies[keep]
    spectrum = np.empty((frequencies.size, starts.size), dtype=float)

    for column, start in enumerate(starts):
        segment = values[start:start + window_bins]
        if segment.size < window_bins:
            segment = np.pad(segment, (0, window_bins - segment.size))
        transform = np.fft.rfft(segment * window)
        spectrum[:, column] = 20.0 * np.log10(
            np.maximum(np.abs(transform[keep]), np.finfo(float).eps)
        )

    center_times = times[starts] + (window_bins * bin_size_s * 0.5)
    return center_times, frequencies, spectrum


def plot_spectrogram(
    result: Any,
    schedule: Any,
    metadata: Sequence[dict],
    label: str,
    path: Path,
    *,
    bin_size_s: float = 0.0004,
) -> dict[str, np.ndarray]:
    """Plot the full-duration excitatory spectrogram and save retained bins."""
    duration_s = float(result.params.duration / 1000.0)
    bin_times, exc_hz, inh_hz = bin_population_spikes(
        result.spike_times,
        result.spike_indices,
        result.n_exc,
        result.n_inh,
        duration_s,
        bin_size_s,
    )

    center_times, frequencies, exc_spectrum = short_time_spectrum(
        bin_times, exc_hz, window_s=1.0, step_s=0.1, max_hz=500.0
    )
    color_min, color_max = np.percentile(exc_spectrum, [1.0, 99.0])

    fig, spectrum_axis = plt.subplots(figsize=(12, 10))

    image = spectrum_axis.pcolormesh(
        center_times,
        frequencies,
        exc_spectrum,
        shading="auto",
        cmap="magma",
        vmin=color_min,
        vmax=color_max,
    )
    fig.colorbar(image, ax=spectrum_axis, label="amplitude (dB)", extend="both")
    spectrum_axis.set_title("Excitatory population spectral content")
    spectrum_axis.set_xlabel("time (s)")
    spectrum_axis.set_ylabel("frequency (Hz)")

    section_colors = plt.get_cmap("tab20").colors
    for index, row in enumerate(metadata):
        start = float(row["start_s"])
        stop = float(row["stop_s"])
        rhythm = schedule.sections[index][2]
        color = section_colors[index % len(section_colors)] if rhythm is not None else "0.75"
        spectrum_axis.axvspan(start, stop, color=color, alpha=0.10)

    spectrum_axis.set_xlim(0.0, duration_s)
    spectrum_axis.grid(axis="y", alpha=0.2)
    fig.suptitle(f"{label}: full-duration spectrogram")
    fig.tight_layout()

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "bin_times_s": bin_times,
        "exc_population_hz": exc_hz,
        "inh_population_hz": inh_hz,
        "spectrum_times_s": center_times,
        "spectrum_frequencies_hz": frequencies,
        "exc_spectrum_db": exc_spectrum,
    }


def save_spectral_data(
    data: dict[str, np.ndarray],
    path: Path,
) -> None:
    """Save retained population bins and short-time spectra for later use."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)
