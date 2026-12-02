"""
Synchrony measures for auditory entrainment.

The phase phase locking value (PLV) measures how consistently the phase of
a signal follows a rhythm, in the range [0, 1].
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "hilbert",
    "instantaneous_phase",
    "plv",
    "plv_pair",
    "spike_pairwise_corr",
    "binned_spike_trains",
    "average_cross_correlogram",
    "spike_cross_correlogram",
    "shift_predicted_correlogram",
    "correlogram_lag0",
    "correlogram_peak",
    "correlogram_fwhm",
    "correlogram_baseline",
    "vector_strength",
    "mean_vector_strength",
]


def hilbert(signal) -> np.ndarray:
    """Hilbert transform of a signal"""
    signal = np.asarray(signal, dtype=float)
    n = signal.size
    if n == 0:
        return np.empty(0, dtype=complex)
    spec = np.fft.fft(signal)
    h = np.zeros(n, dtype=float)
    h[0] = 1.0
    if n % 2 == 0:
        h[1:n // 2] = 2.0
        h[n // 2] = 1.0
    else:
        h[1:(n + 1) // 2] = 2.0
    return np.fft.ifft(spec * h)


def _bandpass(signal, fs: float, freq: float, bandwidth: float | None = None) -> np.ndarray:
    """Band pass a signal around a target frequency with a rectangular window"""
    signal = np.asarray(signal, dtype=float)
    n = signal.size
    if n == 0:
        return signal
    if bandwidth is None:
        bandwidth = freq
    freqs = np.fft.fftfreq(n, d=1.0 / fs)
    spec = np.fft.fft(signal)
    keep = np.abs(np.abs(freqs) - freq) <= bandwidth / 2.0
    spec[~keep] = 0.0
    return np.fft.ifft(spec).real


def instantaneous_phase(signal, fs: float, freq: float, bandwidth: float | None = None) -> np.ndarray:
    """Instantaneous phase in rads of a signal signal band passed around a certain frequency"""
    signal = np.asarray(signal, dtype=float)
    if signal.size == 0:
        return np.empty(0)
    return np.angle(hilbert(_bandpass(signal, fs, freq, bandwidth)))


def plv(signal, fs: float, freq: float, t0: float = 0.0) -> float:
    """Phase locking value of a signal to a reference rhythm"""
    signal = np.asarray(signal, dtype=float)
    if signal.size == 0:
        return float("nan")
    phi = instantaneous_phase(signal, fs, freq)
    t = t0 + np.arange(phi.size) / fs
    return float(np.abs(np.mean(np.exp(1j * (phi - 2.0 * np.pi * freq * t)))))


def plv_pair(x, y, fs: float) -> float:
    """PLV between the instantaneous phases of two broadband signals."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size == 0 or x.size != y.size:
        return float("nan")
    phi_x = np.angle(hilbert(x))
    phi_y = np.angle(hilbert(y))
    return float(np.abs(np.mean(np.exp(1j * (phi_x - phi_y)))))


def spike_pairwise_corr(spike_times, spike_indices, n_neurons, duration, bin_size=0.005) -> float:
    """
    Pairwise Pearson correlation of binned spike trains:

    1. Each neurons spikes are binned into "duration" seconds
    2. Count spikes of each neuron in each bin
    3. Compute Pearson corelation between every pairs spike count vectors
    4. Sum each correllation and divide by number of pairs
    """
    spike_times = np.asarray(spike_times, dtype=float)
    spike_indices = np.asarray(spike_indices, dtype=np.int64)
    if spike_times.size == 0 or spike_times.size != spike_indices.size:
        return float("nan")
    if duration <= 0 or bin_size <= 0:
        return float("nan")
    n_bins = max(1, int(np.ceil(duration / bin_size)))
    bin_idx = np.floor(spike_times / bin_size).astype(np.int64)
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)
    keep = (spike_indices >= 0) & (spike_indices < n_neurons)
    spike_indices = spike_indices[keep]
    bin_idx = bin_idx[keep]
    if spike_indices.size == 0:
        return float("nan")
    flat = spike_indices * n_bins + bin_idx
    counts = np.bincount(flat, minlength=int(n_neurons) * n_bins).reshape(n_neurons, n_bins)
    active = counts.sum(axis=1) > 0
    if active.sum() < 2:
        return float("nan")
    corr = np.corrcoef(counts[active])
    iu = np.triu_indices(corr.shape[0], k=1)
    return float(np.nanmean(corr[iu]))


def binned_spike_trains(
    spike_times,
    spike_indices,
    n_neurons,
    duration,
    bin_size=0.001,
) -> np.ndarray:
    """Return a mean-centered (n_neurons, n_bins) binned spike-count matrix.

    Each neuron's row has its mean bin count removed so downstream
    cross-correlations reflect co-fluctuation about the mean rate rather than
    shared mean drive.
    """
    spike_times = np.asarray(spike_times, dtype=float)
    spike_indices = np.asarray(spike_indices, dtype=np.int64)
    if spike_times.size != spike_indices.size:
        raise ValueError("spike_times and spike_indices must have equal length")
    if duration <= 0 or bin_size <= 0:
        raise ValueError("duration and bin_size must be greater than zero")
    n_bins = max(1, int(np.ceil(duration / bin_size)))
    counts = np.zeros((int(n_neurons), n_bins), dtype=float)
    if spike_times.size:
        bins = np.clip((spike_times / bin_size).astype(np.int64), 0, n_bins - 1)
        keep = (spike_indices >= 0) & (spike_indices < n_neurons)
        np.add.at(counts, (spike_indices[keep], bins[keep]), 1.0)
    return counts - counts.mean(axis=1, keepdims=True)


def average_cross_correlogram(
    trains_a,
    trains_b=None,
    bin_size=0.001,
    max_lag=0.05,
    exclude_matching_indices=False,
) -> tuple[np.ndarray, np.ndarray]:
    """Lag-resolved mean within- or between-population spike correlogram.

    ``trains_a`` and ``trains_b`` are mean-centered ``(n_neurons, n_bins)``
    binned spike-count matrices (see ``binned_spike_trains``). With only
    ``trains_a`` the within-population correlogram is returned with self pairs
    removed; supplying ``trains_b`` yields the between-population correlogram.
    Set ``exclude_matching_indices`` to exclude equal row indices in a
    between-population calculation. The matrices must then have the same
    number of rows.
    Returns ``(lags, correlation)`` with ``lags`` spanning
    ``[-max_lag, max_lag]`` in seconds.
    """
    max_lag_bins = int(round(max_lag / bin_size))
    lags = np.arange(-max_lag_bins, max_lag_bins + 1) * bin_size
    a = np.asarray(trains_a, dtype=float)
    if a.ndim != 2 or a.shape[0] == 0 or a.shape[1] == 0:
        return lags, np.zeros(lags.size)
    n_bins = a.shape[1]
    if trains_b is None:
        if a.shape[0] < 2:
            return lags, np.zeros(lags.size)
        aggregate = np.correlate(a.sum(axis=0), a.sum(axis=0), mode="full")
        correlation = aggregate[
            n_bins - 1 - max_lag_bins:n_bins + max_lag_bins
        ].copy()
        correlation[max_lag_bins] -= np.einsum("ij,ij->", a, a)
        for lag in range(1, max_lag_bins + 1):
            value = np.einsum("ij,ij->", a[:, :-lag], a[:, lag:])
            correlation[max_lag_bins + lag] -= value
            correlation[max_lag_bins - lag] -= value
        correlation /= a.shape[0] * (a.shape[0] - 1)
        norm = n_bins * float(a.std(axis=1).mean()) ** 2
    else:
        b = np.asarray(trains_b, dtype=float)
        if b.ndim != 2 or b.shape[0] == 0 or b.shape[1] != n_bins:
            return lags, np.zeros(lags.size)
        if exclude_matching_indices and a.shape[0] != b.shape[0]:
            raise ValueError(
                "trains_a and trains_b must have the same number of rows "
                "when excluding matching indices"
            )
        pair_count = a.shape[0] * b.shape[0]
        if exclude_matching_indices:
            pair_count -= a.shape[0]
            if pair_count <= 0:
                return lags, np.zeros(lags.size)
        correlation = np.correlate(
            a.sum(axis=0), b.sum(axis=0), mode="full"
        )[n_bins - 1 - max_lag_bins:n_bins + max_lag_bins].copy()
        if exclude_matching_indices:
            center = max_lag_bins
            correlation[center] -= np.einsum("ij,ij->", a, b)
            for lag in range(1, max_lag_bins + 1):
                positive = np.einsum(
                    "ij,ij->", a[:, lag:], b[:, :-lag]
                )
                negative = np.einsum(
                    "ij,ij->", a[:, :-lag], b[:, lag:]
                )
                correlation[center + lag] -= positive
                correlation[center - lag] -= negative
        correlation /= pair_count
        norm = n_bins * float(a.std(axis=1).mean()) * float(b.std(axis=1).mean())
    if norm > 0:
        correlation /= norm
    return lags, correlation


def spike_cross_correlogram(
    spike_times,
    spike_indices,
    n_neurons,
    duration,
    bin_size=0.001,
    max_lag=0.05,
    other_spike_times=None,
    other_spike_indices=None,
    other_n_neurons=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Lag-resolved cross-correlogram of binned spike trains.

    Bins raw spike times at ``bin_size`` (see ``binned_spike_trains``) and
    returns ``average_cross_correlogram`` over lags up to ``max_lag``. With a
    single population the within-population correlogram is returned with self
    pairs removed; pass ``other_spike_times``/``other_spike_indices``/
    ``other_n_neurons`` to correlate between two populations.
    """
    trains_a = binned_spike_trains(
        spike_times, spike_indices, n_neurons, duration, bin_size
    )
    if other_spike_times is None:
        return average_cross_correlogram(
            trains_a, bin_size=bin_size, max_lag=max_lag
        )
    if other_spike_indices is None or other_n_neurons is None:
        raise ValueError(
            "other_spike_indices and other_n_neurons are required for a "
            "between-population correlogram"
        )
    trains_b = binned_spike_trains(
        other_spike_times, other_spike_indices, other_n_neurons, duration, bin_size
    )
    return average_cross_correlogram(
        trains_a, trains_b, bin_size=bin_size, max_lag=max_lag
    )


def shift_predicted_correlogram(
    trials,
    bin_size=0.001,
    max_lag=0.05,
    other_trials=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Trial-shuffle shift-predictor-corrected mean correlogram.

    ``trials`` is a sequence of mean-centered ``(n_neurons, n_bins)`` binned
    spike-count matrices, one per recording (trial/seed) of the same stimulus.
    ``other_trials`` optionally supplies a second population's trials of the
    same length, turning this into a between-population correlogram.

    Returns ``(lags, raw, shift, corrected)`` with ``corrected = raw - shift``.
    ``raw`` averages within-trial correlations (self pairs excluded for a
    within-population comparison). ``shift`` averages between-trial
    correlations over all ordered pairs of distinct trials. For a
    within-population comparison, matching neuron indices are excluded from
    these cross-trial pairs too, so raw and shift use the same neuron-pair
    population. For a between-population comparison, all cross-population
    pairs are included. The shift predictor preserves correlations shared
    across trials while disrupting trial-specific spike timing.
    """
    trials = [np.asarray(trial, dtype=float) for trial in trials]
    n_trials = len(trials)
    max_lag_bins = int(round(max_lag / bin_size))
    lags = np.arange(-max_lag_bins, max_lag_bins + 1) * bin_size
    zeros = np.zeros(lags.size)
    if n_trials == 0:
        return lags, zeros, zeros, zeros

    if other_trials is None:
        within = True
        other_trials = trials
    else:
        within = False
        other_trials = [np.asarray(trial, dtype=float) for trial in other_trials]
        if len(other_trials) != n_trials:
            raise ValueError("trials and other_trials must have the same length")

    def mean_over(pairs):
        total = np.zeros(lags.size)
        count = 0
        for a, b in pairs:
            _, curve = average_cross_correlogram(
                a,
                b,
                bin_size=bin_size,
                max_lag=max_lag,
                exclude_matching_indices=within and b is not None,
            )
            total += curve
            count += 1
        return total / count if count else zeros.copy()

    raw_pairs = []
    for k in range(n_trials):
        raw_pairs.append((trials[k], None if within else other_trials[k]))
    raw = mean_over(raw_pairs)

    shift_pairs = []
    for k in range(n_trials):
        for l in range(n_trials):
            if k != l:
                shift_pairs.append((trials[k], other_trials[l]))
    shift = mean_over(shift_pairs)

    return lags, raw, shift, raw - shift


def correlogram_lag0(lags, correlation) -> float:
    """Return the correlation value at the bin nearest zero lag."""
    lags = np.asarray(lags, dtype=float)
    correlation = np.asarray(correlation, dtype=float)
    if correlation.size == 0:
        return float("nan")
    return float(correlation[int(np.argmin(np.abs(lags)))])


def correlogram_peak(lags, correlation) -> tuple[float, float]:
    """Return ``(peak_value, signed_lag_s)`` of the largest-magnitude bin.

    Searches every lag including zero. ``peak_value`` keeps the sign of the
    correlation at the peak; ``signed_lag_s`` is that bin's lag in seconds.
    """
    lags = np.asarray(lags, dtype=float)
    correlation = np.asarray(correlation, dtype=float)
    if correlation.size == 0:
        return float("nan"), float("nan")
    index = int(np.argmax(np.abs(correlation)))
    return float(correlation[index]), float(lags[index])


def correlogram_fwhm(lags, correlation) -> float:
    """Full width at half magnitude of the correlogram peak, in seconds.

    The peak is the largest-magnitude bin (lag 0 included). Returns NaN when
    the correlogram is flat, its peak is non-finite, or the half-magnitude
    region is truncated by the lag window edge.
    """
    lags = np.asarray(lags, dtype=float)
    correlation = np.asarray(correlation, dtype=float)
    if correlation.size == 0:
        return float("nan")
    peak_index = int(np.argmax(np.abs(correlation)))
    peak = abs(float(correlation[peak_index]))
    if not np.isfinite(peak) or peak == 0.0:
        return float("nan")
    half = peak / 2.0
    magnitude = np.abs(correlation)
    left = peak_index
    while left > 0 and magnitude[left - 1] >= half:
        left -= 1
    right = peak_index
    while right < magnitude.size - 1 and magnitude[right + 1] >= half:
        right += 1
    if left == 0 or right == magnitude.size - 1:
        return float("nan")
    if lags.size < 2:
        return float("nan")
    bin_size = float(lags[1] - lags[0])
    return float(right - left) * bin_size


def correlogram_baseline(lags, correlation, cutoff_s: float = 0.02) -> float:
    """Mean correlation at absolute lags greater than ``cutoff_s`` seconds."""
    lags = np.asarray(lags, dtype=float)
    correlation = np.asarray(correlation, dtype=float)
    mask = np.abs(lags) > cutoff_s
    if not mask.any():
        return float("nan")
    return float(np.mean(correlation[mask]))


def vector_strength(spike_times, freq: float, t0: float = 0.0) -> float:
    """
    Vector strength of spike times to a reference rhythm:

    1. Convert spike times to phases of the reference rhythm
    2. Make a unit vector for each phase
    3. Take the mean of those unit vectors
    4. The length of the mean vector is the vector strength

    """
    spike_times = np.asarray(spike_times, dtype=float)
    if spike_times.size == 0 or freq <= 0:
        return float("nan")
    phase = 2.0 * np.pi * freq * (spike_times - t0)
    return float(np.abs(np.mean(np.exp(1j * phase))))


def mean_vector_strength(spike_times, spike_indices, n_neurons, freq: float, t0: float = 0.0, min_spikes: int = 5) -> float:
    """
    Vector strength averaged over neurons instead of over all spikes.

    1. Remove spikes from neuron indices outside [0, n_neurons]
    2. Give each spike a unit vector at its phase
    3. Sum the vectors separately for each neuron (real and imaginary parts)
    4. For each neuron with at least min_spikes spikes, VS = |sum| / count
    5. Return the mean across those neurons
    """
    spike_times = np.asarray(spike_times, dtype=float)
    spike_indices = np.asarray(spike_indices, dtype=np.int64)
    if spike_times.size == 0 or spike_times.size != spike_indices.size or freq <= 0:
        return float("nan")
    valid = (spike_indices >= 0) & (spike_indices < n_neurons)
    spike_times = spike_times[valid]
    spike_indices = spike_indices[valid]
    if spike_indices.size == 0:
        return float("nan")
    z = np.exp(1j * 2.0 * np.pi * freq * (spike_times - t0))
    counts = np.bincount(spike_indices, minlength=int(n_neurons)).astype(float)
    sums = np.bincount(spike_indices, weights=z.real, minlength=int(n_neurons)) \
        + 1j * np.bincount(spike_indices, weights=z.imag, minlength=int(n_neurons))
    active = counts >= min_spikes
    if active.sum() == 0:
        return float("nan")
    per = np.abs(sums[active]) / counts[active]
    return float(np.mean(per))
