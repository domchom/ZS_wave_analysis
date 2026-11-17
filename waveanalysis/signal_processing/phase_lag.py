import numpy as np

def calc_indv_phase_lag_workflow(
    bin_values: np.ndarray,
    indv_periods: np.ndarray,
    img_props: dict,
    bandwidth: float = 0.5
) -> (np.ndarray, np.ndarray): # type: ignore
    '''
    Calculate the phase lag of each bin relative to the cell average signal, and the phase-locking
    value (PLV) of that lag, for each channel.

    For each frame, the instantaneous phase of a bin is compared to the instantaneous phase of the
    cell average signal (the mean of all bins). The phase lag is the circular mean of that difference
    (positive = bin runs ahead of the cell average, negative = bin runs behind). The PLV is the length
    of the mean difference vector: 1 means the gap is the same every cycle, 0 means the gap is noise.

    Args:
        bin_values (np.ndarray): The input bin values.
        indv_periods (np.ndarray): The individual periods (in frames) for each channel and bin.
        img_props (dict): A dictionary containing image properties.
        bandwidth (float): Fractional half-width of the band-pass filter around the dominant frequency.

    Returns:
        np.ndarray: The phase lag (radians, -pi to pi) for each channel and bin.
        np.ndarray: The PLV (0 to 1) for each channel and bin.
    '''
    # Extract image properties from the dictionary
    num_channels = img_props['num_channels']
    num_bins = img_props['num_bins']
    analysis_type = img_props['analysis_type']

    # Initialize arrays to store the phase lags and PLVs
    indv_phase_lags = np.full(shape=(num_channels, num_bins), fill_value=np.nan)
    indv_plvs = np.full(shape=(num_channels, num_bins), fill_value=np.nan)

    for channel in range(num_channels):
        # Arrange signals as (bins, frames)
        signals = bin_values[:, channel, :].T if analysis_type == 'standard' else bin_values[channel]
        signals = np.asarray(signals, dtype=float)

        # Cell average signal, ignoring bins that are entirely NaN
        valid_bins = ~np.any(np.isnan(signals), axis=1)
        if not np.any(valid_bins):
            continue
        reference = np.mean(signals[valid_bins], axis=0)

        # Dominant period of the channel in frames; fall back to the reference spectrum if no periods were found
        period = np.nanmedian(indv_periods[channel]) if np.any(~np.isnan(indv_periods[channel])) else np.nan
        if np.isnan(period):
            period = calc_dominant_period(signal=reference)
        if np.isnan(period):
            continue

        # Instantaneous phase of the reference
        ref_analytic = calc_analytic_signal(signal=reference, period=period, bandwidth=bandwidth)
        if ref_analytic is None:
            continue

        for bin in np.flatnonzero(valid_bins):
            bin_analytic = calc_analytic_signal(signal=signals[bin], period=period, bandwidth=bandwidth)
            if bin_analytic is None:
                continue
            phase_lag, plv = calc_indv_phase_lag(signal_analytic=bin_analytic, reference_analytic=ref_analytic)
            indv_phase_lags[channel, bin] = phase_lag
            indv_plvs[channel, bin] = plv

    return indv_phase_lags, indv_plvs

def calc_indv_phase_lag(
    signal_analytic: np.ndarray,
    reference_analytic: np.ndarray
) -> (float, float): # type: ignore
    '''
    Space saving function to calculate the phase lag and PLV between two analytic signals.
    '''
    # Unit vector of the phase difference at every frame
    phase_diff = np.angle(signal_analytic * np.conj(reference_analytic))
    mean_vector = np.mean(np.exp(1j * phase_diff))

    return np.angle(mean_vector), np.abs(mean_vector)

def calc_analytic_signal(
    signal: np.ndarray,
    period: float,
    bandwidth: float
) -> np.ndarray:
    '''
    Band-pass the signal around 1/period and return its analytic signal (Hilbert transform done in
    the frequency domain). Returns None if the signal is flat or has no power in the band.
    '''
    signal = signal - np.mean(signal)
    # remove linear trend (e.g., bleaching) so it doesn't leak into the band
    frames = np.arange(signal.shape[0])
    signal = signal - np.polyval(np.polyfit(frames, signal, 1), frames)
    if np.allclose(signal, 0):
        return None

    num_frames = signal.shape[0]
    spectrum = np.fft.fft(signal)
    freqs = np.fft.fftfreq(num_frames)

    # keep only positive frequencies within the band, doubled (analytic signal)
    center_freq = 1 / period
    in_band = (freqs > center_freq * (1 - bandwidth)) & (freqs < center_freq * (1 + bandwidth))
    if not np.any(in_band):
        # band narrower than the frequency resolution; keep the closest positive bin
        positive = np.flatnonzero(freqs > 0)
        in_band = np.zeros_like(in_band)
        in_band[positive[np.argmin(np.abs(freqs[positive] - center_freq))]] = True

    analytic_spectrum = np.zeros_like(spectrum)
    analytic_spectrum[in_band] = 2 * spectrum[in_band]
    if np.allclose(analytic_spectrum, 0):
        return None

    return np.fft.ifft(analytic_spectrum)

def calc_dominant_period(signal: np.ndarray) -> float:
    '''
    Space saving function to estimate the period (in frames) from the peak of the power spectrum.
    '''
    signal = signal - np.mean(signal)
    power = np.abs(np.fft.rfft(signal)) ** 2
    freqs = np.fft.rfftfreq(signal.shape[0])
    if power.shape[0] < 2 or np.allclose(power[1:], 0):
        return np.nan
    # ignore the DC component
    peak_freq = freqs[1:][np.argmax(power[1:])]

    return 1 / peak_freq
