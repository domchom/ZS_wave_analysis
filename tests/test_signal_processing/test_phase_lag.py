import numpy as np
from waveanalysis.signal_processing import calc_indv_phase_lag_workflow

def make_bin_values(lags, noise, num_frames=60, period=12, seed=0):
    rng = np.random.default_rng(seed)
    frames = np.arange(num_frames)
    bins = [np.sin(2 * np.pi * frames / period + lag) + 5 + noise[i] * rng.standard_normal(num_frames)
            for i, lag in enumerate(lags)]
    # shape (frames, channels, bins) as in the standard workflow
    return np.stack(bins, axis=1)[:, None, :]

def test_phase_lag_recovers_known_lags():
    lags = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    bin_values = make_bin_values(lags, noise=np.zeros(5))
    img_props = {'num_channels': 1, 'num_bins': 5, 'analysis_type': 'standard'}
    phase_lags, plvs = calc_indv_phase_lag_workflow(bin_values, np.full((1, 5), 12.0), img_props)
    # reference is the mean of symmetric lags, so estimated lags should match the imposed ones
    np.testing.assert_allclose(phase_lags[0], lags, atol=0.05)
    np.testing.assert_allclose(plvs[0], 1, atol=0.02)

def test_noisy_bins_have_lower_plv():
    lags = np.zeros(4)
    bin_values = make_bin_values(lags, noise=np.array([0.05, 0.05, 3.0, 3.0]))
    img_props = {'num_channels': 1, 'num_bins': 4, 'analysis_type': 'standard'}
    _, plvs = calc_indv_phase_lag_workflow(bin_values, np.full((1, 4), np.nan), img_props)
    assert plvs[0, :2].min() > plvs[0, 2:].max()

def test_flat_bin_returns_nan():
    bin_values = make_bin_values(np.zeros(3), noise=np.zeros(3))
    bin_values[:, 0, 2] = 5.0
    img_props = {'num_channels': 1, 'num_bins': 3, 'analysis_type': 'standard'}
    phase_lags, plvs = calc_indv_phase_lag_workflow(bin_values, np.full((1, 3), 12.0), img_props)
    assert np.isnan(phase_lags[0, 2]) and np.isnan(plvs[0, 2])
