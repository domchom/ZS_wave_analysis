import numpy as np
import matplotlib.pyplot as plt
from waveanalysis.housekeeping.housekeeping_functions import get_channel_name
from waveanalysis.plotting.style import style_context, apply_dark
from waveanalysis.image_props.roi_mask import expand_to_grid

def plot_phase_lag_workflow(
    img_metrics: dict,
    img_props: dict,
    dark_plots: bool = False
) -> dict:
    '''
    Plot the phase lag and phase-locking value (PLV) summary for each channel.

    Args:
        img_metrics (dict): A dictionary containing image parameters.
        img_props (dict): A dictionary containing image properties.
        dark_plots (bool): Whether to use the dark theme.

    Returns:
        dict: A dictionary containing the phase lag figures for each channel.
    '''
    # Extract image properties from the dictionary
    num_channels = img_props['num_channels']
    indv_phase_lags = img_metrics['Phase Lag']
    indv_plvs = img_metrics['PLV']

    # Initialize dictionary to store the phase lag figures
    phase_lag_figs = {}

    # Loop through each channel and generate the phase lag figure
    for channel in range(num_channels):
        phase_lag_figs[f'Ch{channel + 1} Phase Lag'] = return_phase_lag_figure(
            phase_lags=indv_phase_lags[channel],
            plvs=indv_plvs[channel],
            channel_name=get_channel_name(img_props.get('channel_names'), channel),
            img_props=img_props,
            dark_plots=dark_plots)

    return phase_lag_figs

def return_phase_lag_figure(
    phase_lags: np.ndarray,
    plvs: np.ndarray,
    channel_name: str,
    img_props: dict,
    dark_plots: bool = False
) -> plt.Figure:
    '''
    Space saving function to return phase lag figures
    '''
    with style_context(dark_plots):
        fig = plt.figure(figsize=(15, 4.5))
        ax_lag = fig.add_subplot(1, 3, 1)
        ax_plv = fig.add_subplot(1, 3, 2)
        ax_polar = fig.add_subplot(1, 3, 3, projection='polar')
        bad_color = '0.25' if dark_plots else 'lightgray'

        if img_props['analysis_type'] == 'standard':
            # Reshape the bins back into the spatial grid of boxes
            grid_shape = (img_props['num_x_bins'], img_props['num_y_bins'])
            lag_cmap = plt.get_cmap('twilight_shifted').copy()
            lag_cmap.set_bad(bad_color)
            plv_cmap = plt.get_cmap('hot').copy()
            plv_cmap.set_bad(bad_color)

            # (bins outside an ROI crop come back as NaN and show as 'bad')
            lag_grid = expand_to_grid(phase_lags, img_props).reshape(grid_shape)
            plv_grid = expand_to_grid(plvs, img_props).reshape(grid_shape)
            lag_im = ax_lag.imshow(lag_grid, cmap=lag_cmap, vmin=-np.pi, vmax=np.pi)
            lag_cbar = fig.colorbar(lag_im, ax=ax_lag, ticks=[-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
            lag_cbar.ax.set_yticklabels(['±π', '-π/2 (behind)', '0', 'π/2 (ahead)', '±π'])
            plv_im = ax_plv.imshow(plv_grid, cmap=plv_cmap, vmin=0, vmax=1)
            fig.colorbar(plv_im, ax=ax_plv)
            for ax in [ax_lag, ax_plv]:
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(False)
        else:
            # Kymograph bins are positions along a line
            positions = np.arange(1, phase_lags.shape[0] + 1)
            ax_lag.plot(positions, phase_lags)
            ax_lag.axhline(0, color='gray', linewidth=0.8, linestyle='--')
            ax_lag.set_ylim(-np.pi, np.pi)
            ax_lag.set_yticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
            ax_lag.set_yticklabels(['-π', '-π/2', '0', 'π/2', 'π'])
            ax_lag.set_xlabel('Bin')
            ax_lag.set_ylabel('Phase lag (rad, + = ahead)')
            ax_plv.plot(positions, plvs, color='tab:red')
            ax_plv.set_ylim(0, 1)
            ax_plv.set_xlabel('Bin')
            ax_plv.set_ylabel('PLV')

        ax_lag.set_title(f'{channel_name} phase lag vs cell average')
        ax_plv.set_title(f'{channel_name} PLV (lag reliability)')

        # Each bin as a point at its lag angle, with radius = PLV, plus the population mean vector
        valid = np.isfinite(phase_lags) & np.isfinite(plvs)
        ax_polar.scatter(phase_lags[valid], plvs[valid], s=10, color='tab:cyan' if dark_plots else 'teal', alpha=0.6)
        if np.any(valid):
            mean_vector = np.mean(plvs[valid] * np.exp(1j * phase_lags[valid]))
            ax_polar.annotate('', xy=(np.angle(mean_vector), np.abs(mean_vector)), xytext=(0, 0),
                              arrowprops=dict(arrowstyle='->', color='darkorange', lw=2))
        ax_polar.set_ylim(0, 1)
        ax_polar.grid(True)
        ax_polar.set_title(f'{channel_name} bin lags (radius = PLV)', pad=15)

        apply_dark(fig, [ax_lag, ax_plv, ax_polar], dark_plots)
        fig.subplots_adjust(wspace=0.4)
        plt.close(fig)

    return fig
