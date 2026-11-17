import os
import re
import sys
import datetime
import numpy as np

def make_log(
    directory: str,
    log_params: dict
) -> None:
    """
    Creates a log file with the current timestamp and writes the log parameters to it.

    Args:
        directory (str): The directory where the log file will be created.
        log_params (dict): A dictionary containing the log parameters.
    """
    now = datetime.datetime.now()
    log_path = os.path.join(directory, f"!log-{now.strftime('%Y%m%d%H%M')}.txt")
    with open(log_path, "w") as log_file:
        log_file.write("\n" + now.strftime("%Y-%m-%d %H:%M") + "\n")
        for key, value in log_params.items():
            log_file.write('%s: %s\n' % (key, value))

def group_name_error_check(
    file_names: list[str],
    group_names: list[str],
    log_params: dict
) -> None:
    """
    Check for errors in matching file names to group names.

    Args:
        file_names (list[str]): List of file names.
        group_names (list[str]): List of group names.
        log_params (dict): Dictionary to store log parameters.

    Raises:
        SystemExit: If a file has multiple group names or if a group was specified but not matched to a file name.
    """
    
    # list of groups that matched to file names
    groups_found = np.unique([group for group in group_names for file in file_names if group in file]).tolist()

    # dictionary of file names and their corresponding group names
    uniqueDic = {file : [group for group in group_names if group in file] for file in file_names}

    for file_name, matching_groups in uniqueDic.items():
        # if a file doesn't have a group name, log it but still run the script
        if len(matching_groups) == 0:
            log_params["Group Matching Errors"].append(f'{file_name} was not matched to a group')

        # if a file has multiple groups names, raise error and exit the script
        elif len(matching_groups) > 1:
            print('****** ERROR ******',
                f'\n{file_name} matched to multiple groups: {matching_groups}',
                '\nPlease fix errors and try again.',
                '\n****** ERROR ******')
            sys.exit()

    # if a group was specified but not matched to a file name, raise error and exit the script
    if len(groups_found) != len(group_names):
        print("****** ERROR ******",
            "\nOne or more groups were not matched to file names",
            f"\nGroups specified: {group_names}",
            f"\nGroups found: {groups_found}",
            "\n****** ERROR ******")
        sys.exit()

def sanitize_filename(name: str) -> str:
    '''
    Make a metric/plot name safe to use as a filename: replace characters
    (like '/') that would otherwise be interpreted as path separators, and drop
    the space between a channel label and its number ('Ch 1' -> 'Ch1') so plot
    filenames match the combo style ('Ch1-Ch2').
    '''
    name = name.replace('/', '-')
    name = re.sub(r'\bCh (\d)', r'Ch\1', name)
    return name


def categorize_metric(metric_name: str) -> str:
    '''
    Map a parameter/metric name to a subfolder name so that related group
    comparison outputs are grouped together. Order matters: inter-channel
    shift metrics (e.g. 'Peak Shift') are checked before peak properties so
    they don't get miscategorized.
    '''
    # Normalize so plot titles ('Mean Peak Shift') and csv filenames
    # ('mean_peak_shift_means.csv') categorize the same way.
    name = metric_name.lower().replace('_', ' ')
    # Edge-timing landmarks: rise/fall durations and their difference
    # (checked before shift/diff so 'Rise minus Fall Duration' lands here).
    if 'duration' in name:
        return 'Landmark'
    # Phase lag vs the cell average and its phase-locking value (checked before
    # 'shift' so these don't land in Channel_Shifts)
    if 'phase lag' in name or 'plv' in name:
        return 'Phase_Lag'
    # Edge-vs-apex comparisons: rising/falling-edge shift minus the peak shift
    if 'diff' in name:
        return 'Edge_vs_Peak_Shifts'
    # Whole inter-channel offsets: CCF shift, phase shift, and landmark
    # (peak/rise/fall) shifts between channels
    if 'shift' in name:
        return 'Channel_Shifts'
    # Rising/falling edge steepness: mean/max slopes and their ratio
    if 'slope' in name:
        return 'Slope_Properties'
    # Peak shape properties: width, amplitude, min/max
    if 'peak' in name:
        return 'Peak_Properties'
    if 'period' in name:
        return 'Period'
    if 'signal' in name:
        return 'Signal_Intensity'
    return 'Other'


def save_plots(
    dict_of_plots: dict,
    save_path: str,
    group_by_metric: bool = False
) -> None:
    '''
    Save all plots in a dictionary to a specified path.

    If group_by_metric is True, each plot is saved into a subfolder named after
    its metric category (see categorize_metric) so related plots group together.
    '''
    for plot_name, plot in dict_of_plots.items():
        # sanitize plot name so characters like '/' aren't treated as path separators
        safe_plot_name = sanitize_filename(plot_name)
        target_dir = save_path
        if group_by_metric:
            target_dir = os.path.join(save_path, categorize_metric(plot_name))
            os.makedirs(target_dir, exist_ok=True)
        plot.savefig(os.path.join(target_dir, f'{safe_plot_name}.png'))

def match_group_to_file(
    name_wo_ext: str, 
    group_names: list[str]
) -> str:
    '''
    Match a group name to a file name
    '''
    group_name = None # default value
    if group_names != ['']:
        try:
            group_name = [group for group in group_names if group in name_wo_ext][0]
        except IndexError:
            pass

    return group_name     

def get_channel_combos(num_channels: int) -> list[list[int]]:
    '''
    Get all possible combinations of channels for cross-correlation
    '''
    channels = list(range(num_channels))
    channel_combos = []
    for i in range(num_channels):
        for j in channels[i+1:]:
            channel_combos.append([channels[i],j])

    return channel_combos

def get_channel_name(channel_names: list, channel_index: int) -> str:
    '''
    Display name for a channel, used in plot titles/legends/axes. Falls back to
    the default 'Ch{n}' when no custom name is provided for that channel.

    Args:
        channel_names (list): Optional list of custom names (blanks allowed).
        channel_index (int): Zero-based channel index.
    '''
    if channel_names and channel_index < len(channel_names):
        channel_name = str(channel_names[channel_index]).strip()
        if channel_name:
            return channel_name
    return f'Ch{channel_index + 1}'

def get_channel_combo_name(channel_names: list, combo: list) -> str:
    '''
    Display name for a channel pair, e.g. 'Actin-Myosin' or 'Ch1-Ch2'.
    '''
    return f'{get_channel_name(channel_names, combo[0])}-{get_channel_name(channel_names, combo[1])}'

def relabel_channels(text: str, channel_names: list) -> str:
    '''
    Substitute default channel tokens ('Ch 1'/'Ch1', etc.) with custom names in a
    display string (used for group-comparison titles, which derive from CSV
    column names). Leaves the string untouched for channels with no custom name.
    '''
    if not channel_names:
        return text
    for i, name in enumerate(channel_names):
        name = str(name).strip()
        if name:
            text = text.replace(f'Ch {i + 1}', name).replace(f'Ch{i + 1}', name)
    return text

def _metric_display_replacements(edge_height_fraction: float = None) -> tuple:
    if edge_height_fraction is None:
        rise_shift = 'rising-edge shift'
        fall_shift = 'falling-edge shift'
        rise_duration = 'rise duration'
        fall_duration = 'fall duration'
        rise_minus_fall_duration = 'rise duration minus fall duration'
    else:
        pct = f'{int(round(float(edge_height_fraction) * 100))}%'
        rise_shift = f'{pct} rising-edge shift'
        fall_shift = f'{pct} falling-edge shift'
        rise_duration = f'rise duration ({pct} to apex)'
        fall_duration = f'fall duration (apex to {pct})'
        rise_minus_fall_duration = 'rise duration minus fall duration'

    # Ordered longest/most-specific first so no earlier .replace() corrupts a
    # later match (e.g. 'Peak Apex Offset' before 'Peak Apex'; the hyphenated
    # 'Peak-Apex Shift' never collides with the spaced 'Peak Apex'). Keys are the
    # renamed output column names (see summarize_images._METRIC_OUTPUT_NAMES).
    # 'CCF Shift' also lowercases the plural inside 'Pcnt No CCF Shifts'.
    return (
    ('CCF % Phase Shift', 'CCF phase shift'),
    ('Rise-Apex Shift Diff', 'rising-edge minus apex shift'),
    ('Fall-Apex Shift Diff', 'falling-edge minus apex shift'),
    ('Peak-Apex Shift', 'peak-apex shift'),
    ('Rising-Edge Shift', rise_shift),
    ('Falling-Edge Shift', fall_shift),
    ('CCF Shift', 'CCF shift'),
    ('Peak Rel Amp', 'relative peak amplitude'),
    ('Peak Apex Offset', 'peak apex offset'),
    ('Peak Amp', 'peak amplitude'),
    ('Peak Width', 'peak width'),
    ('Peak Area', 'peak area'),
    ('Peak Apex', 'peak apex'),
    ('Peak Baseline', 'peak baseline'),
        ('Rise minus Fall Duration', rise_minus_fall_duration),
        ('Rise Duration', rise_duration),
        ('Fall Duration', fall_duration),
    ('StdDev', 'SD'),
    ('Pcnt No', 'percent without'),
    )

def relabel_metric_text(text: str, channel_names: list = None, edge_height_fraction: float = None) -> str:
    '''
    Convert internal metric/column text into display wording for plot labels.
    This intentionally does not change filenames, dataframe columns, or saved
    statistics keys.
    '''
    text = relabel_channels(text, channel_names)
    for old, new in _metric_display_replacements(edge_height_fraction):
        text = text.replace(old, new)
    return text

def metric_unit(name: str) -> str:
    '''
    Physical unit for a metric column name, for axis labels. Returns '' for
    dimensionless metrics (ratios) and counts. Matched on the (renamed) column
    text, most-specific substrings first.

    AU = arbitrary intensity units; s = seconds.
    '''
    if 'Phase Shift' in name:          # CCF % Phase Shift
        return '% of period'
    if 'Pcnt No' in name:              # detection-failure percentage
        return '%'
    if 'Slope Ratio' in name:          # dimensionless
        return ''
    if 'Slope' in name:                # rising/falling/max slopes
        return 'AU/s'
    if 'Peak Area' in name:
        return 'AU·s'
    if 'Rel Amp' in name:              # amplitude ratio, dimensionless
        return ''
    if ('Shift' in name or 'Period' in name or 'Duration' in name
            or 'Peak Width' in name or 'Apex Offset' in name):
        return 's'
    if ('Peak Amp' in name or 'Peak Apex' in name
            or 'Peak Baseline' in name or 'Signal' in name):
        return 'AU'
    return ''                          # Num Bins and anything unrecognized

def threshold_check(
    threshold: float,
    log_params: dict
) -> None:
    '''
    Check if the ACF peak prominence threshold is greater than 1
    '''
    if threshold > 1:
        log_params["Errors"].append("The ACF peak prominence can not be greater than 1")
        log_params["Errors"].append("Set 'ACF peak prominence threshold' to a value between 0 and 1")
        log_params["Errors"].append("More realistically, a value between 0 and 0.5")
    
def check_if_wave_tracks_created(
    wave_tracks,
    log_params: dict,
    file_name: str
) -> None:
    '''
    Check if wave tracks were created
    '''
    if len(wave_tracks) == 0:
        log_params["Errors"].append(f'No wave tracks were found for {file_name}')

def check_wave_track_coords(
    wave_tracks,
    log_params: dict,
    file_name: str,
    num_columns: int,
    num_frames: int
) -> None:
    """
    Check if the coordinates of wave tracks are within the image boundaries.

    Args:
        wave_tracks (list): List of wave tracks.
        log_params (dict): Dictionary to store log parameters.
        file_name (str): Name of the file being processed.
        num_columns (int): Number of columns in the image.
        num_frames (int): Number of frames in the image.
    """
    for track in wave_tracks:
        # get the x and y coordinates of the wave track
        x1, x2 = track[0][1], track[1][1]
        y1, y2 = track[0][0], track[1][0]
        # check if the coordinates are within the image boundaries
        if x1 < 0 or x1 >= num_columns or x2 < 0 or x2 >= num_columns or y1 < 0 or y1 >= num_frames or y2 < 0 or y2 >= num_frames:
            print(f"****** WARNING ******",
                f"\nAll lines are not drawn within the image for {file_name}",
                "\n****** WARNING ******")
            log_params['Errors'].append(f'All lines are not drawn within the image for {file_name}')

def check_frame_interval(
    frame_interval: float,
    log_params: dict,
    file_name: str
) -> float:
    """
    Check the validity of the frame interval and provide a default value if necessary.

    Args:
        frame_interval (float): The frame interval to be checked.
        log_params (dict): A dictionary containing log parameters.
        file_name (str): The name of the file being processed.

    Returns:
        float: The validated frame interval.
    """
    if frame_interval == None or frame_interval == 0 or np.isnan(frame_interval):
        print(f"****** WARNING ******",
            f"\n{file_name} frame interval is 0 or not provided. All statistics and plots will be created with a frame interval of 1 sec.",
            "\n****** WARNING ******")
        log_params['Errors'].append(f'{file_name} frame interval is 0 or not provided. All statistics and plots will be created with a frame interval of 1 sec.')

        # set frame interval to 1 if it is not provided or 0
        frame_interval = 1

    elif frame_interval > 1000:
        print(f"****** WARNING ******",
            f"\n{file_name} frame interval is {frame_interval} seconds, which is unusually large.",
            "\nImageJ/Fiji stores 'finterval' in seconds. If your software stores it in milliseconds,",
            "\nthe reported periods, shifts, and phase shifts will be 1000x too large.",
            "\n****** WARNING ******")
        log_params['Errors'].append(f'{file_name} frame interval is {frame_interval} s — verify units (expected seconds, not ms)')

    return frame_interval
