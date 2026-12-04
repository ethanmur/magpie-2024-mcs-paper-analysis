#%%

import os
import sys
from pathlib import Path
from datetime import datetime
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import cartopy.crs as ccrs
import pandas as pd
import metpy.calc as mpcalc
from metpy.plots import SkewT
from metpy.units import units

# project paths (mirrors synoptic_overview.py)
path_project = Path(__file__).parent.parent
path_figures = str(path_project) + "/figures/"
path_data    = str(path_project) + "/data/"
path_code    = str(path_project) + "/code/"
sys.path.append(path_code)

import synoptic_overview


# ---------------------------------------------------------------------------
# Skew-T builder
# ---------------------------------------------------------------------------

def make_skewt(fig, subplot_spec, filepath, filename,
               panel_label=None, xlims=[15, 30], ylims=[1020, 680],
               add_leg=True, xtick_step=None, aspect=None):
    """
    Build a Skew-T Log-P diagram on the given GridSpec subplot position.

    Parameters
    ----------
    fig          : matplotlib Figure
    subplot_spec : GridSpec SubplotSpec (e.g. gs[0, 1])
    filepath     : directory containing the dropsonde NC file
    filename     : NC filename
    panel_label  : single character for the upper-left panel label, e.g. 'b'
    xlims        : [Tmin, Tmax] temperature axis limits (deg C)
    ylims        : [pmax, pmin] pressure axis limits (hPa)
    xtick_step   : if set, temperature tick spacing in deg C (e.g. 5)

    Returns
    -------
    skew : MetPy SkewT object (access axes via skew.ax)
    """
    label_fs = plt.rcParams['axes.labelsize']
    tick_fs  = plt.rcParams['xtick.labelsize']

    # --- load and coarsen data ------------------------------------------------
    data        = xr.open_dataset(filepath + filename)
    data_coarse = data.coarsen(time_since_launch=2, boundary='trim').mean()
    p  = data_coarse.pres
    T  = data_coarse.tdry
    Td = data_coarse.dp
    u  = data_coarse.u_wind
    v  = data_coarse.v_wind

    # --- create SkewT on the given GridSpec position --------------------------
    # MetPy fixes the axes aspect (default 80.5); pass a larger value for a taller box
    skew = SkewT(fig, rotation=45, subplot=subplot_spec,
                 **({} if aspect is None else {'aspect': aspect}))

    lw = 2.0
    skew.plot(p, T,  'r', label='T',      lw=lw)
    skew.plot(p, Td, 'b', label='$T_d$',  lw=lw)

    # wind barbs at log-spaced pressure levels
    interval = np.logspace(2, 3, 40) * units.hPa
    idx = mpcalc.resample_nn_1d(p * units.hPa, interval)
    skew.plot_barbs(pressure=p[idx], u=u[idx], v=v[idx])
    skew.ax.collections[-1].set_clip_on(False)

    skew.ax.set_ylim(ylims)
    skew.ax.set_xlim(xlims)

    # --- reference lines ------------------------------------------------------
    lw2 = 0.7
    skew.ax.axvline(0 * units.degC, linestyle='--', color='blue', alpha=0.3)
    skew.plot_dry_adiabats(lw=lw2,   alpha=0.3)
    skew.plot_moist_adiabats(lw=lw2, alpha=0.3)
    skew.plot_mixing_lines(lw=lw2,   alpha=0.3)

    # shaded isotherms
    x1 = np.linspace(-100, 40, 8)
    x2 = np.linspace(-90,  50, 8)
    for i in range(8):
        skew.shade_area(y=[1100, 50], x1=x1[i], x2=x2[i],
                        color='gray', alpha=0.075, zorder=1)

    # --- labels and ticks -----------------------------------------------------
    skew.ax.set_xlabel('Temperature (°C)', fontsize=label_fs)
    skew.ax.set_ylabel('Pressure (hPa)',        fontsize=label_fs)
    skew.ax.tick_params(axis='both', which='both', labelsize=tick_fs)
    if xtick_step is not None:
        skew.ax.set_xticks(np.arange(np.ceil(xlims[0] / xtick_step) * xtick_step,
                                     xlims[1] + 1e-6, xtick_step))
    if add_leg:
        skew.ax.legend(fancybox=False, shadow=False,
                    facecolor='w', edgecolor='k', framealpha=1,
                    loc='upper right',
                    fontsize=plt.rcParams['legend.fontsize'], ncol=2)

    # --- panel label (upper-left) ---------------------------------------------
    if panel_label is not None:
        skew.ax.text(0.05, 0.95, f'({panel_label})',
                     transform=skew.ax.transAxes, ha='left', va='top',
                     fontsize=label_fs,
                     bbox=dict(facecolor='white', alpha=1.,
                               edgecolor='k', linewidth=1.2, pad=4))

    return skew


def _axbt_launch_locations():
    """(lons, lats) of AXBT launches, parsed from the data/axbt/*.dat headers.
    The launch line looks like: '20240715 162032  10.932  -59.126 N43RF ...'
    (files have CR-CR-LF line endings, so blank lines are skipped)."""
    path_axbt = str(path_project) + "/data/axbt/"
    lons_ax, lats_ax = [], []
    for f in sorted(os.listdir(path_axbt)):
        if not f.endswith('.dat'):
            continue
        with open(path_axbt + f) as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 4 and len(parts[0]) == 8 and parts[0].isdigit():
                    lats_ax.append(float(parts[2]))
                    lons_ax.append(float(parts[3]))
                    break
    return lons_ax, lats_ax


def _plot_axbt_launches(ax, lons, lats, pc):
    """Red x at each AXBT launch inside the (lons, lats) domain."""
    lons_ax, lats_ax = _axbt_launch_locations()
    for lo, la in zip(lons_ax, lats_ax):
        if lons[0] <= lo <= lons[1] and lats[0] <= la <= lats[1]:
            ax.scatter(lo, la, c='r', marker='x', s=80, linewidths=2.,
                       transform=pc, zorder=150)   # above dropsonde dots (zorder 100 in overlay_flight_data)


# ---------------------------------------------------------------------------
# Figure 1: intro overview — GOES + flight track + dropsonde locations
# ---------------------------------------------------------------------------

def goes_flight_overview():
    """
    Figure 1: single GOES-16 RGB panel with the full P-3 flight track
    (radar passes highlighted) and all dropsonde release locations in the domain.

    Saves to figures/figure1.png
    """
    lons = (-58.5, -52.5)
    lats = (8,     13)

    # --- bump font sizes for this figure only (restored at the end) -----------
    _orig_rc = {k: plt.rcParams[k] for k in
                ['axes.labelsize', 'axes.titlesize', 'xtick.labelsize',
                 'ytick.labelsize', 'legend.fontsize']}
    plt.rcParams.update({'axes.labelsize': 15, 'axes.titlesize': 15,
                         'xtick.labelsize': 12, 'ytick.labelsize': 12,
                         'legend.fontsize': 11})

    path_goes = str(path_project) + "/data/goes-level2-cold pool dropsondes/"
    goes_files = synoptic_overview.pull_files_helper(path_goes)
    print(f'GOES dropsonde file: {goes_files[0]}')
    ds = synoptic_overview.data_subset(path_goes, goes_files[0], lats, lons)

    asp_goes    = synoptic_overview._panel_aspect(lons, lats)
    goes_height = 4.0
    fig = plt.figure(figsize=(goes_height * asp_goes, goes_height))
    pc  = ccrs.PlateCarree()
    ax_a = fig.add_subplot(111, projection=pc)

    synoptic_overview.test_plot(ds, channel='rgb', lats=lats, lons=lons,
                                ax=ax_a, fig=fig,
                                show_colorbar=False,
                                show_lat=True, show_lon=True,
                                show_title_banner=False,
                                show_time=False,
                                panel_label=None)
    # test_plot's show_lat branch sets ylabel but skips xlabel; add it manually
    ax_a.set_xlabel("Longitude ($\degree$)", fontsize=plt.rcParams['axes.labelsize'])

    # load flight-level data
    fl_path = str(path_project) + "/data/flight-level/20240715I1_A.nc"
    fl_data = xr.open_dataset(fl_path, decode_times=False)
    x_time  = build_time_array(fl_data, axis_type='decimal')
    x_time  = xr.DataArray(x_time, coords={'Time': x_time})
    fl_data = fl_data.assign_coords(Time=x_time)

    fl_time_dec = fl_data.Time.values
    lats_fl_all = fl_data['LATref'].values
    lons_fl_all = fl_data['LONref'].values
    valid = np.isfinite(lats_fl_all) & np.isfinite(lons_fl_all)

    # full flight track
    ax_a.plot(lons_fl_all[valid], lats_fl_all[valid],
              color='k', lw=1.5, transform=pc, zorder=5)

    # colored segments for radar passes (decimal UTC hours)
    radar_passes = [([17.8, 18.3], 'red'),
                    ([18.95, 19.45], 'blue'),
                    ([20.2, 20.65], 'w')]
    for (t0, t1), color in radar_passes:
        mask = (fl_time_dec >= t0) & (fl_time_dec <= t1) & valid
        if np.any(mask):
            ax_a.plot(lons_fl_all[mask], lats_fl_all[mask],
                      color=color, lw=2.5, transform=pc, zorder=6)

    # dropsonde dots for every sonde whose release location falls within domain
    drop_path  = str(path_project) + "/data/dropsondes/"
    drop_files_all = synoptic_overview.pull_files_helper(drop_path)
    for df in drop_files_all:
        try:
            d = xr.open_dataset(drop_path + df)
            ref_lon = float(d.reference_lon.values)
            ref_lat = float(d.reference_lat.values)
            if (lons[0] <= ref_lon <= lons[1] and lats[0] <= ref_lat <= lats[1]):
                ax_a.scatter(ref_lon, ref_lat, c='k', marker='o', s=25,
                             transform=pc, zorder=7)
        except Exception:
            pass

    _plot_axbt_launches(ax_a, lons, lats, pc)

    os.makedirs(path_figures, exist_ok=True)
    outfile = path_figures + 'figure1.png'
    plt.savefig(outfile, dpi=300., bbox_inches='tight')
    plt.close(fig)
    plt.rcParams.update(_orig_rc)
    print(f'Saved {outfile}')


# ---------------------------------------------------------------------------
# Figure 6: GOES + wind barbs | Skew-T dropsonde 4 | Skew-T dropsonde 6
# ---------------------------------------------------------------------------

def cold_pool_first_dropsondes_goes():
    """
    Figure 6: 1 x 3 layout.
      (a) GOES-16 RGB + wind barbs + dropsonde-4/6 circles
      (b) Skew-T of dropsonde 4
      (c) Skew-T of dropsonde 6

    Saves to figures/figure6.png
    """
    lons = (-58.5, -52.5)
    lats = (8,     13)

    # --- bump font sizes for this figure only (restored at the end) -----------
    _orig_rc = {k: plt.rcParams[k] for k in
                ['axes.labelsize', 'axes.titlesize', 'xtick.labelsize',
                 'ytick.labelsize', 'legend.fontsize']}
    plt.rcParams.update({'axes.labelsize': 15, 'axes.titlesize': 15,
                         'xtick.labelsize': 12, 'ytick.labelsize': 12,
                         'legend.fontsize': 11})

    # --- paths ----------------------------------------------------------------
    path_goes  = str(path_project) + "/data/goes-level2-cold pool dropsondes/"
    path_drops = str(path_project) + "/data/dropsondes/"

    # --- load GOES data -------------------------------------------------------
    goes_files = synoptic_overview.pull_files_helper(path_goes)
    print(f'GOES dropsonde file: {goes_files[0]}')
    ds = synoptic_overview.data_subset(path_goes, goes_files[0], lats, lons)

    # --- identify dropsonde files (0-based index, sorted alphabetically) ------
    drop_files   = synoptic_overview.pull_files_helper(path_drops)
    sonde_4_file = drop_files[4]
    sonde_6_file = drop_files[6]
    print(f'Sonde 4: {sonde_4_file}')
    print(f'Sonde 6: {sonde_6_file}')

    # --- figure sizing --------------------------------------------------------
    asp_goes     = synoptic_overview._panel_aspect(lons, lats)
    panel_height = 4.0              # inches
    goes_width   = panel_height * asp_goes
    skewt_width  = panel_height     # square-ish

    fig = plt.figure(figsize=(goes_width + 2 * skewt_width, panel_height))
    gs = GridSpec(1, 3, figure=fig,
                  width_ratios=[goes_width, skewt_width, skewt_width],
                  wspace=0.55)

    goes_end_time = ds.time_bounds.values[1]
    pc = ccrs.PlateCarree()

    # --- panel (a): GOES RGB + wind barbs + sonde circles --------------------
    ax_a = fig.add_subplot(gs[0, 0], projection=pc)
    synoptic_overview.test_plot(ds, channel='rgb', lats=lats, lons=lons,
                                ax=ax_a, fig=fig,
                                show_colorbar=False,
                                show_lat=True, show_lon=True,
                                show_title_banner=False,
                                show_time=True,
                                panel_label='a',
                                label_x=0.05, label_y=0.95,
                                time_x=0.95, time_y=0.95)
    # test_plot's show_lat branch sets ylabel but skips xlabel; add it manually
    ax_a.set_xlabel("Longitude ($\degree$)", fontsize=plt.rcParams['axes.labelsize'])

    synoptic_overview.overlay_flight_data(
        ax_a, goes_end_time, lons, lats,
        sonde_indices=[4, 6],
        sonde_labels=[4, 6],
        fl_interval_min=5,
        linec='k',
        drop_fs=13,
        label_color='white',
        dot_color='white')

    # AXBT launches as red x
    _plot_axbt_launches(ax_a, lons, lats, pc)

    # --- panel (b): Skew-T dropsonde 4 ---------------------------------------
    skew4 = make_skewt(fig, gs[0, 1], path_drops, sonde_4_file, panel_label='b', xlims=[15,30], ylims=[1020,680],
                       add_leg=False, xtick_step=5)
    skew4.ax.set_title('Dropsonde 4')
    skew4.ax.xaxis.get_major_ticks()[-1].label1.set_visible(False)   # hide '30' (covered by wind barb)

    # --- panel (c): Skew-T dropsonde 6 ---------------------------------------
    skew6 = make_skewt(fig, gs[0, 2], path_drops, sonde_6_file, panel_label='c', ylims=[1020,680],
                       add_leg=False, xtick_step=5)
    skew6.ax.set_title('Dropsonde 6')

    # --- save -----------------------------------------------------------------
    os.makedirs(path_figures, exist_ok=True)
    outfile = path_figures + 'figure6.png'
    plt.savefig(outfile, dpi=300., bbox_inches='tight')
    plt.close(fig)
    plt.rcParams.update(_orig_rc)
    print(f'Saved {outfile}')



# ---------------------------------------------------------------------------
# Compositing helper: bin individual sondes on GPS altitude, return mean + all
# ---------------------------------------------------------------------------

def _composite_helper(data, sonde_indices, binsize=24.):
    """
    Bin dropsonde data from `all_sondes_20240715I1.nc` onto a shared GPS
    altitude grid and return both the composite mean and the individual
    binned profiles.

    Parameters
    ----------
    data          : xarray Dataset (all_sondes_20240715I1.nc)
    sonde_indices : list of int dropsonde indices (0-based)
    binsize       : altitude bin width in metres (default 24 m)

    Returns
    -------
    p_mean, T_mean, Td_mean, u_mean, v_mean : composite mean DataArrays
    p_all, T_all, Td_all : lists of individual binned DataArrays (one per sonde)
    """
    subset = data.isel(dropsonde=sonde_indices)

    alt_max = float(subset.gpsalt.max())
    altitude_bins = np.arange(0, binsize * np.ceil(alt_max / binsize) + 0.01, binsize)

    def bin_var(var):
        return var.groupby_bins(subset['gpsalt'], bins=altitude_bins).mean()

    # composite mean across all selected sondes
    p_mean  = bin_var(subset['pres'])
    T_mean  = bin_var(subset['tdry'])
    Td_mean = bin_var(subset['dp'])
    u_mean  = bin_var(subset['u_wind'])
    v_mean  = bin_var(subset['v_wind'])

    # individual sondes (for thin background lines)
    p_all, T_all, Td_all = [], [], []
    for si in sonde_indices:
        s = data.isel(dropsonde=si)
        p_all.append( s['pres'].groupby_bins( s['gpsalt'], bins=altitude_bins).mean())
        T_all.append( s['tdry'].groupby_bins( s['gpsalt'], bins=altitude_bins).mean())
        Td_all.append(s['dp'].groupby_bins(   s['gpsalt'], bins=altitude_bins).mean())

    return p_mean, T_mean, Td_mean, u_mean, v_mean, p_all, T_all, Td_all


# ---------------------------------------------------------------------------
# Skew-T builder for composites (accepts pre-loaded arrays)
# ---------------------------------------------------------------------------

def make_composite_skewt(fig, subplot_spec, p_mean, T_mean, Td_mean,
                         u_mean, v_mean, p_all, T_all, Td_all,
                         panel_label=None, title=None,
                         xlims=[-10, 35], ylims=[1020, 400],
                         add_leg=True, aspect=None):
    """
    Build a composite Skew-T on a GridSpec SubplotSpec.

    Plots individual sonde profiles as thin, semi-transparent lines behind
    the thick composite mean.

    Returns
    -------
    skew : MetPy SkewT object
    """
    label_fs = plt.rcParams['axes.labelsize']
    tick_fs  = plt.rcParams['xtick.labelsize']

    # MetPy fixes the axes aspect (default 80.5); pass a larger value for a taller box
    skew = SkewT(fig, rotation=45, subplot=subplot_spec,
                 **({} if aspect is None else {'aspect': aspect}))

    lw_ind  = 0.8    # individual profile linewidth
    alpha_ind = 0.30  # individual profile alpha
    lw_mean = 2.0    # composite mean linewidth

    # --- individual profiles (thin, semi-transparent) -------------------------
    for p_i, T_i, Td_i in zip(p_all, T_all, Td_all):
        skew.plot(p_i, T_i,  'r', lw=lw_ind, alpha=alpha_ind, zorder=1)
        skew.plot(p_i, Td_i, 'b', lw=lw_ind, alpha=alpha_ind, zorder=1)

    # --- composite mean (thick, opaque) ---------------------------------------
    skew.plot(p_mean, T_mean,  'r', lw=lw_mean, label='T',     zorder=3)
    skew.plot(p_mean, Td_mean, 'b', lw=lw_mean, label='$T_d$', zorder=3)

    # --- wind barbs at log-spaced pressure levels ----------------------------
    interval = np.logspace(2, 3, 40) * units.hPa
    idx = mpcalc.resample_nn_1d(p_mean * units.hPa, interval)
    skew.plot_barbs(pressure=p_mean[idx], u=u_mean[idx], v=v_mean[idx])
    skew.ax.collections[-1].set_clip_on(False)

    # --- axes limits and reference lines -------------------------------------
    skew.ax.set_ylim(ylims)
    skew.ax.set_xlim(xlims)

    lw2 = 0.7
    skew.ax.axvline(0 * units.degC, linestyle='--', color='blue', alpha=0.3)
    skew.plot_dry_adiabats(lw=lw2,   alpha=0.3)
    skew.plot_moist_adiabats(lw=lw2, alpha=0.3)
    skew.plot_mixing_lines(lw=lw2,   alpha=0.3)

    # shaded isotherms
    x1 = np.linspace(-100, 40, 8)
    x2 = np.linspace(-90,  50, 8)
    for i in range(8):
        skew.shade_area(y=[1100, 50], x1=x1[i], x2=x2[i],
                        color='gray', alpha=0.075, zorder=1)

    # --- labels ---------------------------------------------------------------
    skew.ax.set_xlabel('Temperature (°C)', fontsize=label_fs)
    skew.ax.set_ylabel('Pressure (hPa)',   fontsize=label_fs)
    skew.ax.tick_params(axis='both', which='both', labelsize=tick_fs)
    if add_leg:
        skew.ax.legend(fancybox=False, shadow=False,
                    facecolor='w', edgecolor='k', framealpha=1,
                    loc='upper right', fontsize=plt.rcParams['legend.fontsize'],
                    ncol=2)

    if title is not None:
        skew.ax.set_title(title, fontsize=label_fs)

    if panel_label is not None:
        skew.ax.text(0.05, 0.95, f'({panel_label})',
                     transform=skew.ax.transAxes, ha='left', va='top',
                     fontsize=label_fs,
                     bbox=dict(facecolor='white', alpha=1.,
                               edgecolor='k', linewidth=1.2, pad=4))
    return skew


# ---------------------------------------------------------------------------
# Figure 11: composite Skew-Ts for stratiform and convective dropsondes
# ---------------------------------------------------------------------------

# make composite plots for all stratiform and convective dropsondes, as IDed by the TDR!
# manually select cases of interest for ease of use here first
# stratiform: 8, 14, 15, 17, 22, 23, 25
# convective: 9, 16, 24
def composite_plots():
    """
    Figure 11: 1 x 2 Skew-T composite layout.
      (a) Stratiform dropsonde composite  (indices 8, 14, 15, 17, 22, 23, 25)
      (b) Convective dropsonde composite  (indices 9, 16, 24)

    Each panel shows individual sonde profiles (thin, semi-transparent) behind
    the composite mean (thick, opaque).  Saves to figures/figure11.png
    """
    strat_indices = [8, 14, 15, 17, 22, 23, 25]
    conv_indices  = [9, 16, 24]

    data_file = path_data + "all_sondes_20240715I1.nc"
    data = xr.open_dataset(data_file)

    # --- composite arrays for each group -------------------------------------
    (p_s, T_s, Td_s, u_s, v_s,
     p_s_all, T_s_all, Td_s_all) = _composite_helper(data, strat_indices)

    (p_c, T_c, Td_c, u_c, v_c,
     p_c_all, T_c_all, Td_c_all) = _composite_helper(data, conv_indices)

    # --- figure sizing: two square-ish SkewT panels side by side -------------
    panel_size = 5.0   # inches (width = height for a SkewT)
    fig = plt.figure(figsize=(panel_size * 2 + 0.5, panel_size))

    gs = GridSpec(1, 2, figure=fig, wspace=0.2)

    make_composite_skewt(fig, gs[0, 0],
                         p_s, T_s, Td_s, u_s, v_s,
                         p_s_all, T_s_all, Td_s_all,
                         panel_label='a',
                         title=f'Stratiform ({len(strat_indices)} Profiles)',
                         xlims=[15,30],
                         ylims=[1013., 660.])

    skew_conv = make_composite_skewt(fig, gs[0, 1],
                         p_c, T_c, Td_c, u_c, v_c,
                         p_c_all, T_c_all, Td_c_all,
                         panel_label='b',
                         title=f'Convective ({len(conv_indices)} Profiles)',
                         add_leg=False,
                         xlims=[15,30],
                         ylims=[1013., 660.])
    skew_conv.ax.set_ylabel('')   # shared pressure axis: label panel (a) only

    # --- save ----------------------------------------------------------------
    os.makedirs(path_figures, exist_ok=True)
    outfile = path_figures + 'figure11.png'
    plt.savefig(outfile, dpi=300., bbox_inches='tight', pad_inches=0.4)
    plt.close(fig)
    print(f'Saved {outfile}')



# convert from seconds since start of flight to either utc hours ('decimal') or actual datetime objects ('datetime').
# this code would need to be generalized for other cases! issues:
# 1) times that wrap past 24 UTC might lead to an error?
# 2) two seconds must be manually added to end of time series! this will likely vary per flight
# code taken from magpie_data_testing.py
def build_time_array(data, axis_type='decimal'):
    # figure out number of seconds from start to end of flight
    time_gap = data.TimeInterval
    str_start  = time_gap[:time_gap.find('-')]
    str_end = time_gap[time_gap.find('-')+1:]

    fmt = "%H:%M:%S"
    dt_start = datetime.strptime(str_start.strip(), fmt)
    dt_end = datetime.strptime(str_end.strip(), fmt)
    seconds_diff = int((dt_end - dt_start).total_seconds())

    if axis_type=='decimal':
        # create a new time array with hours as floats
        start_hour = dt_start.hour + dt_start.minute / 60 + dt_start.second / 3600
        # do +3, not +1, to account for extra 2 timesteps
        retval = np.round(start_hour + np.arange(seconds_diff + 3) / 3600, 5)
    elif axis_type=='datetime':
        # initialize a new time array with 1s intervals
        retval = pd.to_datetime(np.arange(seconds_diff + 3), unit='s', origin=dt_start)

    return retval


# ---------------------------------------------------------------------------
# Figure 13: SAL structure — GOES + flight-level RH | Skew-Ts | FL time series
# ---------------------------------------------------------------------------

def sal():
    """
    Figure 13: 4-row layout (same structure as convective_mixing()).
      Row 0:
      (a) GOES-16 RGB (goes-level2-tdr index 1, ~19:00 UTC) overlaid with
          flight-level relative humidity scatter (18:30–19:30 UTC, ~2-min
          subsampling) and dropsonde-18 location marker.
          Colorbar for RH plotted to the right of panel (a).
      (b) Skew-T of dropsonde index 18 (from dropsondes/ folder).
      (c) Composite Skew-T of SAL dropsondes (indices 0,1,2,27,28,29,30).
      Rows 1-3 (full width, 19:20-20:00 UTC; buffer-zone / SAL boundaries as
      colored vertical lines, dropsondes 17, 18, 21 marked):
      (d) U/V/W   (e) WVMR + temperature   (f) theta-e + RH

    Saves to figures/figure13.png
    """
    lons = (-55.5, -52.5)
    lats = (9,     12.5)

    path_goes  = str(path_project) + "/data/goes-level2-tdr/"
    path_drops = str(path_project) + "/data/dropsondes/"
    path_fl    = str(path_project) + "/data/flight-level/"
    fl_file    = "20240715I1_A_small.nc"

    # --- GOES data (index 1) -------------------------------------------------
    goes_files = synoptic_overview.pull_files_helper(path_goes)
    ds_goes    = synoptic_overview.data_subset(path_goes, goes_files[1], lats, lons)

    # --- dropsonde index 18 --------------------------------------------------
    drop_files   = synoptic_overview.pull_files_helper(path_drops)
    sonde_18_file = drop_files[18]
    print(f'Sonde 18: {sonde_18_file}')

    drop18    = xr.open_dataset(path_drops + sonde_18_file)
    ref_lon18 = float(drop18.reference_lon.values)
    ref_lat18 = float(drop18.reference_lat.values)

    # --- flight-level RH data ------------------------------------------------
    fl_data  = xr.open_dataset(path_fl + fl_file, decode_times=False)
    fl_time  = build_time_array(fl_data, axis_type='decimal')  # decimal UTC hours

    import kinematic_partitions as kp
    _, rh = kp.flightlevel_rh_thetae(fl_data)   # RH recomputed from T, MR, p (capped at 100%)
    lat = fl_data['LATref'].values
    lon = fl_data['LONref'].values

    # trim to relevant flight times
    t_start, t_end = 18.8, 20.3
    time_mask = (fl_time >= t_start) & (fl_time <= t_end)

    # subsample to ~every 2 minutes at 1 Hz → every 120 points
    subsample = 5   # every 5 s (was 60 s, which left visible gaps along the track)
    idx_full = np.where(time_mask)[0]
    idx_sub  = idx_full[::subsample]

    rh_sub  = rh[idx_sub]
    lat_sub = lat[idx_sub]
    lon_sub = lon[idx_sub]

    # keep only finite values within domain
    valid = (np.isfinite(rh_sub) & np.isfinite(lat_sub) & np.isfinite(lon_sub) &
             (lon_sub >= lons[0]) & (lon_sub <= lons[1]) &
             (lat_sub >= lats[0]) & (lat_sub <= lats[1]))

    # --- SAL composite -------------------------------------------------------
    sal_indices = [0, 1, 2, 27, 28, 29, 30]
    all_data    = xr.open_dataset(path_data + "all_sondes_20240715I1.nc")
    (p_sal, T_sal, Td_sal, u_sal, v_sal,
     p_sal_all, T_sal_all, Td_sal_all) = _composite_helper(all_data, sal_indices,)

    # --- figure sizing -------------------------------------------------------
    panel_height = 4.4          # top-row panel height (inches); taller skew-Ts
    ts_height    = 2.5          # height of each time-series row
    gap_height   = 0.1          # spacer row between top panels and time series
    fig = plt.figure(figsize=(12.5, panel_height + 3 * ts_height + gap_height))

    gs = GridSpec(5, 3, figure=fig,
                  height_ratios=[panel_height, gap_height, ts_height, ts_height, ts_height],
                  wspace=0.52, hspace=0.30)

    # --- panel (a): GOES RGB + flight-level RH scatter -----------------------
    pc      = ccrs.PlateCarree()
    ax_goes = fig.add_subplot(gs[0, 0], projection=pc)

    synoptic_overview.test_plot(ds_goes, channel='rgb', lats=lats, lons=lons,
                                ax=ax_goes, fig=fig,
                                show_colorbar=False,
                                show_lat=True, show_lon=True,
                                show_title_banner=False,
                                show_time=False,
                                panel_label='a',
                                label_x=0.05, label_y=0.95,
                                time_x=0.95, time_y=0.95)
    # test_plot's show_lat branch sets ylabel but skips xlabel; add it manually
    ax_goes.set_xlabel("Longitude ($\\degree$)", fontsize=plt.rcParams['axes.labelsize'])

    # flight-level RH scatter
    sc = ax_goes.scatter(lon_sub[valid], lat_sub[valid], c=rh_sub[valid],
                         cmap='RdYlBu', vmin=0, vmax=100,
                         s=12, zorder=10, transform=pc,
                         edgecolors='none')

    # lines perpendicular to the flight track at buffer-zone / SAL boundaries
    half_len = 0.12   # half-length of each line (deg lat)
    for t_b, color in ([(t, kp.BUFFER_COLOR) for w in kp.BUFFER_WINDOWS for t in w] +
                       [(t, kp.SAL_COLOR)    for w in kp.SAL_WINDOWS    for t in w]):
        i0 = int(np.searchsorted(fl_time, t_b))
        sl = slice(max(i0 - 30, 0), i0 + 30)   # +/- 30 s for local heading
        lo, la = lon[sl], lat[sl]
        ok = np.isfinite(lo) & np.isfinite(la)
        if ok.sum() < 2:
            continue
        lo, la = lo[ok], la[ok]
        c = np.cos(np.deg2rad(la.mean()))
        dx, dy = (lo[-1] - lo[0]) * c, la[-1] - la[0]
        nrm = np.hypot(dx, dy)
        if nrm == 0:
            continue
        px, py = -dy / nrm, dx / nrm          # unit vector perpendicular to track
        lo_c, la_c = lon[i0], lat[i0]
        ax_goes.plot([lo_c - half_len * px / c, lo_c + half_len * px / c],
                     [la_c - half_len * py,     la_c + half_len * py],
                     color=color, lw=2, transform=pc, zorder=60)

    # colorbar to the right of panel (a)
    label_fs = plt.rcParams['axes.labelsize']
    cb = fig.colorbar(sc, ax=ax_goes, orientation='vertical',
                      fraction=0.046, pad=0.04, shrink=0.85)
    cb.set_label('Relative Humidity (%)', fontsize=label_fs)

    # dropsonde 18 marker
    nudge = 0.1
    if (lons[0] <= ref_lon18 <= lons[1]) and (lats[0] <= ref_lat18 <= lats[1]):
        ax_goes.scatter(ref_lon18, ref_lat18, c='w', marker='o', s=40,
                        transform=pc, zorder=100)
        ax_goes.text(ref_lon18 + nudge, ref_lat18 + nudge, '18',
                     color='w', fontsize=10, fontweight='bold',
                     transform=pc, zorder=1000)

    # --- panel (b): Skew-T dropsonde 18 --------------------------------------
    skew18 = make_skewt(fig, gs[0, 1], path_drops, sonde_18_file,
                        panel_label='b', xlims=[10, 30], ylims=[1020, 645],
                        add_leg=False)
    skew18.ax.set_title('Dropsonde 18', fontsize=label_fs)

    # --- panel (c): SAL composite Skew-T ------------------------------------
    skew_sal = make_composite_skewt(fig, gs[0, 2],
                                    p_sal, T_sal, Td_sal, u_sal, v_sal,
                                    p_sal_all, T_sal_all, Td_sal_all,
                                    panel_label='c',
                                    title='SAL Composite',
                                    xlims=[-15, 30], ylims=[1020, 360])
    skew_sal.ax.set_ylabel('')   # pressure label collides with wind barbs

    # --- time series (rows 1-3): from 19:20 to 20:00 UTC --------------------
    t0_ts, t1_ts = 19 + 20 / 60, 20.0
    sondes_ts = (17, 18, 21)
    w_fl, u_fl, v_fl = (fl_data['UWZ.d'].values, fl_data['UWX.d'].values,
                        fl_data['UWY.d'].values)
    mr_fl, ta_fl = fl_data['MR.d'].values, fl_data['TA.d'].values
    the_fl, rh_fl = kp.flightlevel_rh_thetae(fl_data)

    ax_d = fig.add_subplot(gs[2, :])
    _plot_fl_timeseries(
        ax_d, fl_time, var_left=u_fl,
        label_left='Wind components (m s$^{-1}$)', legend_label_left='U',
        color_left='steelblue',
        extra_vars=[(v_fl, 'V', 'tomato'), (w_fl, 'W', 'k')],
        t_start=t0_ts, t_end=t1_ts, panel_label='d', sonde_ids=sondes_ts)
    ax_d.set_ylim([-6, 12])

    ax_e = fig.add_subplot(gs[3, :])
    _plot_fl_timeseries(
        ax_e, fl_time, var_left=mr_fl,
        label_left='WVMR (g kg$^{-1}$)', color_left='royalblue',
        var_right=ta_fl, label_right='Temperature (°C)', color_right='firebrick',
        t_start=t0_ts, t_end=t1_ts, panel_label='e', add_leg=False,
        sonde_ids=sondes_ts)

    ax_f = fig.add_subplot(gs[4, :])
    _plot_fl_timeseries(
        ax_f, fl_time, var_left=the_fl,
        label_left='$\\theta_e$ (K)', color_left='darkgreen',
        var_right=rh_fl, label_right='Relative Humidity (%)', color_right='purple',
        t_start=t0_ts, t_end=t1_ts, panel_label='f', add_leg=False,
        sonde_ids=sondes_ts)
    ax_f.set_ylim([320, 350])
    ax_f.set_xlabel('Time (Hours, UTC)', fontsize=label_fs)

    # buffer-zone / SAL boundaries as vertical lines (behind the data lines)
    for ax_ts in (ax_d, ax_e, ax_f):
        for windows, color in [(kp.BUFFER_WINDOWS, kp.BUFFER_COLOR),
                               (kp.SAL_WINDOWS,    kp.SAL_COLOR)]:
            for w0, w1 in windows:
                for tb in (w0, w1):
                    ax_ts.axvline(tb, color=color, lw=2, zorder=1)

    # --- save ----------------------------------------------------------------
    os.makedirs(path_figures, exist_ok=True)
    outfile = path_figures + 'figure13.png'
    plt.savefig(outfile, dpi=300., bbox_inches='tight', pad_inches=0.4)
    plt.close(fig)
    print(f'Saved {outfile}')


def _outflow_tdr_row(fig, gs, path_goes, goes_files, lons, lats,
                     show_flight_track=True):
    """
    Top row of Figure 15: 2 km TDR reflectivity (+ wind barbs, GOES RGB
    background, as in Figure 7) for the two intermediate passes along the
    eastern (18:38) and western (19:57) MCS edges, on the same domain as the
    GOES panel (c). A ribbon in each panel gives the radar pass date and time.
    """
    import tdr_analysis
    import magpie_data_plotting

    path_pv = str(path_project) + "/data/tdr/plan-view/"
    pc      = ccrs.PlateCarree()
    label_fs = plt.rcParams['axes.labelsize']

    # (plan-view file, date/time ribbon, GOES file index [nearest in time],
    #  flight-track window in decimal UTC hours, panel label)
    passes = [('240715I1_1838_xy.nc', '7/15 18:38 UTC', 1, (18.35, 18.9),  'a'),   # east
              ('240715I1_1957_xy.nc', '7/15 19:57 UTC', 2, (19.9,  20.25), 'b')]   # west

    fl = xr.open_dataset('/Users/ethanmurray/files-research-postdoc/data/aew/flight-level/'
                         '20240715I1_A_small.nc', decode_times=False)
    fl_time = magpie_data_plotting.build_time_array(fl, axis_type='decimal')

    for col, (pv_file, time_str, goes_i, (t0, t1), lab) in enumerate(passes):
        ds    = xr.open_dataset(path_pv + pv_file)
        lev_i = int(np.argmin(np.abs(ds['level'].values - 2.)))
        goes_ds = synoptic_overview.data_subset(path_goes, goes_files[goes_i], lats, lons)

        # report how much of this pass's 2 km echo the shared domain cuts off
        lat2d = ds['LATITUDE'].isel(time=0).values
        lon2d = ds['LONGITUDE'].isel(time=0).values
        dbz   = ds['REFLECTIVITY'].isel(time=0, level=lev_i).values
        ok    = np.isfinite(dbz) & (dbz > -998.)
        inside = ((lon2d >= lons[0]) & (lon2d <= lons[1]) &
                  (lat2d >= lats[0]) & (lat2d <= lats[1]))
        print(f'{pv_file}: {100. * np.sum(ok & ~inside) / max(np.sum(ok), 1):.0f}% '
              'of valid 2 km reflectivity lies outside the Figure 15 domain')

        ax = fig.add_subplot(gs[0, col], projection=pc)
        cf = tdr_analysis._plot_tdr_panel(ax, ds, lev_i, lons, lats, goes_ds=goes_ds,
                                          panel_label=lab, title=None)
        ax.text(0.95, 0.95, time_str, transform=ax.transAxes, ha='right', va='top',
                fontsize=plt.rcParams['xtick.labelsize'], zorder=3000,
                bbox=dict(facecolor='white', alpha=1., edgecolor='k',
                          linewidth=1.2, pad=4))
        if show_flight_track:
            seg = (fl_time >= t0) & (fl_time <= t1)
            ax.plot(fl['LONref'].values[seg], fl['LATref'].values[seg],
                    color='blue', lw=1.5, zorder=6, transform=pc)
            ax.set_extent([*lons, *lats], crs=pc)
        ax.set_xlabel('Longitude (°)', fontsize=label_fs)
        ax.set_ylabel('Latitude (°)' if col == 0 else '', fontsize=label_fs)

    # shared reflectivity colorbar to the right of panel (b)
    cax = ax.inset_axes([1.04, 0., 0.05, 1.])
    cb  = fig.colorbar(cf, cax=cax, orientation='vertical', extend='both')
    cb.set_label('2 km TDR Reflectivity (dBZ)', fontsize=label_fs)


# ---------------------------------------------------------------------------
# Figure 15: 3 x 2 — TDR east | TDR west // GOES | Skew-T 26 // Skew-T 21 | 22
# ---------------------------------------------------------------------------

def outflow(show_flight_track=True):
    """
    Figure 15: 3 x 2 layout.
      (a) upper-left   : 2 km TDR reflectivity + barbs, eastern-edge pass (18:38)
      (b) upper-right  : 2 km TDR reflectivity + barbs, western-edge pass (19:57)
      (c) middle-left  : GOES-16 RGB (last file in goes-level2-tdr) with white
                         markers for dropsonde locations 21, 22, and 26.
      (d) middle-right : Skew-T of dropsonde index 26.
      (e) lower-left   : Skew-T of dropsonde index 21.
      (f) lower-right  : Skew-T of dropsonde index 22.

    show_flight_track : draw each pass's P-3 track segment on panels (a), (b).

    Saves to figures/figure15.png
    """
    lons = (-55.5, -52.5)
    lats = (9,     12.5)

    path_goes  = str(path_project) + "/data/goes-level2-tdr/"
    path_drops = str(path_project) + "/data/dropsondes/"

    # --- GOES data (last file in folder) -------------------------------------
    goes_files = synoptic_overview.pull_files_helper(path_goes)
    ds_goes    = synoptic_overview.data_subset(path_goes, goes_files[-1], lats, lons)

    # --- dropsonde files at indices 21, 22, and 26 ---------------------------
    drop_files    = synoptic_overview.pull_files_helper(path_drops)
    sonde_21_file = drop_files[21]
    sonde_22_file = drop_files[22]
    sonde_26_file = drop_files[26]
    print(f'Sonde 21: {sonde_21_file}')
    print(f'Sonde 22: {sonde_22_file}')
    print(f'Sonde 26: {sonde_26_file}')

    def _ref_coords(fname):
        ds = xr.open_dataset(path_drops + fname)
        return float(ds.reference_lon.values), float(ds.reference_lat.values)

    ref_lon21, ref_lat21 = _ref_coords(sonde_21_file)
    ref_lon22, ref_lat22 = _ref_coords(sonde_22_file)
    ref_lon26, ref_lat26 = _ref_coords(sonde_26_file)

    # --- figure sizing -------------------------------------------------------
    # Use equal column widths so all four panels are the same size.
    # Cartopy handles the GOES panel's geographic aspect ratio internally.
    panel_height = 4.5
    skewt_width  = panel_height

    fig_width  = skewt_width * 2
    fig_height = panel_height * 3
    fig = plt.figure(figsize=(fig_width, fig_height))

    # nested grid: extra gap below row 1 only, rows 2-3 keep their spacing
    outer = GridSpec(2, 1, figure=fig, height_ratios=[1, 2.1], hspace=0.2)
    top = outer[0].subgridspec(1, 2, wspace=0.35)
    gs_low = outer[1].subgridspec(2, 2,
                                 wspace=0.35, hspace=0.22)

    label_fs = plt.rcParams['axes.labelsize']
    nudge    = 0.1
    skewt_xlims = [10, 30]
    skewt_ylims = [1020, 645]

    # --- panels (a), (b): 2 km TDR reflectivity, eastern / western passes ----
    _outflow_tdr_row(fig, top, path_goes, goes_files, lons, lats, show_flight_track)

    # --- panel (c): GOES RGB + dropsonde markers in white --------------------
    pc      = ccrs.PlateCarree()
    ax_goes = fig.add_subplot(gs_low[0, 0], projection=pc)

    synoptic_overview.test_plot(ds_goes, channel='rgb', lats=lats, lons=lons,
                                ax=ax_goes, fig=fig,
                                show_colorbar=False,
                                show_lat=True, show_lon=True,
                                show_title_banner=False,
                                show_time=True,
                                panel_label='c',
                                label_x=0.05, label_y=0.95,
                                time_x=0.95, time_y=0.95)

    # test_plot only labels the latitude axis when show_lat is on
    ax_goes.set_xlabel('Longitude (°)', fontsize=label_fs)

    for ref_lon, ref_lat, lbl in [(ref_lon21, ref_lat21, '21'),
                                   (ref_lon22, ref_lat22, '22'),
                                   (ref_lon26, ref_lat26, '26')]:
        if (lons[0] <= ref_lon <= lons[1]) and (lats[0] <= ref_lat <= lats[1]):
            ax_goes.scatter(ref_lon, ref_lat, c='w', marker='o', s=40,
                            transform=pc, zorder=100)
            ax_goes.text(ref_lon + nudge, ref_lat + nudge, lbl,
                         color='w', fontsize=10, fontweight='bold',
                         transform=pc, zorder=1000)

    # --- panel (d): Skew-T dropsonde 26 (middle right) -----------------------
    skew26 = make_skewt(fig, gs_low[0, 1], path_drops, sonde_26_file,
                        panel_label='d',
                        xlims=skewt_xlims, ylims=skewt_ylims)
    skew26.ax.set_title('Dropsonde 26', fontsize=label_fs)

    # --- panel (e): Skew-T dropsonde 21 (lower left) -------------------------
    skew21 = make_skewt(fig, gs_low[1, 0], path_drops, sonde_21_file,
                        panel_label='e',
                        xlims=skewt_xlims, ylims=skewt_ylims,
                        add_leg=False)
    skew21.ax.set_title('Dropsonde 21', fontsize=label_fs)

    # --- panel (f): Skew-T dropsonde 22 (lower right) ------------------------
    skew22 = make_skewt(fig, gs_low[1, 1], path_drops, sonde_22_file,
                        panel_label='f',
                        xlims=skewt_xlims, ylims=skewt_ylims,
                        add_leg=False)
    skew22.ax.set_title('Dropsonde 22', fontsize=label_fs)

    # --- save ----------------------------------------------------------------
    os.makedirs(path_figures, exist_ok=True)
    outfile = path_figures + 'figure15.png'
    plt.savefig(outfile, dpi=300., bbox_inches='tight', pad_inches=0.4)
    plt.close(fig)
    print(f'Saved {outfile}')


def _plot_fl_timeseries(ax, fl_time, var_left, label_left, color_left,
                        legend_label_left=None,
                        var_right=None, label_right=None, color_right=None,
                        extra_vars=None,
                        t_start=19.125, t_end=19.45,
                        panel_label=None, add_leg=True, sonde_ids=None):
    """
    Plot one or two flight-level variables vs decimal UTC time on a shared
    x-axis.  A second y-axis is added on the right when var_right is given.
    extra_vars is an optional list of (array, label, color) tuples added to
    the LEFT axis.  Data are plotted unsmoothed at full 1-Hz resolution.

    Parameters
    ----------
    ax                : matplotlib Axes
    fl_time           : 1-D decimal UTC hour array (from build_time_array)
    var_left          : 1-D array for left y-axis
    label_left        : y-axis label string for left axis
    color_left        : line color for var_left
    legend_label_left : legend entry for var_left; defaults to label_left
    var_right         : 1-D array for right y-axis (optional)
    label_right       : y-axis label for right axis (optional)
    color_right       : line color for var_right (optional)
    extra_vars        : list of (array, legend_label, color) for left axis
    t_start/end       : UTC decimal hour limits for x-axis
    panel_label       : single character drawn in upper-left corner
    sonde_ids         : if given, only mark these dropsonde indices (default: all)
    """
    label_fs = plt.rcParams['axes.labelsize']
    tick_fs  = plt.rcParams['xtick.labelsize']

    mask   = (fl_time >= t_start) & (fl_time <= t_end)
    t_plot = fl_time[mask]

    leg_lbl_left = legend_label_left if legend_label_left is not None else label_left
    ax.plot(t_plot, var_left[mask], color=color_left, lw=0.9, label=leg_lbl_left)

    if extra_vars is not None:
        for ev_arr, ev_lbl, ev_col in extra_vars:
            ax.plot(t_plot, ev_arr[mask], color=ev_col, lw=0.9, label=ev_lbl)

    ax.set_xlim(t_start, t_end)
    ax.set_ylabel(label_left, fontsize=label_fs, color=color_left)
    ax.tick_params(axis='y', labelcolor=color_left, labelsize=tick_fs)
    ax.tick_params(axis='x', labelsize=tick_fs)

    # x-ticks: every ~4 min (≈0.0667 hr)
    xt = np.arange(np.ceil(t_start * 60) / 60,
                   t_end + 1e-9,
                   4 / 60)
    ax.set_xticks(xt)
    def _fmt(h):
        hh = int(h)
        mm = int(round((h - hh) * 60))
        return f'{hh:02d}:{mm:02d}'
    ax.set_xticklabels([_fmt(x) for x in xt], rotation=30, ha='right',
                       fontsize=tick_fs)

    ax.axhline(0, color='k', lw=0.6, ls='--', alpha=0.5)
    ax.grid(True, alpha=0.3)

    ax_r = None
    if var_right is not None:
        ax_r = ax.twinx()
        ax_r.plot(t_plot, var_right[mask], color=color_right, lw=0.9,
                  label=label_right)
        ax_r.set_ylabel(label_right, fontsize=label_fs, color=color_right)
        ax_r.tick_params(axis='y', labelcolor=color_right, labelsize=tick_fs)

    # combined legend
    lines, labels = ax.get_legend_handles_labels()
    if ax_r is not None:
        lr, ll = ax_r.get_legend_handles_labels()
        lines += lr
        labels += ll
    if extra_vars is not None or var_right is not None:
        if add_leg:
            ax.legend(lines, labels, fancybox=False, shadow=False,
                        facecolor='w', edgecolor='k', framealpha=1,
                        loc='upper right', fontsize=plt.rcParams['legend.fontsize'],
                        ncol=1)

    # panel label — matching bbox style used in make_skewt()
    # (drawn on the twin axis when present so it sits atop the right-axis line)
    if panel_label is not None:
        (ax_r if ax_r is not None else ax).text(0.01, 0.92, f'({panel_label})', transform=ax.transAxes,
                fontsize=label_fs,
                va='top', ha='left',
                bbox=dict(facecolor='white', alpha=1.,
                          edgecolor='k', linewidth=1.2, pad=4))


    # load dropsonde data
    filepath="/Users/ethanmurray/files-research-postdoc/data/aew/dropsonde/"
    drops = xr.open_dataset(filepath + 'all_sondes_20240715I1.nc')


    # optional: add vertical lines showing the time of dropsonde releases!
    for li, launch_time in enumerate(drops.launch_time.values):
        # pull starttimes for all dropsondes
        timestamp = pd.Timestamp(launch_time)    
        # Calculate decimal hour
        decimal_hour = timestamp.hour + timestamp.minute / 60 + timestamp.second / 3600

        if sonde_ids is not None and li not in sonde_ids:
            continue

        # Only plot if the dropsonde is within the current x-axis limits
        if t_start <= decimal_hour <= t_end:
            # add dashed line showing location of the drop!
            ax.axvline(x=decimal_hour, c='k', zorder=1, ls='--', lw=.7)
            
            # Calculate normalized x-coordinate for the text
            x_normalized = (decimal_hour - t_start) / (t_end - t_start)            
            if panel_label == 'd':   # number labels only atop panel (d); e/f too cluttered
                ax.text(x_normalized, 1.01, str(li), transform=ax.transAxes,
                        ha='center', va='bottom', fontsize=10, clip_on=False)


    return ax_r


# ---------------------------------------------------------------------------
# Figure 14: 3-row — GOES+Skew-Ts (top) | FL w/u/v (middle) | FL WVMR/T (bottom)
# ---------------------------------------------------------------------------

def convective_mixing():
    """
    Figure 14: 3-row layout.
      Row 0 (top, 3 equal columns):
        (a) GOES-16 RGB (goes-level2-tdr index 1) with dropsonde 16 & 17 markers.
        (b) Skew-T of dropsonde index 16.
        (c) Skew-T of dropsonde index 17.
      Row 1 (full width):
        (d) Flight-level vertical velocity (UWZ.d) and horizontal wind
            components u (UWX.d) and v (UWY.d) vs time, 19:07:30–19:27 UTC.
      Row 2 (full width):
        (e) Flight-level water-vapour mixing ratio (MR.d) on left axis and
            ambient temperature (TA.d) on right axis vs time.

    Saves to figures/figure14.png
    """
    lons = (-55.5, -52.5)
    lats = (9,     12.5)

    path_goes  = str(path_project) + "/data/goes-level2-tdr/"
    path_drops = str(path_project) + "/data/dropsondes/"
    path_fl    = str(path_project) + "/data/flight-level/"
    fl_file    = "20240715I1_A_small.nc"

    t_start_fl = 19.125
    t_end_fl   = 19.45

    # --- GOES data (index 1) -------------------------------------------------
    goes_files = synoptic_overview.pull_files_helper(path_goes)
    ds_goes    = synoptic_overview.data_subset(path_goes, goes_files[1], lats, lons)

    # --- dropsonde files at indices 16 and 17 --------------------------------
    drop_files    = synoptic_overview.pull_files_helper(path_drops)
    sonde_16_file = drop_files[16]
    sonde_17_file = drop_files[17]
    print(f'Sonde 16: {sonde_16_file}')
    print(f'Sonde 17: {sonde_17_file}')

    def _ref_coords(fname):
        ds = xr.open_dataset(path_drops + fname)
        return float(ds.reference_lon.values), float(ds.reference_lat.values)

    ref_lon16, ref_lat16 = _ref_coords(sonde_16_file)
    ref_lon17, ref_lat17 = _ref_coords(sonde_17_file)

    # --- flight-level data ---------------------------------------------------
    fl_data = xr.open_dataset(path_fl + fl_file, decode_times=False)
    fl_time = build_time_array(fl_data, axis_type='decimal')

    w   = fl_data['UWZ.d'].values   # vertical velocity  (m/s)
    u   = fl_data['UWX.d'].values   # u wind component   (m/s)
    v   = fl_data['UWY.d'].values   # v wind component   (m/s)
    mr  = fl_data['MR.d'].values    # mixing ratio       (g/kg)
    import kinematic_partitions as kp
    the, rh = kp.flightlevel_rh_thetae(fl_data)   # recomputed theta_e (K), RH (%)
    ta  = fl_data['TA.d'].values    # ambient temperature (°C)

    # --- figure sizing -------------------------------------------------------
    # Smaller figure → fonts appear larger relative to panels.
    panel_height = 3.5          # top-row panel height (inches)
    skewt_width  = panel_height
    ts_height    = 2.5          # height of each time-series row
    gap_height   = 0.1          # spacer row between top panels and time series

    fig_width  = skewt_width * 3
    fig_height = panel_height + 3 * ts_height + gap_height
    fig = plt.figure(figsize=(fig_width, fig_height))

    gs = GridSpec(5, 3, figure=fig,
                  height_ratios=[panel_height, gap_height, ts_height, ts_height, ts_height],
                  wspace=0.40, hspace=0.30)

    label_fs = plt.rcParams['axes.labelsize']
    nudge    = 0.1
    skewt_xlims = [10, 30]
    skewt_ylims = [1020, 630]

    # --- panel (a): GOES RGB + dropsonde markers -----------------------------
    pc      = ccrs.PlateCarree()
    ax_goes = fig.add_subplot(gs[0, 0], projection=pc)

    synoptic_overview.test_plot(ds_goes, channel='rgb', lats=lats, lons=lons,
                                ax=ax_goes, fig=fig,
                                show_colorbar=False,
                                show_lat=True, show_lon=True,
                                show_title_banner=False,
                                show_time=True,
                                panel_label='a',
                                label_x=0.05, label_y=0.95,
                                time_x=0.95, time_y=0.95)
    # test_plot's show_lat branch sets ylabel but skips xlabel; add it manually
    ax_goes.set_xlabel("Longitude ($\\degree$)", fontsize=plt.rcParams['axes.labelsize'])
    
    # plot P-3 flight track atop GOES image (clipped to t_start_fl → t_end_fl)
    starti = int(np.searchsorted(fl_time, t_start_fl))
    endi   = int(np.searchsorted(fl_time, t_end_fl))
    ax_goes.plot(fl_data['LONref'].values[starti:endi],
                 fl_data['LATref'].values[starti:endi],
                 color='w', lw=1.5, transform=pc, zorder=50)

    for ref_lon, ref_lat, lbl in [(ref_lon16, ref_lat16, '16'),
                                   (ref_lon17, ref_lat17, '17')]:
        if (lons[0] <= ref_lon <= lons[1]) and (lats[0] <= ref_lat <= lats[1]):
            ax_goes.scatter(ref_lon, ref_lat, c='w', marker='o', s=40,
                            transform=pc, zorder=100)
            ax_goes.text(ref_lon + nudge, ref_lat + nudge, lbl,
                         color='w', fontsize=10, fontweight='bold',
                         transform=pc, zorder=1000)

    # --- panel (b): Skew-T dropsonde 16 -------------------------------------
    skew16 = make_skewt(fig, gs[0, 1], path_drops, sonde_16_file,
                        panel_label='b',
                        xlims=skewt_xlims, ylims=skewt_ylims,
                        add_leg=True)
    skew16.ax.set_title('Dropsonde 16', fontsize=label_fs)

    # --- panel (c): Skew-T dropsonde 17 -------------------------------------
    skew17 = make_skewt(fig, gs[0, 2], path_drops, sonde_17_file,
                        panel_label='c',
                        xlims=skewt_xlims, ylims=skewt_ylims,
                        add_leg=False)
    skew17.ax.set_title('Dropsonde 17', fontsize=label_fs)

    # --- panel (d): vertical velocity + u/v winds ----------------------------
    ax_d = fig.add_subplot(gs[2, :])   # span all 3 columns
    _plot_fl_timeseries(
        ax_d, fl_time,
        var_left=u,
        label_left='Wind components (m s$^{-1}$)',
        legend_label_left='U',
        color_left='steelblue',
        extra_vars=[(v, 'V', 'tomato'),
                    (w, 'W', 'k')],
        t_start=t_start_fl, t_end=t_end_fl,
        panel_label='d',
    )
    ax_d.set_ylim([-6,12])

    # --- panel (e): WVMR + temperature ---------------------------------------
    ax_e = fig.add_subplot(gs[3, :])   # span all 3 columns
    _plot_fl_timeseries(
        ax_e, fl_time,
        var_left=mr,
        label_left='WVMR (g kg$^{-1}$)',
        color_left='royalblue',
        var_right=ta,
        label_right='Temperature (°C)',
        color_right='firebrick',
        t_start=t_start_fl, t_end=t_end_fl,
        panel_label='e',
        add_leg=False
    )
    ax_e.set_ylim([8,16])

    # --- panel (f): theta-e + relative humidity ------------------------------
    ax_f = fig.add_subplot(gs[4, :])   # span all 3 columns
    _plot_fl_timeseries(
        ax_f, fl_time,
        var_left=the,
        label_left='$\\theta_e$ (K)',
        color_left='darkgreen',
        var_right=rh,
        label_right='Relative Humidity (%)',
        color_right='purple',
        t_start=t_start_fl, t_end=t_end_fl,
        panel_label='f',
        add_leg=False
    )
    ax_f.set_ylim([340, 360])
    ax_f.set_xlabel('Time (Hours, UTC)', fontsize=label_fs)

    # --- save ----------------------------------------------------------------
    os.makedirs(path_figures, exist_ok=True)
    outfile = path_figures + 'figure14.png'
    plt.savefig(outfile, dpi=300., bbox_inches='tight', pad_inches=0.4)
    plt.close(fig)
    print(f'Saved {outfile}')



def test_convective_advection(sonde_i=16, half_width_km=10.):
    """
    TEST / sketch figure: spatial characteristics of dropsonde 16 (the
    updraft-downdraft couplet observation).

      (a) Horizontal drift of the sonde after launch (km east/north of the
          launch point), shaded by RH.
      (b) Drift path atop Pass 2 (19:19 UTC) 2 km TDR reflectivity.
      (c) Drift path atop Pass 2 TDR rainfall classification.
      (d) Sonde vertical air velocity (w_wind) vs horizontal wind speed,
          shaded by RH.

    half_width_km : half-width of the zoomed map domain in (b)/(c).

    Saves to figures/test_convective_advection.png
    """
    import tdr_analysis   # local import: reuse the rain-classification colormap
    from matplotlib.colors import Normalize
    from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

    path_drops = str(path_project) + "/data/dropsondes/"
    path_pv    = str(path_project) + "/data/tdr/plan-view/"
    path_cls   = str(path_project) + "/data/tdr/precip-classifications/"
    path_fl    = str(path_project) + "/data/flight-level/"
    pv_file    = '240715I1_1919_xy.nc'   # Pass 2 (sonde 16 launched 19:14 UTC)
    class_i    = 2                       # num_cases index of the 1919 volume

    label_fs = plt.rcParams['axes.labelsize']
    pc       = ccrs.PlateCarree()

    # --- dropsonde data (valid levels only, ordered top -> surface) ----------
    drop_files = synoptic_overview.pull_files_helper(path_drops)
    fname      = drop_files[sonde_i]
    print(f'Sonde {sonde_i}: {fname}')
    ds = xr.open_dataset(path_drops + fname)
    df = (ds[['alt', 'lat', 'lon', 'rh', 'w_wind', 'wspd']]
          .to_dataframe().dropna()
          .sort_values('alt', ascending=False))
    alt  = df['alt'].values / 1000.   # km
    slat = df['lat'].values
    slon = df['lon'].values
    rh   = df['rh'].values
    w    = df['w_wind'].values
    wspd = df['wspd'].values

    # drift relative to the highest valid fix (~launch point)
    lat0, lon0 = slat[0], slon[0]
    km_per_deg = 111.195
    dx = (slon - lon0) * km_per_deg * np.cos(np.deg2rad(lat0))
    dy = (slat - lat0) * km_per_deg
    print(f'Total drift: {dx[-1]:.2f} km east, {dy[-1]:.2f} km north '
          f'({np.hypot(dx[-1], dy[-1]):.2f} km) over {alt[0]:.2f} km of descent')

    rh_norm = Normalize(vmin=np.floor(rh.min() / 5) * 5, vmax=100.)
    rh_cmap = 'BrBG'   # brown = dry, green = moist

    # --- TDR Pass 2: 2 km reflectivity + classification ----------------------
    tdr   = xr.open_dataset(path_pv + pv_file)
    lev2  = int(np.argmin(np.abs(tdr['level'].values - 2.)))
    lat2d = tdr['LATITUDE'].isel(time=0).values
    lon2d = tdr['LONGITUDE'].isel(time=0).values
    dbz   = tdr['REFLECTIVITY'].isel(time=0, level=lev2).values
    dbz   = np.where(dbz < -998., np.nan, dbz)
    cls   = (xr.open_dataset(path_cls + 'tdr_aew_rainfall_classifications.nc')
             ['rainfall_classification'].isel(num_cases=class_i).values)

    # zoomed domain centered on the launch point
    dlat = half_width_km / km_per_deg
    dlon = half_width_km / (km_per_deg * np.cos(np.deg2rad(lat0)))
    lons = (lon0 - dlon, lon0 + dlon)
    lats = (lat0 - dlat, lat0 + dlat)

    # P-3 flight track around the launch (context on map panels)
    fl      = xr.open_dataset(path_fl + '20240715I1_A_small.nc', decode_times=False)
    fl_time = build_time_array(fl, axis_type='decimal')
    lt      = pd.Timestamp(ds.launch_time.values)
    t_l     = lt.hour + lt.minute / 60 + lt.second / 3600
    fl_m    = (fl_time >= t_l - 5 / 60) & (fl_time <= t_l + 5 / 60)
    import kinematic_partitions as kp
    _, fl_rh_all = kp.flightlevel_rh_thetae(fl)   # recomputed FL RH (%)
    fl_lon = fl['LONref'].values[fl_m]
    fl_lat = fl['LATref'].values[fl_m]
    fl_rh  = np.asarray(fl_rh_all)[fl_m]
    fl_w   = fl['UWZ.d'].values[fl_m]
    w_norm = Normalize(vmin=-6., vmax=6.)
    w_cmap = 'RdBu_r'   # red = updraft, blue = downdraft

    # --- figure --------------------------------------------------------------
    fig = plt.figure(figsize=(11, 11.5))
    gs  = GridSpec(2, 2, figure=fig, wspace=0.35, hspace=0.45)

    def _panel_label(ax, lbl):
        ax.text(0.04, 0.96, f'({lbl})', transform=ax.transAxes,
                ha='left', va='top', fontsize=label_fs, zorder=1000,
                bbox=dict(facecolor='white', alpha=1., edgecolor='k',
                          linewidth=1.2, pad=4))

    def _drift_on_map(ax, fl_var, fl_cmap, fl_norm):
        # P-3 track (±5 min of launch) shaded by a flight-level variable
        ax.plot(fl_lon, fl_lat, color='k', lw=5., transform=pc, zorder=38)
        fl_sc = ax.scatter(fl_lon, fl_lat, c=fl_var, cmap=fl_cmap, norm=fl_norm,
                           s=8, edgecolor='none', transform=pc, zorder=40)
        ax.plot([], [], color='k', lw=2.5, label='P-3 track ($\\pm$5 min)')
        ax.plot(slon, slat, color='k', lw=3.5, transform=pc, zorder=45)
        sc = ax.scatter(slon, slat, c=rh, cmap=rh_cmap, norm=rh_norm, s=6,
                        transform=pc, zorder=50)
        ax.scatter(lon0, lat0, marker='^', s=60, facecolor='w', edgecolor='k',
                   transform=pc, zorder=60, label='Launch')
        ax.scatter(slon[-1], slat[-1], marker='X', s=60, facecolor='w',
                   edgecolor='k', transform=pc, zorder=60, label='Splash')
        return fl_sc

    def _decorate_map(ax, title):
        ax.set_extent([lons[0], lons[1], lats[0], lats[1]], crs=pc)
        xt = np.linspace(lons[0], lons[1], 4)
        yt = np.linspace(lats[0], lats[1], 4)
        ax.set_xticks(xt, crs=pc)
        ax.set_yticks(yt, crs=pc)
        ax.xaxis.set_major_formatter(LongitudeFormatter(number_format='.2f'))
        ax.yaxis.set_major_formatter(LatitudeFormatter(number_format='.2f'))
        plt.setp(ax.get_xticklabels(), rotation=30, ha='right')
        ax.gridlines(crs=pc, linewidth=0.4, color='0.6', linestyle='--',
                     xlocs=xt, ylocs=yt)
        ax.set_title(title, fontsize=label_fs)

    # (a) drift path in km ----------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.plot(dx, dy, color='k', lw=3.5, zorder=1)
    sc_a = ax_a.scatter(dx, dy, c=rh, cmap=rh_cmap, norm=rh_norm, s=10, zorder=2)
    ax_a.scatter(0, 0, marker='^', s=70, facecolor='w', edgecolor='k',
                 zorder=5, label=f'Launch ({alt[0]:.1f} km)')
    ax_a.scatter(dx[-1], dy[-1], marker='X', s=70, facecolor='w',
                 edgecolor='k', zorder=5, label='Splash')
    # altitude annotations every 0.5 km
    for z in np.arange(0.5, alt[0], 0.5):
        k = int(np.argmin(np.abs(alt - z)))
        ax_a.annotate(f'{z:.1f} km', (dx[k], dy[k]), xytext=(6, 0),
                      textcoords='offset points', fontsize=8, va='center')
    ax_a.set_aspect('equal', adjustable='datalim')
    ax_a.set_xlabel('Eastward drift (km)', fontsize=label_fs)
    ax_a.set_ylabel('Northward drift (km)', fontsize=label_fs)
    ax_a.grid(True, alpha=0.3)
    ax_a.legend(loc='upper left', bbox_to_anchor=(0.0, 0.87), fontsize=plt.rcParams['legend.fontsize'],
                fancybox=False, edgecolor='k', framealpha=1)
    ax_a.set_title(f'Dropsonde {sonde_i} drift', fontsize=label_fs)
    cb_a = fig.colorbar(sc_a, ax=ax_a, shrink=0.85)
    cb_a.set_label('RH (%)', fontsize=label_fs)
    _panel_label(ax_a, 'a')

    # (b) drift atop 2 km reflectivity ---------------------------------------
    ax_b = fig.add_subplot(gs[0, 1], projection=pc)
    cf_b = ax_b.contourf(lon2d, lat2d, dbz, levels=np.arange(0, 46, 2.5),
                         cmap='RdYlBu_r', extend='both', transform=pc)
    fl_sc_b = _drift_on_map(ax_b, fl_rh, rh_cmap, rh_norm)
    _decorate_map(ax_b, 'Pass 2 (19:19 UTC): 2 km reflectivity')
    ax_b.legend(loc='lower right', fontsize=plt.rcParams['legend.fontsize'],
                fancybox=False, edgecolor='k', framealpha=1)
    cb_b = fig.colorbar(cf_b, ax=ax_b, shrink=0.85)
    cb_b.set_label('2 km TDR Reflectivity (dBZ)', fontsize=label_fs)
    cb_b2 = fig.colorbar(fl_sc_b, ax=ax_b, orientation='horizontal',
                         shrink=0.8, pad=0.16, aspect=30)
    cb_b2.set_label('RH (%): P-3 flight level & dropsonde', fontsize=label_fs)
    _panel_label(ax_b, 'b')

    # (c) drift atop rainfall classification ---------------------------------
    ax_c = fig.add_subplot(gs[1, 0], projection=pc)
    c_c  = ax_c.pcolormesh(lon2d, lat2d, cls, cmap=tdr_analysis._rain_cmap(),
                           vmin=-0.5, vmax=4.5, shading='nearest', transform=pc)
    fl_sc_c = _drift_on_map(ax_c, fl_w, w_cmap, w_norm)
    _decorate_map(ax_c, 'Pass 2 (19:19 UTC): rainfall classification')
    cb_c = fig.colorbar(c_c, ax=ax_c, shrink=0.85, ticks=[0, 1, 2, 3, 4])
    cb_c.ax.set_yticklabels(['Weak Echo', 'Stratiform', 'Shallow Conv.',
                             'Mod. Conv.', 'Strong Conv.'])
    cb_c2 = fig.colorbar(fl_sc_c, ax=ax_c, orientation='horizontal',
                         shrink=0.8, pad=0.16, aspect=30, extend='both')
    cb_c2.set_label('P-3 flight-level w (m s$^{-1}$)', fontsize=label_fs)
    _panel_label(ax_c, 'c')

    # (d) height vs w ---------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.plot(w, alt, color='0.75', lw=0.8, zorder=1)
    sc_d = ax_d.scatter(w, alt, c=rh, cmap=rh_cmap, norm=rh_norm, s=12,
                        edgecolor='none', zorder=2)
    ax_d.axvline(0, color='k', lw=0.6, ls='--', alpha=0.5)
    ax_d.set_ylim(0, np.ceil(alt[0] * 2) / 2)
    ax_d.set_xlabel('Vertical velocity (m s$^{-1}$)', fontsize=label_fs)
    ax_d.set_ylabel('Height (km)', fontsize=label_fs)
    ax_d.grid(True, alpha=0.3)
    ax_d.set_title(f'Dropsonde {sonde_i}: vertical velocity', fontsize=label_fs)
    cb_d = fig.colorbar(sc_d, ax=ax_d, shrink=0.85)
    cb_d.set_label('RH (%)', fontsize=label_fs)
    _panel_label(ax_d, 'd')

    # --- save ----------------------------------------------------------------
    path_figures_temp = str(path_project) + "/figures-v-temp-2026-11-09-tdr-class-check/"
    os.makedirs(path_figures_temp, exist_ok=True)
    outfile = path_figures_temp + 'test_convective_advection.png'
    plt.savefig(outfile, dpi=200., bbox_inches='tight', pad_inches=0.3)
    plt.close(fig)
    print(f'Saved {outfile}')
