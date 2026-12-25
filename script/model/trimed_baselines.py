"""
trimed_baseline.py -- accessibility/sequence-BLIND null model, optimized.

Drop-in replacement for frime_baseline.py that keeps the accessibility-blind
fragmentation logic (no genome_seq / cut_prob / access / kernels / gamma_mean
in the core Gillespie loop) but adopts the streamlined run_to_stationarity
structure from trimed_multi_2.py:

  - Fixed Time_scale per block (no adaptive_time_scale retargeting)
  - max_events_per_block as the sole per-block safety cap
  - No max_wall_seconds / max_fragments / WALL_CHECK_EVERY / timed_out
  - Clean event loop: while t < effective_time_scale and block_event_count < max_events_per_block
  - Stationary recording phase with no extra guards
  - Lean return dict (no timed_out / final_time_scale)

Frag_List / split_uniform / sample_immigration_fragments are unchanged from
frime_baseline -- they remain accessibility-blind by design.

pre_imm_frag defaults to False (caller can override).
"""

import json
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import clear_output, display
from sklearn.linear_model import LinearRegression


# ── Fragmentation mechanism ──────────────────────────────────────────────────
# Each fragment has a genomic start, a length, and a label (time of last
# immigration).  On split the child fragments inherit the parent label.
# Frag_List holds three parallel arrays and drives the Gillespie event loop.

class Frag_List:

    def __init__(self, Frag_lens, Frag_labs, Frag_starts=None):
        # Attributes use snake_case internally; PascalCase names kept as
        # aliases below for backward compatibility with existing notebooks.
        self.frag_lens   = np.asarray(Frag_lens,  dtype=float)
        self.frag_labs   = np.asarray(Frag_labs,  dtype=float)
        self.frag_starts = np.asarray(Frag_starts, dtype=float) if Frag_starts is not None else np.array([], dtype=float)

    # ── Back-compat aliases (read/write) ─────────────────────────────────
    @property
    def Frag_lens(self):   return self.frag_lens
    @Frag_lens.setter
    def Frag_lens(self, v): self.frag_lens = np.asarray(v, dtype=float)

    @property
    def Frag_labs(self):   return self.frag_labs
    @Frag_labs.setter
    def Frag_labs(self, v): self.frag_labs = np.asarray(v, dtype=float)

    @property
    def Frag_starts(self):   return self.frag_starts
    @Frag_starts.setter
    def Frag_starts(self, v): self.frag_starts = np.asarray(v, dtype=float) if v is not None else np.array([], dtype=float)

    def get_ends(self):
        return (self.Frag_lens + self.Frag_starts)

    def __str__(self):
        info = "\n".join([
            f"Start: {s:.3f}, Length: {l:.3f}, End: {e:.3f}, Label: {lab:.8f}"
            for s, l, e, lab in zip(self.Frag_starts, self.Frag_lens, self.get_ends(), self.Frag_labs)
        ])
        return info

    def age(self, T):
        """age function gives the age of the fragments, T= current time"""
        return np.asarray([T-lab for lab in self.Frag_labs])

    def get_frag_rates(self, alpha_f):
        """
        Compute per-fragment fragmentation rates -- LENGTH ONLY, no
        accessibility term.  This is the original (pre-kernel) FRIME rate
        law: rate proportional to frag_len ** alpha_f.

        Returns: np.array of per-fragment rates (floats).
        """
        lengths = np.asarray(self.Frag_lens, dtype=float)
        rates = np.where(lengths > 0, np.maximum(lengths, 0.0) ** alpha_f, 0.0)
        if not rates.any():
            rates += 1e-12  # fallback to avoid division by zero
        return rates

    def frag_time(self, frag_speed, alpha_f):
        """
        Sample next fragmentation waiting time using total_rate = frag_speed * sum(rates).
        Returns: exponential random variable Exp(1 / total_rate).
        """
        rates = self.get_frag_rates(alpha_f)
        total_rate = frag_speed * np.sum(rates)
        if total_rate <= 0:
            total_rate = 1e-12
        return np.random.exponential(1.0 / total_rate)

    def imm_time(self, imm_rate):
        """imm_time gives next immigration time, which is exponential with imm_rate"""
        return np.random.exponential(1/(imm_rate))

    def imm(self, new_Frags):
        """Add new_Frags into existing fragment lists, fragment"""
        self.Frag_lens = np.append(self.Frag_lens, new_Frags.Frag_lens)
        self.Frag_labs = np.append(self.Frag_labs, new_Frags.Frag_labs)
        self.Frag_starts = np.append(self.Frag_starts, new_Frags.Frag_starts)

    def exit_power_par(self, B_ex, alpha_e, ex_rate):
        """
        Time to first exit of a fragment from the Frag_List, the per-fragment
        exit rate (decreasing in length with power alpha_e), and the
        renormalised exit probability. B_ex: exit boundary length,
        alpha_e: power of decay.
        """
        exit_rates = ex_rate ** (-alpha_e) * (self.Frag_lens ** alpha_e - B_ex ** alpha_e)
        if B_ex == np.inf:
            exit_rates = ex_rate ** (-alpha_e) * self.Frag_lens ** alpha_e
        exit_rates[exit_rates <= 0] = 1e-12
        exit_time = np.random.exponential(1 / np.sum(exit_rates))
        exit_prob = exit_rates / np.linalg.norm(exit_rates, 1)
        return exit_time, exit_rates, exit_prob

    def exit_power(self, B_ex, alpha_e, ex_rate):
        """Delete one fragment from the list, chosen with probability proportional to its exit rate."""
        exit_prob = self.exit_power_par(B_ex, alpha_e, ex_rate)[2]
        frag_gone = np.random.choice(self.Frag_lens.size, 1, p=exit_prob)[0]
        self.Frag_lens = np.delete(self.Frag_lens, frag_gone)
        self.Frag_labs = np.delete(self.Frag_labs, frag_gone)
        self.Frag_starts = np.delete(self.Frag_starts, frag_gone)

    def split_uniform(self, N_split, alpha_f=1.0, low_threshold=0):
        """
        Sequence/accessibility-BLIND split:
        - select a fragment by frag_rate (length ** alpha_f only),
        - sample N_split-1 cut points UNIFORMLY at random within the
          fragment (no genome_seq/cut_prob/kernel scoring at all).
        """
        frag_rates = self.get_frag_rates(alpha_f)
        frag_prob = frag_rates / np.linalg.norm(frag_rates, 1) if np.linalg.norm(frag_rates, 1) > 0 else np.ones_like(frag_rates) / len(frag_rates)
        i = np.random.choice(self.Frag_lens.size, 1, p=frag_prob)[0]

        frag_start = int(self.Frag_starts[i])
        frag_len = int(self.Frag_lens[i])
        if frag_len <= 0:
            return

        # sample N_split-1 uniformly random cut positions within [0, frag_len)
        if (N_split - 1) >= frag_len:
            cut_indices = np.arange(frag_len - 1)
        else:
            cut_indices = np.sort(np.random.choice(frag_len, size=(N_split - 1), replace=False))

        cut_sites = np.array([0] + cut_indices.tolist() + [frag_len])
        new_lengths = np.diff(cut_sites).astype(int)

        keep_mask = new_lengths > low_threshold
        if not np.any(keep_mask):
            return
        new_lengths = new_lengths[keep_mask]
        starts_offsets = cut_sites[:-1][keep_mask]
        new_starts = frag_start + starts_offsets

        new_frag_labs = np.ones(len(new_lengths)) * self.Frag_labs[i]
        self.Frag_lens = np.append(np.delete(self.Frag_lens, i), new_lengths)
        self.Frag_labs = np.append(np.delete(self.Frag_labs, i), new_frag_labs)
        self.Frag_starts = np.append(np.delete(self.Frag_starts, i), new_starts)

    def sample_immigration_fragments(self, Nimm, region_start, region_end, time,
                                      pre_imm_frag=False):
        """
        Immigration fragments, accessibility/sequence-BLIND.

        pre_imm_frag=True  ("apoptosis"-style):
            region gets UNIFORMLY random cut sites, then Nimm fragments are
            sampled from the resulting pieces.

        pre_imm_frag=False (default):
            no pre-cutting -- each immigrant arrives as a single whole, uncut
            fragment with an independently random length and an independently
            random genomic start.
        """
        region_length = region_end - region_start
        if region_length <= 0:
            return

        if pre_imm_frag:
            starts, lens = [], []
            min_size = 100
            max_cuts = max(1, region_length // 200)
            n_cuts = np.random.randint(1, max_cuts + 1)

            cut_positions = np.sort(np.random.choice(np.arange(region_length), size=n_cuts, replace=False))
            all_cuts = np.concatenate(([0], cut_positions, [region_length]))

            for i in range(len(all_cuts) - 1):
                frag_start = region_start + all_cuts[i]
                frag_len = all_cuts[i+1] - all_cuts[i]
                if frag_len >= min_size:
                    starts.append(frag_start)
                    lens.append(frag_len)

            if len(lens) >= Nimm:
                idx = np.random.choice(len(lens), Nimm, replace=False)
            else:
                idx = np.random.choice(len(lens), Nimm, replace=True)
            lens = np.array(lens)[idx]
            starts = np.array(starts)[idx]

        else:
            lens = np.random.uniform(0, region_length, Nimm)
            starts = region_start + np.random.uniform(0, region_length, Nimm)

        labs = [time] * len(lens)

        return Frag_List(Frag_lens=lens, Frag_labs=labs, Frag_starts=starts)

    def FragExIm(self, frag_speed, N_split, alpha_f, Nimm, imm_rate, ex_rate,
                 region_start, region_end, Initial_Time,
                 B_ex=200, alpha_e=0, norm_imm=False, exp_imm=False, mu_i=0,
                 low_threshold=0, pre_imm_frag=False):
        """
        One Gillespie step: sample the next event (fragmentation / exit /
        immigration) and apply it.  Accessibility/sequence-BLIND: no
        genome_seq, cut_prob, access, kernels, kernel_weights, or gamma_mean.
        """

        event_times = np.asarray([
            self.frag_time(frag_speed, alpha_f),
            self.exit_power_par(B_ex, alpha_e, ex_rate)[0],
            self.imm_time(imm_rate),
        ])

        next_event = np.where(event_times == np.amin(event_times))[0]
        if next_event[0] == 0:
            Event = "fragmentation"
            self.split_uniform(N_split, alpha_f=alpha_f, low_threshold=low_threshold)

        elif next_event[0] == 1:
            Event = "exit"
            self.exit_power(B_ex, alpha_e, ex_rate)
        else:
            Event = "immigration"
            new_Frags = self.sample_immigration_fragments(
                Nimm,
                region_start=region_start,
                region_end=region_end,
                time=(Initial_Time + np.amin(event_times)),
                pre_imm_frag=pre_imm_frag,
            )
            self.imm(new_Frags)

        return Event, np.amin(event_times)

    # ── Fragment statistics ───────────────────────────────────────────────
    def mean(self):
        return np.mean(self.Frag_lens)

    def cum_dist(self, N_Group, lim_max, count=False):
        """Empirical CDF (or cumulative count) of fragment lengths."""
        N_tiles = np.linspace(0, lim_max, N_Group + 1)
        cum_count = np.searchsorted(np.sort(self.Frag_lens), N_tiles, side='right')
        cum_dist = cum_count / cum_count[-1]
        if count:
            output = cum_count
        else:
            output = cum_dist
        return output

    def density(self, N_Group, lim_max, count=False):
        """Empirical density (or mass function) of fragment lengths."""
        return np.diff(self.cum_dist(N_Group, lim_max, count))


class FragmentStats:
    """
    Standalone statistics helper for a Frag_List snapshot.

    Usage
    -----
    stats = FragmentStats(frag_list)
    cum   = stats.cum_dist(N_Group, lim_max, count=True)
    dens  = stats.density(N_Group, lim_max, count=True)
    # Both calls share one sort -- no redundant computation.
    """

    def __init__(self, frag_list):
        self._lens_sorted = np.sort(frag_list.Frag_lens)

    def cum_dist(self, n_group, lim_max, count=False):
        """Empirical CDF (or cumulative count) of fragment lengths."""
        tiles = np.linspace(0, lim_max, n_group + 1)
        cum_count = np.searchsorted(self._lens_sorted, tiles, side='right')
        if count:
            return cum_count
        return cum_count / cum_count[-1]

    def density(self, n_group, lim_max, count=False):
        """Empirical density (or mass function) of fragment lengths."""
        return np.diff(self.cum_dist(n_group, lim_max, count))

    def mean(self):
        """Mean fragment length."""
        return self._lens_sorted.mean()


def KS_Dist(cum_dist1, cum_dist2):
    """Kolmogorov-Smirnov distance between two empirical distributions."""
    return np.max(np.abs(cum_dist1 - cum_dist2)) / min(cum_dist1[-1], cum_dist2[-1])


def tail_loglog_fit(density, lim_max, B_ex, peak=True):
    """Best fit power law decay line for the decreasing tail of a density function."""
    x_axis = np.linspace(0, lim_max, len(density) + 1)
    ex_index = int(round(len(density) * B_ex / lim_max))
    tail_density = density[ex_index:]
    tail_x_axis = x_axis[ex_index:-1]
    tail_density[tail_density <= 0.001] = 0.001
    tail_x_axis[tail_x_axis <= 0.01] = 0.001
    log_den = np.log(tail_density)
    log_x_axis = np.log(tail_x_axis)
    if peak:
        log_den_trans = log_den - log_den[0]
        log_x_axis_trans = log_x_axis - log_x_axis[0]
        lm = LinearRegression(fit_intercept=False)
        lm.fit(log_x_axis_trans.reshape(-1, 1), log_den_trans)
        [beta] = lm.coef_
        c = log_den[0] - beta * log_x_axis[0]
    else:
        beta, c = np.polyfit(log_x_axis, log_den, 1)
    return log_den, log_x_axis, beta, c


def tail_l_l_fit(x_axis, density, i):
    log_x_axis = np.log(x_axis + 0.01)
    log_den = np.log(density + 0.01)
    tail_x = log_x_axis[i:]
    tail_den = log_den[i:]
    beta, c = np.polyfit(tail_x, tail_den, 1)
    return tail_x, tail_den, beta, c


# ── Plotting helpers ────────────────────────────────────────────────────────

def _plot_stationary_dashboard(fig, ax, display_handle, T, Time_scale, Time_steps,
                                new_dens, mean_dens, Dist_mean_list,
                                block_fragmentation, block_immigration, block_exit,
                                block_runtime, block_fragment_count,
                                block_creation_rate, block_exit_rate, block_net_rate,
                                lim_max, N_Group, xlim_max, weighted,
                                w_mean_dens=None, w_Dist_mean_list=None):
    """Render the 4x2 live diagnostics dashboard (diagnostics=True)."""
    for a in ax.flat:
        a.clear()

    steps = np.arange(1, Time_steps + 1)

    ax[0, 0].bar(np.linspace(0, lim_max, N_Group), new_dens, label=f"Density at T={T:.1f}",
                 color='salmon', alpha=0.3, width=lim_max / N_Group)
    ax[0, 0].scatter(np.linspace(0, lim_max, N_Group), mean_dens, label="Running Mean", marker='x', color='red')
    if weighted:
        ax[0, 0].scatter(np.linspace(0, lim_max, N_Group), w_mean_dens, label='Weighted Mean', marker='.', color='black')
    ax[0, 0].set_xlim(0, xlim_max)
    ax[0, 0].set_xlabel('Fragment Length')
    ax[0, 0].set_ylabel('Fragment Count')
    ax[0, 0].set_title('Fragment Length Distribution')
    ax[0, 0].legend()

    ax[0, 1].plot(np.linspace(Time_scale, Time_scale * len(Dist_mean_list), len(Dist_mean_list)),
                  Dist_mean_list, label='KS Distance')
    if weighted:
        ax[0, 1].plot(np.linspace(Time_scale, Time_scale * len(w_Dist_mean_list), len(w_Dist_mean_list)),
                      w_Dist_mean_list, label='Weighted KS')
    ax[0, 1].set_ylim(0, 0.75)
    ax[0, 1].set_title('KS Distance to Running Mean')
    ax[0, 1].legend()

    ax[1, 0].plot(steps, block_fragmentation, marker='o', label='Fragmentation')
    ax[1, 0].plot(steps, block_immigration, marker='o', label='Immigration')
    ax[1, 0].plot(steps, block_exit, marker='o', label='Exit')
    ax[1, 0].set_title('Events Per Block')
    ax[1, 0].set_xlabel('Block')
    ax[1, 0].set_ylabel('Event Count')
    ax[1, 0].legend()

    ax[1, 1].plot(steps, np.cumsum(block_fragmentation), label='Fragmentation')
    ax[1, 1].plot(steps, np.cumsum(block_immigration), label='Immigration')
    ax[1, 1].plot(steps, np.cumsum(block_exit), label='Exit')
    ax[1, 1].set_title('Cumulative Events')
    ax[1, 1].set_xlabel('Block')
    ax[1, 1].legend()

    ax[2, 0].plot(steps, block_runtime, marker='o', color='black')
    ax[2, 0].set_title('Real Runtime Per Block')
    ax[2, 0].set_xlabel('Block')
    ax[2, 0].set_ylabel('Seconds')

    ax[2, 1].plot(steps, block_fragment_count, color='purple')
    ax[2, 1].set_title('Fragment Count')
    ax[2, 1].set_xlabel('Block')

    ax[3, 0].plot(steps, block_creation_rate, label='Creation Rate')
    ax[3, 0].plot(steps, block_exit_rate, label='Exit Rate')
    ax[3, 0].axhline(0, linestyle='--', color='black')
    ax[3, 0].set_title('Creation vs Exit Rates')
    ax[3, 0].set_xlabel('Block')
    ax[3, 0].legend()

    ax[3, 1].scatter(block_fragment_count, block_net_rate, c=steps, cmap='viridis', s=60)
    ax[3, 1].axhline(0, linestyle='--', color='red')
    ax[3, 1].set_xlabel('Fragment Number')
    ax[3, 1].set_ylabel('Net Growth Rate')
    ax[3, 1].set_title('Stationary Stability Landscape')

    plt.tight_layout()
    display_handle.update(fig)


def _plot_event_summary(event_log, event_counts, station_dens, lim_max, xlim_max, N_Group, save_fig, path):
    """Render the compact post-run summary plots (diagnostics=False)."""
    events = ['fragmentation', 'immigration', 'exit']

    fig_event_time, ax_event_time = plt.subplots(figsize=(10, 5))
    cumulative_times = {event: [0] for event in events}
    times = [0]
    for event_type, event_time in event_log:
        times.append(times[-1] + event_time)
        for e in events:
            cumulative_times[e].append(cumulative_times[e][-1] + (1 if e == event_type.lower() else 0))
    for event in events:
        ax_event_time.plot(times, cumulative_times[event], label=event.capitalize(), drawstyle='steps-post')
    ax_event_time.set_xlabel('Time')
    ax_event_time.set_ylabel('Cumulative Events')
    ax_event_time.set_title('Event Timeline')
    ax_event_time.legend()
    if save_fig:
        fig_event_time.savefig(path + '/event_timeline.png')
    display(fig_event_time)
    plt.close(fig_event_time)

    fig_event_count, ax_event_count = plt.subplots(figsize=(6, 4))
    ax_event_count.bar(events, [event_counts[e] for e in events])
    ax_event_count.set_title('Total Event Counts')
    ax_event_count.set_ylabel('Count')
    if save_fig:
        fig_event_count.savefig(path + '/event_counts.png')
    display(fig_event_count)
    plt.close(fig_event_count)

    fig_density, ax_density = plt.subplots(1, 2, figsize=(15, 5))

    zoom_bins = min(int(N_Group * (xlim_max / lim_max)), N_Group)
    bins_zoom = np.linspace(0, xlim_max, zoom_bins + 1)
    zoom_dens = station_dens[:zoom_bins]
    ax_density[0].bar(bins_zoom[:-1], zoom_dens, width=xlim_max / zoom_bins)
    ax_density[0].set_title(f'Density (0 to {xlim_max} bp)')
    ax_density[0].set_xlabel('Fragment Length (bp)')
    ax_density[0].set_ylabel('Density')

    bins_full = np.linspace(0, lim_max, N_Group + 1)
    ax_density[1].bar(bins_full[:-1], station_dens, width=lim_max / N_Group)
    ax_density[1].set_title('Density (Full View to lim_max)')
    ax_density[1].set_xlabel('Fragment Length (bp)')
    ax_density[1].set_ylabel('Density')

    fig_density.tight_layout()
    if save_fig:
        fig_density.savefig(path + '/density_views.png')
    display(fig_density)
    plt.close(fig_density)


# ── Stationary distribution simulator ────────────────────────────────────────
# Optimized event loop matching trimed_multi_2's structure:
#   - Fixed Time_scale per block (no adaptive retargeting)
#   - max_events_per_block as the sole per-block safety cap
#   - No max_wall_seconds / max_fragments / timed_out machinery

def run_to_stationarity(x, frag_speed, N_split,
                         alpha_f, Nimm, imm_rate, ex_rate, region_start, region_end,
                         Time_scale, N_Group, KS_threshold, Step_Max, B_ex, alpha_e=0,
                         weighted=False, plot=False, cfDNA=False, lim_max=200, xlim_max=200,
                         save_fig=False, norm_imm=False, exp_imm=False, mu_i=0, diagnostics=False,
                         max_events_per_block=3000, pre_imm_frag=False):
    """
    Run the FragExIm Markov chain until the KS distance between the current
    fragment-length distribution and its running mean falls below
    KS_threshold, or Step_Max time-blocks elapse, then measure stationary
    event rates.

    Accessibility/sequence-BLIND: no genome_seq, cut_prob, access, kernels,
    kernel_weights, or gamma_mean -- the fragmentation rate depends only on
    fragment length, and cut sites are chosen uniformly at random.

    Parameters
    ----------
    Time_scale : float
        Simulated time per block, before the KS distance is updated.
        Fixed for the whole run -- no adaptive retargeting.
    N_Group : int
        Number of length bins used for the empirical distribution.
    KS_threshold : float
        Convergence threshold for the KS distance.
    max_events_per_block : int
        Hard cap on FragExIm events within a single block, independent of
        Time_scale.  Without this, a block with extreme rate parameters can
        require millions of events to accumulate Time_scale worth of
        simulated time.  Default 3000.
    pre_imm_frag : bool
        If True, immigration fragments are pre-cut at uniform-random sites
        across the region ("apoptosis"-style).  If False (default), each
        immigrant arrives as a single whole uncut fragment with random
        length and random start.
    weighted : bool
        Use a time-weighted running mean for faster convergence.
    plot : bool
        Show live plots while the simulation runs.
    diagnostics : bool
        If True, additionally track and return per-block event
        counts/runtimes/rates, show a 4x2 live dashboard, and print an
        extended stationary-regulation analysis at the end.

    Returns
    -------
    dict
        Summary statistics.  When diagnostics=True the dict additionally
        contains the per-block arrays.
    """

    ########################################################################
    # INITIALISATION
    ########################################################################

    T = 0
    N_Event = 0

    run_cum_count = x.cum_dist(N_Group, lim_max, count=True)
    run_dens = x.density(N_Group, lim_max, count=True)
    # Seed these so a KeyboardInterrupt before the first block still leaves
    # well-defined values for the FINAL STATIONARY DISTRIBUTION section below.
    mean_cum_count = run_cum_count.copy()

    Time_steps = 0
    KS_dist_mean = 1
    Dist_mean_list = []

    effective_time_scale = float(Time_scale)
    capped_blocks = 0

    event_log = []
    event_counts = {'fragmentation': 0, 'immigration': 0, 'exit': 0}

    if diagnostics:
        block_fragmentation, block_immigration, block_exit = [], [], []
        block_total_events = []
        block_runtime, block_simtime = [], []
        block_fragment_count, block_mean_length = [], []
        block_creation_rate, block_exit_rate, block_net_rate = [], [], []

    ########################################################################
    # SAVE DIRECTORY
    ########################################################################

    path = None
    if save_fig:
        parent_dir = r'../Simulation Output/Stationary Plots/'
        directory = (
            str(frag_speed) + '_' + str(N_split) + '_' + str(alpha_f) + '_' +
            str(Nimm) + '_' + str(imm_rate) + '_' + str(Time_scale) + '_' +
            str(N_Group) + '_' + str(KS_threshold) + '_' + str(Step_Max)
        )
        path = os.path.join(parent_dir, directory)
        if not os.path.exists(path):
            os.mkdir(path)

    ########################################################################
    # WEIGHTED INITIALISATION
    ########################################################################

    if weighted:
        w_run_cum_count = x.cum_dist(N_Group, lim_max, count=True)
        w_run_dens = x.density(N_Group, lim_max, count=True)
        w_mean_cum_count = w_run_cum_count.copy()
        w_KS_dist_mean = 1
        w_Dist_mean_list = []

    ########################################################################
    # MAIN SIMULATION
    ########################################################################

    try:
        if plot and diagnostics:
            plt.ioff()
            fig, ax = plt.subplots(4, 2, figsize=(16, 16))
            display_handle = display(fig, display_id=True)

        while KS_dist_mean > KS_threshold and Time_steps < Step_Max:
            Time_steps += 1
            t = 0
            block_event_count = 0

            if diagnostics:
                block_start_time = time.time()
                frag_block = imm_block = exit_block = 0

            # ── run one effective_time_scale-long block of FragExIm events ──
            # (capped at max_events_per_block events -- without this, a block
            # with extreme rate parameters can require an unbounded number of
            # events to accumulate Time_scale worth of simulated time.)
            while t < effective_time_scale and block_event_count < max_events_per_block:
                Event, Event_time = x.FragExIm(
                    frag_speed, N_split, alpha_f,
                    Nimm, imm_rate, ex_rate, region_start, region_end, T,
                    B_ex, alpha_e, norm_imm=norm_imm, exp_imm=exp_imm, mu_i=mu_i,
                    pre_imm_frag=pre_imm_frag,
                )

                event_type = Event.lower()
                event_log.append((Event, T + Event_time))
                event_counts[event_type] += 1

                if diagnostics:
                    if event_type == "fragmentation":
                        frag_block += 1
                    elif event_type == "immigration":
                        imm_block += 1
                    elif event_type == "exit":
                        exit_block += 1

                N_Event += 1
                block_event_count += 1
                t += Event_time
                T += Event_time

            if block_event_count >= max_events_per_block:
                capped_blocks += 1

            # Recording new density and new cumulative count, adding to the
            # running total to give mean_dens / mean_cum_count.
            new_dens = x.density(N_Group, lim_max, count=True)
            new_cum_count = x.cum_dist(N_Group, lim_max, count=True)
            run_dens += new_dens
            run_cum_count += new_cum_count
            mean_dens = run_dens / Time_steps
            mean_cum_count = run_cum_count / Time_steps

            # KS distance between the running mean and this block's snapshot.
            KS_dist_mean = KS_Dist(mean_cum_count, new_cum_count)
            # Fixed at 0.5 for the first 5 blocks so the loop can't terminate
            # before the running mean has had a chance to stabilize.
            if Time_steps <= 5:
                KS_dist_mean = 0.5
            Dist_mean_list.append(KS_dist_mean)

            if weighted:
                w_run_dens += Time_steps * new_dens
                w_run_cum_count += Time_steps * new_cum_count
                w_mean_dens = 2 * w_run_dens / (Time_steps * (Time_steps + 1))
                w_mean_cum_count = 2 * w_run_cum_count / (Time_steps * (Time_steps + 1))
                w_KS_dist_mean = KS_Dist(w_mean_cum_count, new_cum_count)
                if Time_steps <= 5:
                    w_KS_dist_mean = 0.5
                w_Dist_mean_list.append(w_KS_dist_mean)

            if diagnostics:
                runtime_block = time.time() - block_start_time
                current_fragments = len(x.Frag_lens)
                mean_length = np.mean(x.Frag_lens) if current_fragments > 0 else 0

                block_fragmentation.append(frag_block)
                block_immigration.append(imm_block)
                block_exit.append(exit_block)
                block_total_events.append(frag_block + imm_block + exit_block)
                block_runtime.append(runtime_block)
                block_simtime.append(T)
                block_fragment_count.append(current_fragments)
                block_mean_length.append(mean_length)

                creation_rate = (frag_block + imm_block) / effective_time_scale
                exit_rate = exit_block / effective_time_scale
                block_creation_rate.append(creation_rate)
                block_exit_rate.append(exit_rate)
                block_net_rate.append(creation_rate - exit_rate)

            if plot:
                if diagnostics:
                    _plot_stationary_dashboard(
                        fig, ax, display_handle, T, Time_scale, Time_steps,
                        new_dens, mean_dens, Dist_mean_list,
                        block_fragmentation, block_immigration, block_exit,
                        block_runtime, block_fragment_count,
                        block_creation_rate, block_exit_rate, block_net_rate,
                        lim_max, N_Group, xlim_max, weighted,
                        w_mean_dens=w_mean_dens if weighted else None,
                        w_Dist_mean_list=w_Dist_mean_list if weighted else None,
                    )
                else:
                    fig_snap, ax_snap = plt.subplots(3, figsize=(10, 8), frameon=True)
                    ax_snap[0].bar(np.linspace(0, lim_max, N_Group), new_dens,
                                   label=f"Density at time {T: .1f}", color='salmon', alpha=0.2, width=lim_max / N_Group)
                    ax_snap[0].scatter(np.linspace(0, lim_max, N_Group), mean_dens,
                                       label=f"Running Mean Density at time {T: .1f}", marker='x', color='r', alpha=0.5)
                    ax_snap[0].set_xlim(0, xlim_max)
                    ax_snap[0].set_xlabel('Fragment length')
                    ax_snap[0].set_ylabel('Fragment count')
                    ax_snap[0].set_title('Fragment Lengths Frequency')
                    ax_snap[1].plot(np.linspace(Time_scale, Time_scale * len(Dist_mean_list), len(Dist_mean_list)),
                                    Dist_mean_list, label="Distance to Running Mean")
                    ax_snap[1].set_ylim(0, 0.75)
                    ax_snap[1].set_title('KS Distance to Running Mean')
                    ax_snap[2].hist(x.Frag_labs, Time_steps)
                    ax_snap[2].set_title('Immigration Time Distribution')
                    if weighted:
                        ax_snap[0].scatter(np.linspace(0, lim_max, N_Group), w_mean_dens,
                                           label=f"weighted Running Mean Density at time {T: .1f}", marker='.', color='k', alpha=0.5)
                        ax_snap[1].plot(np.linspace(Time_scale, Time_scale * len(w_Dist_mean_list), len(w_Dist_mean_list)),
                                        w_Dist_mean_list, label="Distance to Weighted Running Mean")
                    ax_snap[0].legend(loc=0, prop={'size': 8})
                    ax_snap[1].legend(loc=0, prop={'size': 8})
                    ax_snap[2].legend(loc=1, prop={'size': 8})

                    if save_fig:
                        fig_name = (
                            str(frag_speed) + '_' + str(N_split) + '_' + str(alpha_f) + '_' +
                            str(Nimm) + '_' + str(imm_rate) + '_' + str(Time_scale) + '_' +
                            str(N_Group) + '_' + str(KS_threshold) + '_' + str(Step_Max) +
                            '_' + str(int(T))
                        )
                        fig_snap.savefig(path + '/' + fig_name + '.png', transparent=False)
                    fig_snap.tight_layout()
                    display(fig_snap)
                    clear_output(wait=True)
                    plt.pause(0.1)

            if weighted:
                KS_dist_mean = w_KS_dist_mean

        if plot and diagnostics:
            plt.close(fig)

    except KeyboardInterrupt:
        print("Simulation interrupted. Returning current state as final results.")

    ########################################################################
    # FINAL STATIONARY DISTRIBUTION
    ########################################################################

    Mixing_Time = T
    station_dens = np.diff(w_mean_cum_count) if weighted else np.diff(mean_cum_count)

    Equilibrium = Time_steps < Step_Max
    np.set_printoptions(precision=2)

    # Compact summary plots (event timeline, event counts, density views).
    # The 4x2 dashboard above already covers this ground for diagnostics
    # mode, so these are only generated in the plain (non-diagnostics) case.
    if (plot or save_fig) and not diagnostics:
        _plot_event_summary(event_log, event_counts, station_dens, lim_max, xlim_max, N_Group, save_fig, path)

    ########################################################################
    # STATIONARY RECORDING PHASE
    ########################################################################
    # Run a further effective_time_scale worth of events at the (assumed)
    # stationary state to directly measure per-event-type rates.

    stationary_event_counts = {'fragmentation': 0, 'immigration': 0, 'exit': 0}
    stationary_time = 0.0
    stationary_event_count = 0

    while stationary_time < effective_time_scale and stationary_event_count < max_events_per_block:
        Event, Event_time = x.FragExIm(
            frag_speed, N_split, alpha_f,
            Nimm, imm_rate, ex_rate, region_start, region_end, T,
            B_ex, alpha_e, norm_imm=norm_imm, exp_imm=exp_imm, mu_i=mu_i,
            pre_imm_frag=pre_imm_frag,
        )
        stationary_event_counts[Event.lower()] += 1
        stationary_time += Event_time
        T += Event_time
        stationary_event_count += 1

    if stationary_time > 0:
        Phi_F = stationary_event_counts['fragmentation'] / stationary_time
        Phi_I = stationary_event_counts['immigration'] / stationary_time
        Phi_E = stationary_event_counts['exit'] / stationary_time
    else:
        Phi_F = Phi_I = Phi_E = float('nan')

    if diagnostics:
        print("\n================ STATIONARY ANALYSIS ================\n")
        print(f"Phi_F = {Phi_F:.5f}")
        print(f"Phi_I = {Phi_I:.5f}")
        print(f"Phi_E = {Phi_E:.5f}")
        print("\ndE[N]/dt \u2248 Phi_F + Phi_I - Phi_E")

        total_creation = Phi_F + Phi_I
        print(f"\nCreation rate = {total_creation:.5f}")
        print(f"Removal rate  = {Phi_E:.5f}")

        if abs(total_creation - Phi_E) < 0.05 * (total_creation + Phi_E):
            print("\nSystem approximately stationary.")
        elif total_creation > Phi_E:
            print("\nFragment population tends to grow.")
        else:
            print("\nFragment population tends to shrink.")
    else:
        print({"Phi_F": Phi_F, "Phi_E": Phi_E, "Phi_I": Phi_I})

    ########################################################################
    # RETURN
    ########################################################################

    result = {
        "Equilibrium": Equilibrium,
        "mixing_time": Mixing_Time,
        "stationary_time": stationary_time,
        "stationary_dens": station_dens,
        "stationary_counts": stationary_event_counts,
        "Phi_F": Phi_F,
        "Phi_I": Phi_I,
        "Phi_E": Phi_E,
        "KS_distance": Dist_mean_list,
        "frag_list": x,
        "capped_blocks": capped_blocks,
    }

    if diagnostics:
        result.update({
            "block_fragmentation": block_fragmentation,
            "block_immigration": block_immigration,
            "block_exit": block_exit,
            "block_total_events": block_total_events,
            "block_runtime": block_runtime,
            "block_fragment_count": block_fragment_count,
            "block_mean_length": block_mean_length,
            "block_creation_rate": block_creation_rate,
            "block_exit_rate": block_exit_rate,
            "block_net_rate": block_net_rate,
        })

    return result


# ── Backward-compatible aliases ──────────────────────────────────────────────

def stationary2(*args, **kwargs):
    """Alias for run_to_stationarity(..., diagnostics=False)."""
    kwargs.setdefault('diagnostics', False)
    return run_to_stationarity(*args, **kwargs)


def stationary_runtime_analysis(*args, **kwargs):
    """Alias for run_to_stationarity(..., diagnostics=True)."""
    kwargs.setdefault('diagnostics', True)
    return run_to_stationarity(*args, **kwargs)


def append_fragments_to_param_file(
    frag_list,
    param_name,
    region_id,
    out_dir="../sim_fragments",
    strand="+"
):
    Path(out_dir).mkdir(exist_ok=True)
    out_path = Path(out_dir) / f"{param_name}.tsv"

    records = []
    n = len(frag_list.Frag_lens)
    for i in range(n):
        start = frag_list.Frag_starts[i]
        length = frag_list.Frag_lens[i]
        end = start + length
        records.append({
            "param_set": param_name,
            "region_id": region_id,
            "chrom": region_id.split(":")[0],
            "start": int(start),
            "end": int(end),
            "length": int(length),
            "strand": strand
        })

    df_new = pd.DataFrame(records)
    if out_path.exists():
        df_old = pd.read_csv(out_path, sep="\t")
        df = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df = df_new
    df.to_csv(out_path, sep="\t", index=False)


PARAM_REGISTRY = "param_registry.json"


def get_or_create_param_name(params):
    path = Path(PARAM_REGISTRY)
    if path.exists():
        registry = json.loads(path.read_text())
    else:
        registry = {}

    for name, saved in registry.items():
        if saved == params:
            return name

    param_name = f"param_{len(registry) + 1}"
    registry[param_name] = params
    path.write_text(json.dumps(registry, indent=2))
    return param_name


def normalize_params(params, ndigits=6):
    out = {}
    for k, v in params.items():
        if isinstance(v, float):
            out[k] = round(v, ndigits)
        elif isinstance(v, list):
            out[k] = [round(x, ndigits) if isinstance(x, float) else x for x in v]
        else:
            out[k] = v
    return out
