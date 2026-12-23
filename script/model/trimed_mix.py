import json
import os
import time
from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import clear_output, display
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.linear_model import LinearRegression


class DNaseKernel:
    """
    Cutting-preference kernel combining:
      - sequence motif score (via a k-mer lookup table)
      - nucleosome/chromatin accessibility score (nuc_propensity / cut_prob)
      - an optional fragment-length preference multiplier
    """

    def __init__(self, name, motif_dict=None, w_seq=0.0, kmer=2,
                 norm_mode='min_max', length_pref=None,
                 base_pref=None, pref_window=1):
        """
        base_pref: dict mapping single-base letters ('A','C','G','T') to a
                 bias added (scaled by w_seq) whenever that base occurs at the
                 candidate cut site, e.g. {'C': 1.8} prefers C, {'A': 1.0,
                 'G': 1.0} prefers A and G. Bases omitted from the dict get a
                 bias of 0. Replaces the old global gc_bias, which could only
                 express a symmetric G/C-vs-A/T preference; this lets each
                 kernel reflect nuclease-specific end-motif preferences
                 reported in the literature (e.g. DNASE1L3 -> C, DFFB -> A/G,
                 DNASE1 -> T; see Han et al. 2020, Chan et al. 2020, Zhou et
                 al. 2023).
        pref_window: number of bases over which each base's local frequency
                 is smoothed before the bias is applied (1 = per-base, no
                 smoothing). Replaces the old gc_window.
        length_pref: optional hard threshold on which fragment lengths this
                 kernel acts on, e.g. {'type': 'step', 'midpoint': 130, 'scale': 1.0}
                 gives full weight to fragments <= 130 bp and zero weight above.
                 None means no length preference (kernel acts on any length).
        """
        self.name = name
        self.motif_dict = motif_dict or {}
        self.kmer = kmer
        self.norm_mode = norm_mode

        # w_nuc is no longer a free parameter -- it's whatever w_seq doesn't
        # use, so the two always sum to 1 without needing separate normalization.
        self.w_seq = float(np.clip(w_seq, 0.0, 1.0))
        self.w_nuc = 1.0 - self.w_seq

        self.length_pref = length_pref
        self.base_pref = base_pref or {}
        self.pref_window = pref_window

        self._lut = None          # lazily built k-mer lookup table
        self._base_map = None     # lazily built ASCII->code map

    # ── length preference ──────────────────────────────────────────────
    def _length_multiplier(self, frag_len):
        """
        Hard length threshold: fragments at or below `midpoint` get full
        weight `scale`, fragments above get zero weight. `length_pref=None`
        means the kernel has no length preference (multiplier is always 1).
        """
        if self.length_pref is None or frag_len is None:
            return 1.0
        p = self.length_pref
        if p.get('type') == 'step':
            mid = p.get('midpoint', 160)
            scale = p.get('scale', 1.0)
            return float(scale if frag_len <= mid else 0.0)
        return 1.0

    # ── lazy setup ──────────────────────────────────────────────────────
    def _build_base_map(self):
        base_map = np.zeros(256, dtype=np.int64)
        for i, b in enumerate("ACGT"):
            base_map[ord(b)] = i
        self._base_map = base_map

    def _build_lookup(self):
        n_kmers = 4 ** self.kmer
        lut = np.zeros(n_kmers, dtype=float)
        for kmer, score in self.motif_dict.items():
            code = 0
            for ch in kmer.upper():
                code = code * 4 + {'A': 0, 'C': 1, 'G': 2, 'T': 3}.get(ch, 0)
            lut[code] = score
        self._lut = lut

    def _encode(self, genome_seq):
        if self._base_map is None:
            self._build_base_map()
        return self._base_map[np.frombuffer(genome_seq.upper().encode(), dtype=np.uint8)]

    # ── sequence motif score (vectorized k-mer lookup) ────────────────
    def compute_seq_score(self, genome_seq):
        L = len(genome_seq)
        if self.w_seq == 0 or not self.motif_dict:
            return np.zeros(L, dtype=float)
        if self._lut is None:
            self._build_lookup()

        codes = self._encode(genome_seq)
        if L < self.kmer:
            return np.zeros(L, dtype=float)

        windows = sliding_window_view(codes, self.kmer)         # (L-k+1, k)
        powers = 4 ** np.arange(self.kmer - 1, -1, -1)
        kmer_codes = windows @ powers
        scores = self._lut[kmer_codes]

        seq_score = np.zeros(L, dtype=float)
        half = self.kmer // 2
        seq_score[half: half + len(scores)] = scores
        return seq_score

    # ── per-base cutting preference ─────────────────────────────────────
    def compute_base_pref_score(self, genome_seq):
        L = len(genome_seq)
        if not self.base_pref:
            return np.zeros(L, dtype=float)
        if self._base_map is None:
            self._build_base_map()

        codes = self._encode(genome_seq)          # A=0 C=1 G=2 T=3
        score = np.zeros(L, dtype=float)
        kernel = None
        if self.pref_window > 1:
            kernel = np.ones(self.pref_window) / self.pref_window

        for base, bias in self.base_pref.items():
            if bias == 0:
                continue
            base_code = self._base_map[ord(base.upper())]
            is_base = (codes == base_code).astype(float)
            if kernel is not None:
                is_base = np.convolve(is_base, kernel, mode='same')
            score += bias * is_base

        return score

    # ── nucleosome / accessibility score ───────────────────────────────
    def compute_nuc_score(self, nuc_propensity):
        return np.asarray(nuc_propensity, dtype=float)

    # ── combine ─────────────────────────────────────────────────────────
    def apply_kernel(self, seq_slice, nuc_propensity):
        seq_score = self.compute_seq_score(seq_slice)
        pref_score = self.compute_base_pref_score(seq_slice)
        nuc_score = self.compute_nuc_score(nuc_propensity)

        if not (len(seq_score) == len(pref_score) == len(nuc_score)):
            n = min(len(seq_score), len(pref_score), len(nuc_score))
            # trim defensively — but this is a symptom, fix the real cause upstream too
            seq_score, pref_score, nuc_score = seq_score[:n], pref_score[:n], nuc_score[:n]
            

        total_score = self.w_seq * (seq_score + pref_score) + self.w_nuc * nuc_score
        total_score[total_score < 0] = 0.0

        if self.norm_mode == 'sum1':
            total_score /= np.sum(total_score) + 1e-12

        return total_score


# ── Named kernel instances ───────────────────────────────────────────────────
# Centralised here (rather than redefined per-notebook) so that other code in
# this module — e.g. FragExIm's pre-immigration step, which specifically needs
# "the DFFB kernel" — can look a kernel up by name instead of relying on
# positional list order.
#
# DNase1:    mild preference for T at the cut site, dominated by chromatin
#            accessibility. Hard length threshold: only cuts fragments
#            <= 130 bp, reflecting a preference for naked (nucleosome-free)
#            DNA. (DNASE1 is reported to preferentially generate T-ends,
#            e.g. Chen et al. 2022 / Han et al. 2020.)
# DNase1L3:  apoptotic nuclease, strong preference for C at the cut site
#            (linker DNA). No length preference. (DNASE1L3 is associated
#            with C-rich end motifs, e.g. Chan et al. 2020, Han et al. 2020.)
# DFFB/CAD:  apoptotic executioner nuclease, driven almost entirely by
#            chromatin/nucleosome structure, with a mild preference for A
#            and G at the cut site and no length preference. Used both as a
#            fragmentation kernel and as the kernel that shapes cut-site
#            probabilities for fragments entering the pool via immigration.

DNase1 = DNaseKernel(
    name="DNase1",
    w_seq=0.75,
    base_pref={'T': 0.3},
    pref_window=3,
    length_pref={'type': 'step', 'midpoint': 130, 'scale': 1.0},
)

DNase1L3 = DNaseKernel(
    name="DNase1L3",
    w_seq=0.15,
    base_pref={'C': 0.8},
    pref_window=5,
)

DFFB = DNaseKernel(
    name="DFFB",
    w_seq=0.1,
    base_pref={'A': 0.5, 'G': 0.5},
    pref_window=2,
)


def get_kernel_by_name(kernels, name):
    """
    Return the first kernel in `kernels` whose .name matches `name`
    (case-insensitive), or None if not found.
    """
    if not kernels:
        return None
    for k_obj in kernels:
        if getattr(k_obj, 'name', None) is not None and k_obj.name.upper() == name.upper():
            return k_obj
    return None


# ── Fragmentation mechanism ──────────────────────────────────────────────────
# Each fragment has a genomic start, a length, and a label (time of last
# immigration).  On split the child fragments inherit the parent label.
# Frag_List holds three parallel arrays and drives the Gillespie event loop.

class Frag_List:

    def __init__(self, Frag_lens, Frag_labs, Frag_starts=None, Frag_origins=None):
        # Attributes use snake_case internally; PascalCase names kept as
        # aliases below for backward compatibility with existing notebooks.
        # Frag_origins holds, per fragment, the index into the `origins`
        # list (each origins[k] is a dict with "access"/"cut_prob"/"weight"
        # for one genomic region) that the fragment originated from --
        # this is what lets a single Frag_List track fragments drawn from
        # multiple, independently-weighted origin regions.
        self.frag_lens    = np.asarray(Frag_lens,  dtype=float)
        self.frag_labs    = np.asarray(Frag_labs,  dtype=float)
        self.frag_starts  = np.asarray(Frag_starts, dtype=float) if Frag_starts is not None else np.array([], dtype=float)
        self.frag_origins = np.asarray(Frag_origins, dtype=int) if Frag_origins is not None else np.array([], dtype=int)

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

    @property
    def Frag_origins(self):   return self.frag_origins
    @Frag_origins.setter
    def Frag_origins(self, v): self.frag_origins = np.asarray(v, dtype=int) if v is not None else np.array([], dtype=int)

    def get_ends(self):
        return (self.Frag_lens + self.Frag_starts)

    def __str__(self):
        info = "\n".join([
            f"Origin: {o}, Start: {s:.3f}, Length: {l:.3f}, End: {e:.3f}, Label: {lab:.8f}"
            for o, s, l, e, lab in zip(self.Frag_origins, self.Frag_starts, self.Frag_lens, self.get_ends(), self.Frag_labs)
        ])
        return info

    def age(self, T):
        "age function gives the age of the fragments, T= current time"
        return np.asarray([T-lab for lab in self.Frag_labs])

    def get_frag_rates(self, alpha_f, gamma_mean, origins, region_start):
        """
        Compute per-fragment fragmentation rates across multiple origins.

        PERF-2 (multi-origin): fragments are grouped by their origin index
        (Frag_origins), and within each group the rate is computed via a
        prefix-sum (cumulative sum) over that origin's access array, so
        mean(access[s:s+L]) is O(1) per fragment instead of O(L). The
        prefix-sum cache is lazily built and stored on the origin dict
        itself (origins[k]["_access_cum"]) so it survives across calls and
        is only rebuilt if that origin's access array changes length.

        origins: list of dicts, each with at least an "access" array for
            that origin's region (region_start..region_start+len-1).

        Returns: np.array of per-fragment rates (floats).
        """
        n = len(self.Frag_lens)
        rates = np.zeros(n, dtype=float)
        if n == 0:
            return rates

        region_start_int = int(region_start)
        starts     = np.asarray(self.Frag_starts, dtype=int)
        lengths    = np.asarray(self.Frag_lens, dtype=int)
        origin_idx = np.asarray(self.Frag_origins, dtype=int)

        for k in np.unique(origin_idx):
            origin = origins[k]
            access_arr = np.asarray(origin["access"], dtype=float)

            # ── lazy cache build / invalidation, kept on the origin dict ──
            cum = origin.get("_access_cum")
            if cum is None or len(cum) != len(access_arr) + 1:
                cum = np.empty(len(access_arr) + 1, dtype=float)
                cum[0] = 0.0
                np.cumsum(access_arr, out=cum[1:])
                origin["_access_cum"] = cum

            region_len = len(access_arr)
            mask = origin_idx == k

            s_idx = starts[mask] - region_start_int
            lv = lengths[mask]

            valid = (lv > 0) & (s_idx >= 0) & (s_idx + lv <= region_len)
            sub_rates = np.zeros(mask.sum(), dtype=float)

            if valid.any():
                sv = s_idx[valid]
                lvv = lv[valid].astype(float)

                # O(1) mean via prefix sum: mean = (cum[s+L] - cum[s]) / L
                mean_signal = (cum[sv + lv[valid]] - cum[sv]) / lvv
                mean_signal = np.maximum(mean_signal, 0.0)

                mean_weight   = mean_signal ** gamma_mean
                length_weight = lvv ** alpha_f

                sub_rates[valid] = np.maximum(mean_weight * length_weight, 0.0)

            rates[mask] = sub_rates

        if not rates.any():
            rates += 1e-12  # fallback to avoid division by zero

        return rates


    def frag_time(self, frag_speed, alpha_f, gamma_mean, origins, region_start):
        """
        Sample next fragmentation waiting time using total_rate = frag_speed * sum(rates).
        Returns: exponential random variable Exp(1 / total_rate).
        """
        rates = (self.get_frag_rates(alpha_f, gamma_mean, origins, region_start))
        total_rate = frag_speed * np.sum(rates)
        if total_rate <= 0:
            total_rate = 1e-12
        return np.random.exponential(1.0 / total_rate)

    def imm_time(self, imm_rate):
        "imm_time gives next immigration time, which is exponential with imm_rate"
        return np.random.exponential(1/(imm_rate))

    def imm(self, new_Frags):
        "Add new_Frags into existing fragment lists, fragment"
        self.Frag_lens = np.append(self.Frag_lens, new_Frags.Frag_lens)
        self.Frag_labs = np.append(self.Frag_labs, new_Frags.Frag_labs)
        self.Frag_starts = np.append(self.Frag_starts, new_Frags.Frag_starts)
        self.Frag_origins = np.append(self.Frag_origins, new_Frags.Frag_origins)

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
        self.Frag_origins = np.delete(self.Frag_origins, frag_gone)

    def _choose_dnase(self, kernels, kernel_weights, frag_len):
        """
        Choose which DNase acts on this fragment (extracellular fragmentation
        only). DFFB is excluded automatically: it represents intracellular
        (apoptotic) fragmentation and is applied separately via dffb_kernel
        in split_dffb_apoptosis -- it is never eligible here regardless of
        whether it's present in `kernels`.

        kernel_weights should have one entry per NON-DFFB kernel in
        `kernels`, in the order they appear -- e.g. for
        kernels=[DNase1, DNase1L3, DFFB], pass kernel_weights=[0.25, 0.75]
        (no trailing 0 for DFFB needed).
        """
        selectable = [(idx, k_obj) for idx, k_obj in enumerate(kernels) if k_obj.name != "DFFB"]
        if not selectable:
            raise ValueError("_choose_dnase: no non-DFFB kernels available to select from.")

        if kernel_weights is None:
            kernel_weights = [1.0 / len(selectable)] * len(selectable)
        elif len(kernel_weights) != len(selectable):
            raise ValueError(
                f"_choose_dnase: expected {len(selectable)} kernel_weights, one per "
                f"non-DFFB kernel ({[k_obj.name for _, k_obj in selectable]}), "
                f"got {len(kernel_weights)}."
            )

        scores = []
        for (idx, k_obj), w in zip(selectable, kernel_weights):
            length_factor = k_obj._length_multiplier(frag_len)
            scores.append(w * length_factor)

        scores = np.asarray(scores, dtype=float)

        if scores.sum() <= 0:
            scores[:] = 1.0 / len(scores)
        else:
            scores /= scores.sum()

        choice = np.random.choice(len(selectable), p=scores)
        dnase_idx = selectable[choice][0]
        return dnase_idx

    def split_kernel(self,
                    N_split,
                    genome_seq,
                    origins,
                    region_start,
                    kernels,
                    kernel_weights=None,
                    alpha_f=1.0,
                    gamma_mean=1.0,
                    low_threshold=5):
        """
        Kernel-aware split:
        - select a fragment by frag_rate (based on nucleosome occupancy),
        - look up the cut_prob track for that fragment's origin region,
        - compute combined kernel score on the fragment's slice (seq + nuc)
        - sample N_split-1 cut points with probabilities proportional to combined
        NOTES:
        - genome_seq expected to be indexed in genomic coordinates region_start .. region_start+len-1
        - Frag_lens and Frag_starts are integers
        - the new child fragments inherit the parent's origin index
        """
        # Compute fragment rates based on nucleosome occupancy
        frag_rates = self.get_frag_rates(alpha_f, gamma_mean, origins, region_start)
        frag_prob = frag_rates / np.linalg.norm(frag_rates, 1) if np.linalg.norm(frag_rates, 1) > 0 else np.ones_like(frag_rates) / len(frag_rates)
        i = np.random.choice(self.Frag_lens.size, 1, p=frag_prob)[0]

        frag_start = int(self.Frag_starts[i])
        frag_len = int(self.Frag_lens[i])
        if frag_len <= 0:
            return

        frag_end = frag_start + frag_len

        # fragment slice relative to genome_seq array
        start_idx = max(0, frag_start - region_start)
        end_idx = min(len(genome_seq), frag_end - region_start)
        if end_idx <= start_idx:
            return

        ori_idx = self.Frag_origins[i]
        cut_prob = origins[ori_idx]["cut_prob"]

        seq_slice = genome_seq[start_idx:end_idx]
        nuc_slice = np.asarray(cut_prob[start_idx:end_idx], dtype=float)

        # 1️⃣ Choose which DNase acts on this fragment
        dnase_idx = self._choose_dnase(kernels, kernel_weights, frag_len)
        k_obj = kernels[dnase_idx]

        # 2️⃣ Compute cut probabilities using that DNase
        p = k_obj.apply_kernel(seq_slice, nuc_slice)
        p = np.asarray(p, dtype=float)
        p = np.maximum(p, 0.0)

        if p.sum() <= 0:
            return

        p = p / p.sum()

        # sample without replacement N_split-1 cut indices within slice
        if (N_split - 1) >= len(p):
            # too many splits requested -> split at all positions => pieces of length 1
            cut_indices = np.arange(len(p) - 1)
        else:
            cut_indices = np.sort(np.random.choice(len(p), size=(N_split - 1), replace=False, p=p))

        # convert cut_indices into fragment-relative lengths
        cut_sites = np.array([0] + cut_indices.tolist() + [len(p)])
        new_lengths = np.diff(cut_sites).astype(int)

        # apply low_threshold and ensure integers
        keep_mask = new_lengths > low_threshold
        if not np.any(keep_mask):
            return
        new_lengths = new_lengths[keep_mask]
        # starts of new fragments (genomic coordinates)
        # cut_sites[:-1] correspond to start offsets within the slice
        starts_offsets = cut_sites[:-1][keep_mask]
        new_starts = frag_start + starts_offsets

        # replace fragment i with the new fragments (children inherit the
        # parent's label and origin index)
        new_frag_labs = np.ones(len(new_lengths)) * self.Frag_labs[i]
        new_frag_origins = np.full(len(new_lengths), ori_idx)
        self.Frag_lens = np.append(np.delete(self.Frag_lens, i), new_lengths)
        self.Frag_labs = np.append(np.delete(self.Frag_labs, i), new_frag_labs)
        self.Frag_origins = np.append(np.delete(self.Frag_origins, i), new_frag_origins)
        self.Frag_starts = np.append(np.delete(self.Frag_starts, i), new_starts)


    def sample_immigration_fragments(self, Nimm, ori_idx, genome_seq, cut_prob, region_start, region_end, time,
                                      dffb_kernel=None, mode='apoptosis'):
        """
        Immigration fragments:
          - apoptosis: stochastic cuts guided by cutting probability. If a
            DFFB kernel is supplied, cut-site weights come from that kernel's
            apply_kernel(genome_seq, cut_prob) — i.e. the same sequence- and
            accessibility-aware model used for in-pool fragmentation — rather
            than raw normalized cut_prob. This reflects that pre-immigration
            (apoptotic) fragmentation is itself DFFB/CAD-driven. Falls back to
            raw normalized cut_prob if no kernel is given.
          - necrosis: long, uniform chunks (no enzymatic sequence preference,
            so no DNase kernel is used here).
        """
        region_length = region_end - region_start
        if region_length <= 0:
            return

        starts, lens = [], []
        min_size = 100

        if mode == 'apoptosis':
            # Use the full region
            nuc_slice = np.asarray(cut_prob, dtype=float)
            if np.any(np.isnan(nuc_slice)) or np.any(np.isinf(nuc_slice)):
                raise ValueError("Cut probability contains NaN or inf values.")

            # Step 1: decide number of cuts probabilistically
            # Use 5–15 potential cut sites depending on region length
            max_cuts = max(1, region_length // 200)  # 1 cut per ~200 bp
            n_cuts = np.random.randint(1, max_cuts + 1)

            cut_probs = None
            if dffb_kernel is not None and genome_seq is not None and len(genome_seq) == region_length:
                p = dffb_kernel.apply_kernel(genome_seq, nuc_slice)
                p = np.maximum(np.asarray(p, dtype=float), 0.0)
                if p.sum() > 0:
                    cut_probs = p / p.sum()
            if cut_probs is None:
                cut_probs = nuc_slice / nuc_slice.sum()

            cut_positions = np.random.choice(np.arange(region_length), size=n_cuts, replace=False, p=cut_probs)
            cut_positions = np.sort(cut_positions)

            # Step 2: add region boundaries
            all_cuts = np.concatenate(([0], cut_positions, [region_length]))

            # Step 3: build fragments
            for i in range(len(all_cuts) - 1):
                frag_start = region_start + all_cuts[i]
                frag_len = all_cuts[i+1] - all_cuts[i]
                if frag_len >= min_size:
                    starts.append(frag_start)
                    lens.append(frag_len)

            # Step 4: sample Nimm fragments
            if len(lens) >= Nimm:
                idx = np.random.choice(len(lens), Nimm, replace=False)
            else:
                idx = np.random.choice(len(lens), Nimm, replace=True)
            lens = np.array(lens)[idx]
            starts = np.array(starts)[idx]

        elif mode == 'necrosis':
            # Similar to your existing necrosis code
            nuc_slice = np.asarray(cut_prob, dtype=float)
            n_chunks = np.random.randint(3, 6)
            cut_positions = np.sort(np.random.choice(np.arange(1, region_length-1), size=n_chunks-1, replace=False))
            all_cuts = np.concatenate(([0], cut_positions, [region_length]))
            for i in range(len(all_cuts) - 1):
                frag_start = region_start + all_cuts[i]
                frag_len = all_cuts[i+1] - all_cuts[i]
                if frag_len > 0:
                    starts.append(frag_start)
                    lens.append(frag_len)
            if len(lens) >= Nimm:
                idx = np.random.choice(len(lens), Nimm, replace=False)
            else:
                idx = np.random.choice(len(lens), Nimm, replace=True)
            lens = np.array(lens)[idx]
            starts = np.array(starts)[idx]

        else:
            raise ValueError("Mode must be 'apoptosis' or 'necrosis'")

        labs = [time] * len(lens)
        origins_tag = [ori_idx] * len(lens)

        return Frag_List(Frag_lens=lens, Frag_labs=labs, Frag_starts=starts, Frag_origins=origins_tag)


    def FragExIm(self, frag_speed, N_split, genome_seq, origins, kernels, kernel_weights,
                 alpha_f, gamma_mean, Nimm, imm_rate, ex_rate, region_start, region_end, Initial_Time,
                 B_ex=200, alpha_e=0, norm_imm=False, exp_imm=False, mu_i=0, low_threshold=5):
        """
        FragExIm picks a fragmentation / exit / immigration by sampling the
        next event time, then proceeds to apply frag/imm/exit process to the
        list of fragments. lin_ex = True if we assume linearity for exit rate.

        `origins` is a list of dicts (one per origin region), each with
        "access", "cut_prob", and "weight" entries -- fragmentation looks up
        a fragment's own origin via Frag_origins, while each immigration
        event first draws a fresh origin region (proportional to
        origins[k]["weight"]) for the incoming fragment(s).
        """
        event_times = np.asarray([
            self.frag_time(frag_speed, alpha_f, gamma_mean, origins, region_start),
            self.exit_power_par(B_ex, alpha_e, ex_rate)[0],
            self.imm_time(imm_rate)
        ])

        next_event = np.where(event_times == np.amin(event_times))[0]
        if next_event[0] == 0:
            Event = "fragmentation"
            self.split_kernel(N_split,
                              genome_seq=genome_seq,
                              origins=origins,
                              region_start=region_start,
                              kernels=kernels,
                              kernel_weights=kernel_weights,
                              alpha_f=alpha_f,
                              gamma_mean=gamma_mean,
                              low_threshold=low_threshold)

        elif next_event[0] == 1:
            Event = "exit"
            self.exit_power(B_ex, alpha_e, ex_rate)
        else:
            Event = "immigration"

            # choose which origin region this immigration event draws from,
            # proportional to each origin's weight
            origin_weights = np.array([o["weight"] for o in origins], dtype=float)
            origin_weights = origin_weights / origin_weights.sum()
            ori_idx = np.random.choice(len(origins), p=origin_weights)
            origin = origins[ori_idx]

            new_Frags = self.sample_immigration_fragments(
                Nimm,
                ori_idx,
                genome_seq=genome_seq,
                cut_prob=origin["cut_prob"],
                region_start=region_start,
                region_end=region_end,
                time=(Initial_Time + np.amin(event_times)),
                dffb_kernel=get_kernel_by_name(kernels, "DFFB"),
                mode='apoptosis'
            )
            self.imm(new_Frags)

        return Event, np.amin(event_times)


    # ── Fragment statistics ───────────────────────────────────────────────────
    # cum_dist, density, and mean remain on Frag_List for convenience.
    # For bulk analysis use FragmentStats(frag_list) which sorts once.

    def mean(self):
        return np.mean(self.Frag_lens)

    def cum_dist(self, N_Group, lim_max, count=False):
        "cum_dist gives the empirical cumulative distribution function of fragment lengths given a list of fragments with N_Group data points, if count=True, cumulative count is given instead"
        N_tiles=np.linspace(0,lim_max,N_Group+1)
        cum_count = np.searchsorted(np.sort(self.Frag_lens), N_tiles, side='right')
        cum_dist=cum_count/cum_count[-1]
        if count:
            output = cum_count
        else:
            output = cum_dist
        return  output

    def density(self, N_Group,lim_max, count=False):
        "density gives the empirical density of a sample, if count=True, empirical mass function is given instead"
        return np.diff(self.cum_dist(N_Group,lim_max,count)) #To calculate density, we divide count over length of bin x_max / N_Group

class FragmentStats:
    """
    Standalone statistics helper for a Frag_List snapshot.

    Separates descriptive statistics (cumulative distribution, density, mean)
    from the simulation mechanics in Frag_List, following the single-
    responsibility principle.

    Usage
    -----
    stats = FragmentStats(frag_list)
    cum   = stats.cum_dist(N_Group, lim_max, count=True)
    dens  = stats.density(N_Group, lim_max, count=True)
    # Both calls share one sort — no redundant computation.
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
    "Returns the best fit power law decay line for the decreasing tail of an observed density function"
    x_axis = np.linspace(0,lim_max,len(density)+1)
    #print(x_axis)
    ex_index = int(round(len(density)*B_ex/lim_max)) #index of where exit boundary should be
    tail_density = density[ex_index: ]
    print(len(density), ex_index, tail_density)
    tail_x_axis = x_axis[ex_index: -1 ]
    #print(f'density: {density}')
    #print(f"x_axis: {x_axis}")
    #print(f"ex_index: {ex_index}")
    #print(f"tail density: {tail_density}")
    #print(f"tail_x_axis: {tail_x_axis}")
    tail_density[tail_density <= 0.001] = 0.001
    tail_x_axis[tail_x_axis <= 0.01] = 0.001
    log_den = np.log(tail_density)
    log_x_axis = np.log(tail_x_axis)
    if peak:
        log_den_trans = log_den - log_den[0]  #shifting the density point at B_ex to origin
        log_x_axis_trans = log_x_axis - log_x_axis[0] #shifting the point to origin
        lm = LinearRegression(fit_intercept = False) #apply a linear model with no intercept fit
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
    beta, c = np.polyfit(tail_x,tail_den,1)
    return tail_x, tail_den, beta, c

# ── Stationary distribution simulator ────────────────────────────────────────
# Runs the FragExIm Markov chain until the KS distance between the current
# fragment-length distribution and its running mean falls below KS_threshold.

def _plot_stationary_dashboard(fig, ax, display_handle, T, Time_scale, Time_steps,
                                new_dens, mean_dens, Dist_mean_list,
                                block_fragmentation, block_immigration, block_exit,
                                block_runtime, block_fragment_count,
                                block_creation_rate, block_exit_rate, block_net_rate,
                                lim_max, N_Group, xlim_max, weighted,
                                w_mean_dens=None, w_Dist_mean_list=None):
    """Render the 4x2 live diagnostics dashboard for one simulation block (run_to_stationarity, diagnostics=True)."""
    for a in ax.flat:
        a.clear()

    steps = np.arange(1, Time_steps + 1)

    # Fragment length distribution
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

    # KS distance to running mean
    ax[0, 1].plot(np.linspace(Time_scale, Time_scale * len(Dist_mean_list), len(Dist_mean_list)),
                  Dist_mean_list, label='KS Distance')
    if weighted:
        ax[0, 1].plot(np.linspace(Time_scale, Time_scale * len(w_Dist_mean_list), len(w_Dist_mean_list)),
                      w_Dist_mean_list, label='Weighted KS')
    ax[0, 1].set_ylim(0, 0.75)
    ax[0, 1].set_title('KS Distance to Running Mean')
    ax[0, 1].legend()

    # Events per block
    ax[1, 0].plot(steps, block_fragmentation, marker='o', label='Fragmentation')
    ax[1, 0].plot(steps, block_immigration, marker='o', label='Immigration')
    ax[1, 0].plot(steps, block_exit, marker='o', label='Exit')
    ax[1, 0].set_title('Events Per Block')
    ax[1, 0].set_xlabel('Block')
    ax[1, 0].set_ylabel('Event Count')
    ax[1, 0].legend()

    # Cumulative events
    ax[1, 1].plot(steps, np.cumsum(block_fragmentation), label='Fragmentation')
    ax[1, 1].plot(steps, np.cumsum(block_immigration), label='Immigration')
    ax[1, 1].plot(steps, np.cumsum(block_exit), label='Exit')
    ax[1, 1].set_title('Cumulative Events')
    ax[1, 1].set_xlabel('Block')
    ax[1, 1].legend()

    # Real runtime per block
    ax[2, 0].plot(steps, block_runtime, marker='o', color='black')
    ax[2, 0].set_title('Real Runtime Per Block')
    ax[2, 0].set_xlabel('Block')
    ax[2, 0].set_ylabel('Seconds')

    # Fragment count
    ax[2, 1].plot(steps, block_fragment_count, color='purple')
    ax[2, 1].set_title('Fragment Count')
    ax[2, 1].set_xlabel('Block')

    # Creation vs exit rates
    ax[3, 0].plot(steps, block_creation_rate, label='Creation Rate')
    ax[3, 0].plot(steps, block_exit_rate, label='Exit Rate')
    ax[3, 0].axhline(0, linestyle='--', color='black')
    ax[3, 0].set_title('Creation vs Exit Rates')
    ax[3, 0].set_xlabel('Block')
    ax[3, 0].legend()

    # Stationary regulation landscape
    ax[3, 1].scatter(block_fragment_count, block_net_rate, c=steps, cmap='viridis', s=60)
    ax[3, 1].axhline(0, linestyle='--', color='red')
    ax[3, 1].set_xlabel('Fragment Number')
    ax[3, 1].set_ylabel('Net Growth Rate')
    ax[3, 1].set_title('Stationary Stability Landscape')

    plt.tight_layout()
    display_handle.update(fig)


def _plot_event_summary(event_log, event_counts, station_dens, lim_max, xlim_max, N_Group, save_fig, path):
    """Render the compact post-run summary plots (event timeline, event counts, density views) for run_to_stationarity, diagnostics=False."""
    events = ['fragmentation', 'immigration', 'exit']

    # Event timeline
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

    # Event counts
    fig_event_count, ax_event_count = plt.subplots(figsize=(6, 4))
    ax_event_count.bar(events, [event_counts[e] for e in events])
    ax_event_count.set_title('Total Event Counts')
    ax_event_count.set_ylabel('Count')
    if save_fig:
        fig_event_count.savefig(path + '/event_counts.png')
    display(fig_event_count)
    plt.close(fig_event_count)

    # Density views (zoomed + full)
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


def run_to_stationarity(x, frag_speed, N_split, genome_seq, origins, kernels, kernel_weights,
                         alpha_f, gamma_mean, Nimm, imm_rate, ex_rate, region_start, region_end,
                         Time_scale, N_Group, KS_threshold, Step_Max, B_ex, alpha_e=-1.5,
                         weighted=False, plot=False, cfDNA=False, lim_max=4000, xlim_max=600,
                         save_fig=False, norm_imm=False, exp_imm=False, mu_i=0, diagnostics=False,
                         max_events_per_block=3000):
    """
    Run the FragExIm Markov chain until the KS distance between the current
    fragment-length distribution and its running mean falls below
    KS_threshold, or Step_Max time-blocks elapse, then measure stationary
    event rates.

    `origins` is a list of dicts, one per origin region, each holding that
    region's "access" and "cut_prob" tracks plus a relative "weight" used
    to draw which origin each immigration event samples from -- this is
    what allows a single run to mix fragments from multiple genomic origins
    rather than a single fixed region.

    Time_scale: simulated time per block, before the KS distance is updated.
        Fixed for the whole run -- no adaptive retargeting.
    N_Group: number of length bins used for the empirical distribution.
    KS_threshold: convergence threshold for the KS distance.
    weighted: use a time-weighted running mean for faster convergence.
    max_events_per_block: hard cap on FragExIm events within a single block,
        independent of Time_scale. Without this, a block with extreme rate
        parameters (e.g. very high imm_rate/ex_rate/frag_speed) can require
        millions of events to accumulate Time_scale worth of simulated time,
        each event doing an O(n) array append/delete -- this is what causes
        "gets stuck for hours" on bad parameter draws. Default 20000.
    plot: show live plots while the simulation runs.
    diagnostics: if True, additionally track and return per-block event
        counts/runtimes/rates, show a 4x2 live dashboard instead of the
        compact 3-panel plot, and print an extended stationary-regulation
        analysis at the end. If False (default), only the compact summary
        plots and a plain Phi_F/Phi_I/Phi_E printout are produced.
    cfDNA: reserved for rescaling the x-axis to represent simulated cfDNA
        data; currently unused.

    Returns a dict of summary statistics. When diagnostics=True the dict
    additionally contains the per-block arrays (see RETURN section below).

    This function replaces the previous stationary2() and
    stationary_runtime_analysis(), which duplicated this entire convergence
    loop with only the diagnostics/plotting differing. Both names remain
    available as thin aliases for backward compatibility.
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
                    frag_speed, N_split, genome_seq, origins,
                    kernels, kernel_weights, alpha_f, gamma_mean,
                    Nimm, imm_rate, ex_rate, region_start, region_end, T,
                    B_ex, alpha_e, norm_imm=norm_imm, exp_imm=exp_imm, mu_i=mu_i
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
    # Run a further Time_scale worth of events at the (assumed) stationary
    # state to directly measure per-event-type rates Phi_F / Phi_I / Phi_E.

    stationary_event_counts = {'fragmentation': 0, 'immigration': 0, 'exit': 0}
    stationary_time = 0.0
    stationary_event_count = 0

    while stationary_time < effective_time_scale and stationary_event_count < max_events_per_block:
        Event, Event_time = x.FragExIm(
            frag_speed, N_split, genome_seq, origins,
            kernels, kernel_weights, alpha_f, gamma_mean,
            Nimm, imm_rate, ex_rate, region_start, region_end, T,
            B_ex, alpha_e, norm_imm=norm_imm, exp_imm=exp_imm, mu_i=mu_i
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
        # Extended stationary-regulation analysis: only printed in
        # diagnostics mode, per the block-level reporting this mode provides.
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
# Existing notebooks may call these two names directly; both now delegate to
# the single merged implementation above rather than duplicating it.

def stationary2(*args, **kwargs):
    """Alias for run_to_stationarity(..., diagnostics=False). Kept for backward compatibility."""
    kwargs.setdefault('diagnostics', False)
    return run_to_stationarity(*args, **kwargs)


def stationary_runtime_analysis(*args, **kwargs):
    """Alias for run_to_stationarity(..., diagnostics=True). Kept for backward compatibility."""
    kwargs.setdefault('diagnostics', True)
    return run_to_stationarity(*args, **kwargs)


# ── Multi-seed batch runner ───────────────────────────────────────────────
# Runs run_to_stationarity for a list of RNG seeds against the same
# parameters/origins, returning both the per-seed results and a stacked
# matrix of stationary densities for downstream comparison.

class SimulationRunner:
    def __init__(self, stationary_func=run_to_stationarity):
        """
        stationary_func: function handle (defaults to run_to_stationarity).
        """
        self.stationary_func = stationary_func

    def run(
        self,
        seeds,
        x_init,
        *,
        frag_speed,
        N_split,
        genome_seq,
        origins,
        kernels,
        kernel_weights,
        alpha_f,
        gamma_mean,
        Nimm,
        imm_rate,
        ex_rate,
        region_start,
        region_end,
        Time_scale,
        N_Group,
        KS_threshold,
        Step_Max,
        B_ex,
        alpha_e,
        weighted=True,
        norm_imm=False,
        exp_imm=False,
        mu_i=0,
        lim_max=4000,
        xlim_max=600,
    ):
        """
        Runs stationary simulations for a list of seeds, deep-copying the
        initial Frag_List for each so runs don't share mutable state.

        Returns: {"dens_mat": np.ndarray, "results": list of per-seed dicts}
        """
        results = []
        dens_mat = []

        for seed in seeds:
            np.random.seed(seed)
            x = deepcopy(x_init)

            out = self.stationary_func(
                x,
                frag_speed,
                N_split,
                genome_seq,
                origins,
                kernels,
                kernel_weights,
                alpha_f,
                gamma_mean,
                Nimm,
                imm_rate,
                ex_rate,
                region_start,
                region_end,
                Time_scale,
                N_Group,
                KS_threshold,
                Step_Max,
                B_ex,
                alpha_e=alpha_e,
                weighted=weighted,
                plot=False,
                cfDNA=False,
                lim_max=lim_max,
                xlim_max=xlim_max,
                save_fig=False,
                norm_imm=norm_imm,
                exp_imm=exp_imm,
                mu_i=mu_i,
            )

            dens_mat.append(out["stationary_dens"])
            results.append(out)

        dens_mat = np.asarray(dens_mat)

        return {
            "dens_mat": dens_mat,
            "results": results,
        }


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

    # check if params already exist
    for name, saved in registry.items():
        if saved == params:
            return name

    # create new param name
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
