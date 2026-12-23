#!/usr/bin/env python3
"""
cfDNA fragmentomics feature library + Snyder et al. (Cell 2016) L-WPS / S-WPS
calculation, local & aggregate WPS adjustment, and nucleosome peak calling.

Design notes
------------
- Unified WPS, Adjustment & Peak Calling (`wps_parquet_core` + `wps_analysis_helpers` + `callPeaks.py`):
    * `wps_region` / `coverage_region` / `calculate_wps` / `calculate_coverage`:
      O(#fragments + #positions) exact difference-array Windowed Protection Score
      and read coverage faithful to Snyder et al. (Cell 2016). `calculate_wps`
      defaults to L-WPS (`mode="L"`, 120-180 bp fragments, exact k=120 bp window
      `[pos - 60, pos + 59]`), converts 0-based half-open `[frag_start, frag_end)`
      and 0/1-based inclusive coordinates via `coordinates()`, and averages across
      replicates when a `rep` column is present (matching `load_profiles`).
    * Per-region local WPS adjustment (`snyder_adjust_wps`, `rolling_median`):
      1,000-bp boundary-clamped running median baseline subtraction on raw L-WPS
      plus Kircher's reflection-padded 21-bp 2nd-order Savitzky-Golay filter.
    * Multi-region / expression-stratum aggregate WPS adjustment (`adjust_aggregate`,
      `raw_aggregate`, `raw_summary`, `summary`): flank-baseline normalization
      followed by 200-bp centered boxcar mean subtraction (for L-WPS).
    * Nucleosome peak calling (`call_wps_regions`, `call_peaks_from_adjusted`,
      `call_peaks_region`, `call_peaks_profiles`, `call_peaks_aggregate_curve`,
      `call_peaks_wig_stream`): exact Kircher/Snyder `callPeaks.py` segmentation
      into contiguous >0 runs (bridging <=4 non-positive bases, `max_gap=5`),
      above-median contiguous core sub-window extraction for 50-150 bp regions,
      median-based multi-peak splitting for 150-450 bp regions, and `vari_cutoff=5.0`.
- Six fragmentomics feature categories (`extract_locus_features`, `feature_distance`):
    1. Fragment length distribution       (len_*: mean, median, mode, FSR, entropy)
    2. End-motif sequence composition     (motif_*: MDS, Poisson preferred-end frac)
    3a. Nucleosomal pattern -- WPS + FFT  (nucw_ndr; fft_dominant_period)
    3b. Nucleosomal pattern -- non-WPS    (nucn_autocorr_nrl)
    4. Fragmentation entropy              (ent_*: PFE [0,1], local, length, coverage)
    5. Spatial coverage dispersion        (disp_*: EDI, coverage SD, FDI, length CV/index)
    One important scalar per nucleosomal family; `dyad_positioning_entropy`,
    `ndr_score_from_coverage`, and `calculate_nfs` remain standalone utilities.
"""

from __future__ import annotations

import argparse
import gzip
from itertools import product
import math
from pathlib import Path
import sys
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import periodogram, savgol_filter
from scipy.stats import entropy as _scipy_entropy, gamma as _scipy_gamma, pearsonr, poisson as _scipy_poisson


# ============================================================================
# Constants & Presets
# ============================================================================

WINDOW_SIZE = 120
END_MOTIF_K = 4
MIN_FRAGMENTS = 100
COMPLEMENT = str.maketrans("ACGTN", "TGCAN")

def revcomp(seq):
    return seq.translate(COMPLEMENT)[::-1]


def _is_missing(v) -> bool:
    if v is None:
        return True
    try:
        return bool(np.isnan(v))
    except (TypeError, ValueError):
        return False


def bounded_diff(a, b, eps=1e-6):
    """Symmetric percent difference, bounded to [0, 1].

    Missing-value handling (masks optional metrics such as EPIC-seq PFE
    when neither side could compute them):
      * both missing (NaN/None) -> 0.0 (identical: no evidence of difference)
      * exactly one missing -> 1.0 (worst case, so a failed metric never
        scores well against a computed one)

    Near-zero tolerance for signed metrics: when both |a| and |b| are
    <= 0.05 (e.g. small opposite-sign autocorrelation strengths), the
    symmetric percent difference would jump to 1.0 even though both are
    effectively zero. In that regime return the absolute difference
    (<= 0.1) instead, so near-zero values compare as similar.
    """
    a_missing = _is_missing(a)
    b_missing = _is_missing(b)
    if a_missing and b_missing:
        return 0.0
    if a_missing or b_missing:
        return 1.0
    a = float(a)
    b = float(b)
    if abs(a) <= 0.05 and abs(b) <= 0.05:
        return float(abs(a - b))
    return abs(a - b) / (abs(a) + abs(b) + eps)


def _entropy01(probs):
    """Shannon entropy normalized by log(K_total) -> [0, 1].

    1 = maximally even/flat across ALL K_total bins (including empty ones).
    The denominator is log2(K_total) -- the total number of bins -- not
    log2(non-empty bins). Dividing by the non-empty count would score
    e.g. 2 equal non-empty bins out of 400 as 1.0 (maximally flat),
    which is wrong: the correct score is log2(2)/log2(400) ~= 0.12.
    """
    probs = np.asarray(probs, dtype=float)
    k_total = len(probs)
    if k_total <= 1:
        return 0.0
    total = probs.sum()
    if total <= 0:
        return np.nan
    probs_norm = probs / total
    positive = probs_norm[probs_norm > 0]
    if len(positive) <= 1:
        return 0.0
    ent = -float(np.sum(positive * np.log2(positive)))
    return float(ent / np.log2(k_total))


def _downsample(x, n_bins=300):
    """Block-average x down to n_bins points. WPS traces are ~region-length
    long (thousands of points); DTW cost scales with sequence length x band
    radius, and the nucleosome-periodicity shape we care about is a
    low-frequency pattern that survives downsampling fine -- this keeps
    derivative_dtw_distance fast (milliseconds) without a compiled DTW
    dependency."""
    x = np.asarray(x, dtype=float)
    if len(x) <= n_bins:
        return x
    edges = np.linspace(0, len(x), n_bins + 1).astype(int)
    return np.array([
        x[edges[i]:edges[i + 1]].mean() if edges[i + 1] > edges[i] else x[edges[i]]
        for i in range(n_bins)
    ])


def _keogh_derivative(x):
    """Keogh & Pazzani (2001) derivative estimate: average of the slope to
    the previous point and the slope of the line through the neighbors.
    Comparing derivatives (rather than raw values) under DTW is the
    standard fix for DTW's tendency to warp flat regions onto sharp
    features -- it aligns shape/slope, not just magnitude."""
    x = np.asarray(x, dtype=float)
    d = np.zeros_like(x)
    if len(x) > 2:
        d[1:-1] = ((x[1:-1] - x[:-2]) + (x[2:] - x[:-2]) / 2.0) / 2.0
        d[0], d[-1] = d[1], d[-2]
    return d


def dtw_distance(a, b, band_radius=40):
    """Sakoe-Chiba-banded DTW alignment cost between two 1D sequences.
    Banding keeps this O(n x band_radius) instead of O(n x m)."""
    n, m = len(a), len(b)
    band_radius = max(band_radius, abs(n - m))
    prev = np.full(m + 1, np.inf)
    prev[0] = 0.0
    for i in range(1, n + 1):
        curr = np.full(m + 1, np.inf)
        j_lo, j_hi = max(1, i - band_radius), min(m, i + band_radius)
        for j in range(j_lo, j_hi + 1):
            cost = abs(a[i - 1] - b[j - 1])
            curr[j] = cost + min(prev[j], curr[j - 1], prev[j - 1])
        prev = curr
    return float(prev[m])


def derivative_dtw_distance(x_real, x_sim, n_bins=300, band_radius=40):
    """Bounded [0,1] shape-distance between two WPS traces via DTW on their
    derivatives (not raw values), downsampled for speed."""
    r = _keogh_derivative(_downsample(x_real, n_bins))
    s = _keogh_derivative(_downsample(x_sim, n_bins))
    raw = dtw_distance(r, s, band_radius=band_radius)
    scale = np.sum(np.abs(r)) + np.sum(np.abs(s)) + 1e-9
    return float(np.clip(raw / scale, 0.0, 1.0))

# ======================================================================
# Constants & Presets
# ======================================================================

STRATA: tuple[str, ...] = ("high", "mid_high", "mid_low", "low")
COLORS: dict[str, str] = {
    "high": "#c43b39",
    "mid_high": "#ef7e4a",
    "mid_low": "#61afe7",
    "low": "#2878a5",
}

# Snyder et al. presets: (fragment length range, window size k)
PRESETS: dict[str, dict[str, int]] = {
    "S": {"min_len": 35, "max_len": 80, "k": 16},     # short fraction, S-WPS
    "L": {"min_len": 120, "max_len": 180, "k": 120},  # long fraction,  L-WPS
}
MODES: dict[str, tuple[int, int, int]] = {
    "L": (120, 180, 120),
    "S": (35, 80, 16),
}

# Peak-calling width presets by WPS mode (L-WPS matches callPeaks.py: 50-150 bp)
PEAK_PRESETS: dict[str, dict[str, float | int]] = {
    "L": {"min_len": 50, "max_len": 150, "window_size": 1000, "vari_cutoff": 5.0},
    "S": {"min_len": 15, "max_len": 45, "window_size": 1000, "vari_cutoff": 5.0},
}

SNYDER_CHROM_NAMES: frozenset[str] = frozenset(
    [*(str(i) for i in range(1, 23)), "X", "Y"]
)

EMPTY = np.empty(0, dtype=np.int64)


def _open_out(path: str | Path):
    """Open plain text or gzip output based on `.gz` suffix."""
    p = str(path)
    return gzip.open(p, "wt") if p.endswith(".gz") else open(p, "w")


# ======================================================================
# 1. Core WPS & Coverage Calculation (Snyder et al.)
# ======================================================================

def _add_intervals(
    diff: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    rstart: int,
    rend: int,
    weight: int = 1,
) -> None:
    """Difference-array update: add `weight` to every position in [a..b]
    (inclusive), clipped to [rstart, rend]."""
    keep = (a <= b) & (b >= rstart) & (a <= rend)
    if not keep.any():
        return
    ac = np.clip(a[keep], rstart, rend) - rstart
    bc = np.clip(b[keep], rstart, rend) - rstart
    np.add.at(diff, ac, weight)
    np.add.at(diff, bc + 1, -weight)


def wps_region(
    starts: np.ndarray,
    ends: np.ndarray,
    rstart: int,
    rend: int,
    k: int,
) -> np.ndarray:
    """Compute Snyder WPS at every position `rstart..rend` (inclusive).

    Window of size `k` centered at `pos`: `[pos - h, pos + h - 1]`, `h = k // 2`.
    WPS(pos) = #{molecules spanning the window}
             - #{molecules with an endpoint inside the window}.
    """
    h = k // 2
    n = rend - rstart + 1
    span = np.zeros(n + 2, dtype=np.int64)
    ep = np.zeros(n + 2, dtype=np.int64)

    _add_intervals(span, starts + h, ends - h + 1, rstart, rend)
    _add_intervals(ep, starts - h + 1, starts + h, rstart, rend)
    _add_intervals(ep, ends - h + 1, ends + h, rstart, rend)
    _add_intervals(ep, ends - h + 1, starts + h, rstart, rend, weight=-1)

    return np.cumsum(span)[:n] - np.cumsum(ep)[:n]


def coverage_region(
    starts: np.ndarray,
    ends: np.ndarray,
    rstart: int,
    rend: int,
) -> np.ndarray:
    """Per-base fragment coverage (endpoints inclusive), Snyder definition."""
    n = rend - rstart + 1
    d = np.zeros(n + 2, dtype=np.int64)
    _add_intervals(d, starts, ends, rstart, rend)
    return np.cumsum(d)[:n]


def wps_region_naive(
    starts: np.ndarray,
    ends: np.ndarray,
    rstart: int,
    rend: int,
    k: int,
) -> np.ndarray:
    """Literal transcription of Snyder WPS definition (slow reference for testing)."""
    h = k // 2
    out = np.empty(rend - rstart + 1, dtype=np.int64)
    for i, pos in enumerate(range(rstart, rend + 1)):
        ws, we = pos - h, pos + h - 1
        spanning = np.count_nonzero((starts <= ws) & (ends >= we))
        endpoints = np.count_nonzero(
            ((starts >= ws) & (starts <= we)) | ((ends >= ws) & (ends <= we))
        )
        out[i] = spanning - endpoints
    return out


def read_bed_regions(bed_file: str | Path) -> list[tuple[str, int, int]]:
    """Read 3-column 0-based half-open BED regions `(chrom, start, end)`."""
    regions = []
    with open(bed_file) as f:
        for line in f:
            if not line.strip() or line.startswith(("#", "track", "browser")):
                continue
            fl = line.rstrip("\n").split("\t")
            regions.append((fl[0], int(fl[1]), int(fl[2])))
    return regions


def read_fragments(
    frag_file: str | Path,
    min_len: int,
    max_len: int,
    min_gc: float | None = None,
    max_gc: float | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Read tab-delimited fragment file (1-based inclusive) into sorted arrays."""
    per: dict[str, tuple[list[int], list[int]]] = {}
    n_total = n_kept = 0
    with open(frag_file) as f:
        for line in f:
            if not line.strip() or line.startswith(("#", "chrom")):
                continue
            fl = line.rstrip("\n").split("\t")
            if len(fl) < 3:
                raise ValueError(f"Unexpected fragment line: {line!r}")
            chrom, s, e = fl[0], int(fl[1]), int(fl[2])
            n_total += 1

            gc = None
            if len(fl) >= 4 and fl[3] not in ("+", "-", "."):
                try:
                    gc = float(fl[3])
                except ValueError:
                    pass

            length = e - s + 1
            if not (min_len <= length <= max_len):
                continue
            if gc is not None:
                if min_gc is not None and gc < min_gc:
                    continue
                if max_gc is not None and gc > max_gc:
                    continue

            ss, ee = per.setdefault(chrom, ([], []))
            ss.append(s)
            ee.append(e)
            n_kept += 1

    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for chrom, (ss, ee) in per.items():
        s_arr = np.asarray(ss, dtype=np.int64)
        e_arr = np.asarray(ee, dtype=np.int64)
        order = np.argsort(s_arr, kind="stable")
        out[chrom] = (s_arr[order], e_arr[order])

    gc_note = " , GC-filtered" if (min_gc is not None or max_gc is not None) else ""
    print(f"fragments: kept {n_kept} of {n_total} ({min_len}-{max_len} bp{gc_note})")
    return out


def region_fragments(
    frag_index: dict[str, tuple[np.ndarray, np.ndarray]],
    chrom: str,
    rstart: int,
    rend: int,
    max_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fetch fragments overlapping `[rstart, rend]` via binary search."""
    if chrom not in frag_index:
        return EMPTY, EMPTY
    ss, ee = frag_index[chrom]
    lo = np.searchsorted(ss, rstart - max_len)
    hi = np.searchsorted(ss, rend, side="right")
    s, e = ss[lo:hi], ee[lo:hi]
    keep = e >= rstart
    return s[keep], e[keep]


# ======================================================================
# 2. Strand-Aware Parquet Loading & Aggregate WPS Adjustment
# ======================================================================

def running(x: np.ndarray, window: int) -> np.ndarray:
    """Centered boxcar running mean (truncated windows at edges)."""
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1:
        raise ValueError("running expects a one-dimensional profile")
    return pd.Series(arr).rolling(window, center=True, min_periods=1).mean().to_numpy()


def read_regions(path: str | Path, half_width: int) -> pd.DataFrame:
    """Read and validate expression-stratified TSS region TSV."""
    df = pd.read_csv(path, sep="\t", dtype={"region_uid": str, "chrom": str})
    required = {"region_uid", "chrom", "start", "end", "tss", "strand", "expr_stratum"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing region columns: {sorted(missing)}")
    if df.empty or df[sorted(required)].isna().any().any():
        raise ValueError("Empty region file or missing required value")
    for col in ("start", "end", "tss"):
        v = pd.to_numeric(df[col], errors="raise")
        if not np.isfinite(v).all() or not (v == np.floor(v)).all():
            raise ValueError(f"{col} must contain finite integer coordinates")
        df[col] = v.astype(np.int64)
    if df.region_uid.duplicated().any() or df.duplicated(["chrom", "start", "end"]).any():
        raise ValueError("Regions must be uniquely identified by uid and interval")
    expected = df.chrom + "_" + df.start.astype(str) + "_" + df.end.astype(str)
    if not (df.region_uid == expected).all():
        raise ValueError("region_uid must equal chrom_start_end")
    if not (df.end - df.start == 2 * half_width).all():
        raise ValueError("Unexpected BED region width")
    if not (df.tss == df.start + half_width).all():
        raise ValueError("tss must be the midpoint in the same 0-based coordinate system as the BED")
    if not df.strand.isin(["+", "-"]).all():
        raise ValueError("strand must be + or -")
    if set(df.expr_stratum) != set(STRATA):
        raise ValueError(f"Expected strata {STRATA}")
    return df


def coordinates(
    df: pd.DataFrame,
    inclusive_origin: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Validate and convert Parquet fragment coordinates to 0-based inclusive."""
    a = df[["frag_start", "frag_end", "frag_len"]].to_numpy(dtype=float)
    if not np.isfinite(a).all() or not (a == np.floor(a)).all():
        raise ValueError("Fragment coordinates and lengths must be finite integers")
    s, e, length = a.astype(np.int64).T
    if (length <= 0).any():
        raise ValueError("Non-positive fragment length")
    if np.array_equal(length, e - s):
        return s, e - 1, length, "0-based half-open (verify writer)"
    if np.array_equal(length, e - s + 1):
        if inclusive_origin not in (0, 1):
            raise ValueError("Inclusive fragment coordinates: explicitly set INCLUSIVE_ORIGIN to 0 or 1")
        return (
            s - inclusive_origin,
            e - inclusive_origin,
            length,
            f"{inclusive_origin}-based inclusive",
        )
    raise ValueError("frag_len disagrees with coordinate convention, or conventions are mixed")


def load_profiles(
    root: str | Path,
    regions: pd.DataFrame,
    half_width: int,
    inclusive_origin: int | None = None,
    orientation: str = "genomic",
    flank: int = 500,
) -> tuple[dict, pd.DataFrame]:
    """Load per-region raw WPS and flank-normalized coverage from Parquet files.

    Stores both TSS-oriented `wps` (minus-strand reversed when `orientation == 'genomic'`)
    and genomic-oriented `wps_genomic` + region `meta` so per-region peak calling
    can report exact genomic BED8 coordinates as well as TSS-relative coordinates.
    """
    root = Path(root)
    if orientation not in ("genomic", "transcriptional"):
        raise ValueError("orientation must be genomic or transcriptional")
    manifest_path = root / "manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)
    manifest = pd.read_csv(manifest_path, dtype={"region_uid": str})
    if not {"region_uid", "rep"}.issubset(manifest.columns):
        raise ValueError("manifest.csv needs region_uid and rep columns")
    if manifest[["region_uid", "rep"]].isna().any().any():
        raise ValueError("Missing manifest uid/rep")
    expected_reps = manifest.groupby("region_uid")["rep"].agg(set).to_dict()

    profiles: dict = {
        m: {
            g: {"wps": [], "wps_genomic": [], "cov": [], "uids": [], "meta": []}
            for g in STRATA
        }
        for m in MODES
    }
    audit: list[dict] = []

    for row in regions.itertuples(index=False):
        path = root / "fragments" / f"{row.region_uid}.parquet"
        if not path.exists():
            raise FileNotFoundError(path)
        df = pd.read_parquet(path, columns=["rep", "frag_start", "frag_end", "frag_len"])
        if df.empty or df.rep.isna().any():
            raise ValueError(f"Empty parquet or missing rep: {path}")
        observed = set(df.rep)
        expected = expected_reps.get(row.region_uid)
        if not expected or expected != observed:
            raise ValueError(
                f"{row.region_uid}: manifest/parquet reps differ; handle empty or missing reps explicitly"
            )
        s, e, lengths, convention = coordinates(df, inclusive_origin)
        start, end, tss = int(row.start), int(row.end), int(row.tss)
        if not ((s <= end) & (e >= start)).any():
            raise ValueError(f"{row.region_uid}: no fragments overlap region; check genomic coordinates")
        reps = df.rep.to_numpy()
        reverse = orientation == "genomic" and row.strand == "-"

        for mode, (lo, hi, k) in MODES.items():
            wsum = np.zeros(end - start + 1, dtype=float)
            csum = np.zeros_like(wsum)
            nselected = 0
            for rep in df.rep.unique():
                take = (reps == rep) & (lengths >= lo) & (lengths <= hi)
                nselected += int(take.sum())
                wsum += wps_region(s[take], e[take], start, end, k)
                csum += coverage_region(s[take], e[take], start, end)
            w_genomic = wsum / len(observed)
            c_genomic = csum / len(observed)
            w = w_genomic[::-1].copy() if reverse else w_genomic.copy()
            c = c_genomic[::-1].copy() if reverse else c_genomic.copy()

            fl = np.r_[c[:flank], c[-flank:]].mean()
            cnorm = c / fl if fl > 0 else np.full_like(c, np.nan)

            d = profiles[mode][row.expr_stratum]
            d["wps"].append(w)
            d["wps_genomic"].append(w_genomic)
            d["cov"].append(cnorm)
            d["uids"].append(row.region_uid)
            d["meta"].append(
                {
                    "region_uid": row.region_uid,
                    "chrom": str(row.chrom),
                    "start": start,
                    "end": end,
                    "tss": tss,
                    "strand": str(row.strand),
                    "expr_stratum": str(row.expr_stratum),
                    "reversed": bool(reverse),
                    "n_reps": len(observed),
                }
            )
            audit.append(
                {
                    "group": row.expr_stratum,
                    "region_uid": row.region_uid,
                    "strand": row.strand,
                    "reversed": reverse,
                    "mode": mode,
                    "n_reps": len(observed),
                    "n_selected": nselected,
                    "coverage_valid": bool(fl > 0),
                    "coordinates": convention,
                }
            )

    for m in MODES:
        for g in STRATA:
            d = profiles[m][g]
            d["wps"] = np.stack(d["wps"])
            d["wps_genomic"] = np.stack(d["wps_genomic"])
            d["cov"] = np.stack(d["cov"])

    return profiles, pd.DataFrame(audit)


def raw_aggregate(curves: np.ndarray, flank: int = 500) -> tuple[np.ndarray, float]:
    """Compute unadjusted aggregate mean WPS and its outer-flank mean."""
    mean = np.asarray(curves, dtype=float).mean(axis=0)
    baseline = float(np.r_[mean[:flank], mean[-flank:]].mean())
    return mean, baseline


def raw_summary(
    data: dict,
    control: dict | None,
    flank: int = 500,
    n_boot: int = 200,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, float, float | None]:
    """Compute unadjusted aggregate raw WPS (and paired-region 95% bootstrap CI)."""
    if control is not None and data["uids"] != control["uids"]:
        raise ValueError("Data and control must have identical ordered region UIDs")
    d = data["wps"]
    c = None if control is None else control["wps"]
    y, bd = raw_aggregate(d, flank=flank)
    bc = None
    if c is not None:
        yc, bc = raw_aggregate(c, flank=flank)
        y = y - yc
    if n_boot <= 0:
        return y, None, None, bd, bc
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, y.size), dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, len(d), size=len(d))
        out[i] = d[idx].mean(axis=0)
        if c is not None:
            out[i] -= c[idx].mean(axis=0)
    low, high = np.percentile(out, [2.5, 97.5], axis=0)
    return y, low, high, bd, bc


def adjust_aggregate(
    curves: np.ndarray,
    mode: str,
    flank: int,
    min_baseline: float = 1e-8,
) -> tuple[np.ndarray, float]:
    """Normalize an aggregate raw WPS as in the WPS analysis notebook:
    divide aggregate mean WPS by `abs(mean flank WPS)` and subtract a 200-bp
    centered running mean for L-WPS."""
    mean = np.asarray(curves, dtype=float).mean(axis=0)
    baseline = float(np.r_[mean[:flank], mean[-flank:]].mean())
    if not np.isfinite(baseline) or abs(baseline) <= min_baseline:
        raise ValueError(
            f"{mode} WPS flank baseline {baseline:.3g} is too close to zero for division; "
            "inspect raw WPS/coverage or choose a scientifically valid normalization"
        )
    result = mean / abs(baseline)
    if mode == "L":
        result = result - running(result, 200)
    return result, baseline


def summary(
    data: dict,
    control: dict | None,
    mode: str,
    flank: int,
    n_boot: int,
    seed: int,
    min_baseline: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, float, float | None]:
    """Paired-region bootstrap for Adjusted WPS; aggregate normalization is recomputed per draw."""
    if control is not None and data["uids"] != control["uids"]:
        raise ValueError("Data and control must have identical ordered region UIDs")
    d = data["wps"]
    c = None if control is None else control["wps"]
    y, bd = adjust_aggregate(d, mode, flank, min_baseline)
    bc = None
    if c is not None:
        yc, bc = adjust_aggregate(c, mode, flank, min_baseline)
        y = y - yc
    if n_boot <= 0:
        return y, None, None, bd, bc
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, y.size), dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, len(d), size=len(d))
        try:
            out[i] = adjust_aggregate(d[idx], mode, flank, min_baseline)[0]
            if c is not None:
                out[i] -= adjust_aggregate(c[idx], mode, flank, min_baseline)[0]
        except ValueError as exc:
            raise ValueError(f"Unstable bootstrap normalization at draw {i}: {exc}") from exc
    low, high = np.percentile(out, [2.5, 97.5], axis=0)
    return y, low, high, bd, bc


def coverage_mean(mat: np.ndarray) -> tuple[np.ndarray, int]:
    """Average flank-normalized coverage across valid regions."""
    valid = np.isfinite(mat).all(axis=1)
    if not valid.any():
        return np.full(mat.shape[1], np.nan), 0
    return mat[valid].mean(axis=0), int(valid.sum())


# ======================================================================
# 3. Snyder et al. (Cell 2016) Local Adjustment & Peak Calling (`callPeaks.py`)
# ======================================================================

def sgf_weights(window_size: int = 21, order: int = 2) -> np.ndarray:
    """Precompute Savitzky-Golay filter convolution weights (0th derivative).
    Matches `SGF_m` in Martin Kircher's `callPeaks.py` without deprecated `np.mat`."""
    if window_size % 2 != 1 or window_size < 3:
        raise ValueError("sgf_window must be a positive odd integer >= 3")
    if not (0 <= order < window_size):
        raise ValueError("sgf_order must satisfy 0 <= sgf_order < sgf_window")
    half = (window_size - 1) // 2
    b = np.array(
        [[k**i for i in range(order + 1)] for k in range(-half, half + 1)],
        dtype=float,
    )
    return np.linalg.pinv(b)[0][::-1]


def snyder_smooth_series(
    values: Sequence[float] | np.ndarray,
    window_size: int = 21,
    order: int = 2,
) -> np.ndarray:
    """Apply Savitzky-Golay smoothing with exact `callPeaks.py` edge padding."""
    v = np.asarray(values, dtype=float)
    n = v.size
    if n == 0:
        return v.copy()
    m = sgf_weights(window_size, order)
    half = (window_size - 1) // 2
    if n <= half:
        return v.copy()

    out = np.empty(n, dtype=float)
    if n >= window_size:
        out[half : n - half] = np.convolve(v, m, mode="valid")

    # Left boundary (matches ctype=True in callPeaks.py)
    left_end = min(half, n) if n >= window_size else n
    for i in range(left_end):
        h = v[i : min(n, i + half + 1)]
        firstvals = h[0] - np.abs(
            h[1 : min(window_size - len(h) + 1, half + 1)][::-1] - h[0]
        )
        y = np.concatenate((firstvals, h))
        if y.size >= window_size:
            out[i] = np.convolve(m, y[:window_size], mode="valid")[0]
        else:
            out[i] = v[i]

    # Right boundary (matches ctype=False in callPeaks.py)
    if n >= window_size:
        for i in range(n - half, n):
            h = v[max(0, i - half) : i + 1]
            lastvals = h[-1] + np.abs(
                h[-min(window_size - len(h), half) - 1 : -1][::-1] - h[-1]
            )
            y = np.concatenate((h, lastvals))
            out[i] = np.convolve(m, y[-window_size:], mode="valid")[0]

    return out


def snyder_running_median(
    values: Sequence[float] | np.ndarray,
    window_size: int = 1000,
) -> np.ndarray:
    """Compute running median in `window_size` windows with exact `callPeaks.py`
    boundary clamping (first `halfWindow + 1` positions use `values[0:window_size]`,
    last `halfWindow - 1` positions use `values[n - window_size : n]`)."""
    v = np.asarray(values, dtype=float)
    n = v.size
    if n == 0:
        return v.copy()
    w = min(int(window_size), n)
    half = w // 2
    win_meds = pd.Series(v).rolling(w, min_periods=w).median().to_numpy()[w - 1 :]
    j_idx = np.clip(np.arange(n) - half, 0, n - w)
    return win_meds[j_idx]


def snyder_adjust_wps(
    values: Sequence[float] | np.ndarray,
    window_size: int = 1000,
    smoother: bool = True,
    sgf_window: int = 21,
    sgf_order: int = 2,
) -> np.ndarray:
    """Locally adjust WPS to a 1-kb running median of zero and optionally smooth
    with a 21-bp 2nd-order Savitzky-Golay filter, exactly as in Snyder et al.
    (`callPeaks.py`)."""
    v = np.asarray(values, dtype=float)
    sig = snyder_smooth_series(v, sgf_window, sgf_order) if smoother else v.copy()
    med = snyder_running_median(v, window_size)
    return sig - med


def _kircher_quantiles(values: Sequence[float], points: Sequence[float]) -> list[float]:
    """Exact quantile calculation from `callPeaks.py`."""
    helper = sorted(values)
    res: list[float] = []
    lval = len(helper)
    for point in points:
        if round(lval * point) == int(lval * point):
            res.append(float(helper[int(lval * point)]))
        else:
            res.append(
                float(helper[int(round(lval * point))] + helper[int(lval * point)]) * 0.5
            )
    return res


def _kircher_median(values: Sequence[float]) -> float:
    return _kircher_quantiles(values, [0.5])[0]


def _continuous_windows(
    region: Sequence[tuple[int, float]],
) -> list[tuple[float, int, int, float]]:
    """Group contiguous 1-bp-spaced `(pos, val)` pairs into `(sum, start, end, max)`."""
    res: list[tuple[float, int, int, float]] = []
    cstart: int | None = None
    cend: int | None = None
    cmax: float | None = None
    csum = 0.0
    for pos, val in region:
        if cmax is None:
            cstart = cend = pos
            cmax = val
            csum = val
        elif cend + 1 == pos:
            cend = pos
            csum += val
            if cmax < val:
                cmax = val
        else:
            res.append((csum, cstart, cend, cmax))
            cstart = cend = None
            cmax = None
            csum = 0.0
    if cmax is not None and cstart is not None and cend is not None:
        res.append((csum, cstart, cend, cmax))
    return res


def call_peaks_from_adjusted(
    adj_values: Sequence[float] | np.ndarray,
    chrom: str = "1",
    rstart: int = 0,
    region_length: int = 4000,
    min_len: int = 50,
    max_len: int = 150,
    vari_cutoff: float = 5.0,
    max_gap_step: int = 5,
    step: int = 1,
    valid_chroms: set[str] | frozenset[str] | None = SNYDER_CHROM_NAMES,
) -> list[dict]:
    """Call nucleosome protection peaks from a locally adjusted WPS array,
    matching Martin Kircher's `callPeaks.py` (Snyder et al., Cell 2016).

    Parameters
    ----------
    adj_values : 1D array-like
        Locally baseline-adjusted (and optionally smoothed) WPS values at
        positions `rstart..rstart + len(adj_values) - 1` (0-based genomic).
    chrom : str
        Chromosome name (with or without `'chr'` prefix).
    rstart : int
        0-based genomic start coordinate of the region (`fixedStep start = rstart + 1`).
    region_length : int
        Region span used in BED `name` field (`chrom:start-end`), default 4000.
    min_len, max_len : int
        Allowed peak window widths in bp (default 50..150 bp for L-WPS).
    vari_cutoff : float
        Minimum peak maximum (`cval > vari_cutoff`), default 5.0 as in `callPeaks.py`.
    max_gap_step : int
        Maximum step distance (`ipos <= cend + max_gap_step * step`) across non-positive
        positions merged into one candidate above-zero region (default 5, bridging <=4 zeros).
    valid_chroms : set of str or None
        Allowed chromosome names without `'chr'` prefix; pass `None` to allow any chromosome.
    """
    chrom_no_chr = str(chrom)[3:] if str(chrom).startswith("chr") else str(chrom)
    chrom_bed = f"chr{chrom_no_chr}"
    if valid_chroms is not None and chrom_no_chr not in valid_chroms:
        return []

    current_region_start = int(rstart) + 1  # 1-based WIG start
    region_end = current_region_start + int(region_length)
    region_name = f"{chrom_no_chr}:{current_region_start}-{region_end}"

    calls: list[dict] = []

    def _record(score: float, cstart: int, cend: int, cval: float) -> None:
        cmiddle = cstart + round((cend - cstart) * 0.5)
        calls.append(
            {
                "chrom": chrom_bed,
                "chromStart": int(cstart - 1),
                "chromEnd": int(cend),
                "name": region_name,
                "score": int(cval),
                "strand": "+",
                "thickStart": int(cmiddle - 1),
                "thickEnd": int(cmiddle),
                "peak_score": float(cval),
                "peak_sum": float(score),
                "width": int(cend - cstart + 1),
            }
        )

    def _evaluate(start: int | None, end: int | None, vals: list[float]) -> None:
        if start is None or end is None or not vals:
            return
        n_vals = len(vals)
        if min_len <= n_vals <= max_len:
            cmed = _kircher_median(vals)
            above = [(p, v) for p, v in zip(range(start, end + 1), vals) if v >= cmed]
            wins = _continuous_windows(above)
            if wins:
                wins.sort()
                score, cs, ce, cval = wins[-1]
                if cval > vari_cutoff:
                    _record(score, cs, ce, cval)
        elif max_len < n_vals <= 3 * max_len:
            cmed = _kircher_median(vals)
            above = [(p, v) for p, v in zip(range(start, end + 1), vals) if v >= cmed]
            for score, cs, ce, cval in _continuous_windows(above):
                if min_len <= (ce - cs + 1) <= max_len and cval > vari_cutoff:
                    _record(score, cs, ce, cval)

    cstart: int | None = None
    cend: int | None = None
    clist: list[float] = []

    for idx, ivalue in enumerate(np.asarray(adj_values, dtype=float)):
        ipos = current_region_start + idx * step
        if ivalue > 0:
            if cend is not None and ipos <= (cend + max_gap_step * step):
                while cend + step < ipos:
                    cend += step
                    clist.append(0.0)
                clist.append(float(ivalue))
                cend = ipos
            else:
                _evaluate(cstart, cend, clist)
                clist = [float(ivalue)]
                cstart = ipos
                cend = ipos

    _evaluate(cstart, cend, clist)
    return calls


def call_peaks_region(
    raw_wps_genomic: np.ndarray,
    chrom: str,
    rstart: int,
    rend: int,
    tss: int | None = None,
    gene_strand: str = "+",
    orientation: str = "genomic",
    region_uid: str | None = None,
    expr_stratum: str | None = None,
    window_size: int = 1000,
    smoother: bool = True,
    sgf_window: int = 21,
    sgf_order: int = 2,
    min_len: int = 50,
    max_len: int = 150,
    vari_cutoff: float = 5.0,
    max_gap_step: int = 5,
    valid_chroms: set[str] | frozenset[str] | None = SNYDER_CHROM_NAMES,
) -> tuple[list[dict], np.ndarray]:
    """Run Snyder local baseline adjustment + peak calling on a single genomic region,
    returning `(peaks, adj_wps_genomic)` with both genomic BED8 and TSS-relative coords."""
    adj_genomic = snyder_adjust_wps(
        raw_wps_genomic,
        window_size=window_size,
        smoother=smoother,
        sgf_window=sgf_window,
        sgf_order=sgf_order,
    )
    calls = call_peaks_from_adjusted(
        adj_genomic,
        chrom=chrom,
        rstart=rstart,
        region_length=rend - rstart,
        min_len=min_len,
        max_len=max_len,
        vari_cutoff=vari_cutoff,
        max_gap_step=max_gap_step,
        valid_chroms=valid_chroms,
    )

    if tss is None:
        tss = (rstart + rend) // 2
    reverse = orientation == "genomic" and gene_strand == "-"

    for pk in calls:
        g_start = pk["chromStart"]        # 0-based inclusive start
        g_end_incl = pk["chromEnd"] - 1   # 0-based inclusive end
        g_center = pk["thickStart"]       # 0-based center position
        if reverse:
            rel_start = int(tss - g_end_incl)
            rel_end = int(tss - g_start)
            rel_center = int(tss - g_center)
        else:
            rel_start = int(g_start - tss)
            rel_end = int(g_end_incl - tss)
            rel_center = int(g_center - tss)

        pk["region_uid"] = region_uid or f"{chrom}_{rstart}_{rend}"
        pk["expr_stratum"] = expr_stratum
        pk["gene_strand"] = gene_strand
        pk["tss"] = int(tss)
        pk["rel_start"] = rel_start
        pk["rel_end"] = rel_end
        pk["rel_center"] = rel_center

    return calls, adj_genomic


BED8_COLUMNS: list[str] = [
    "chrom",
    "chromStart",
    "chromEnd",
    "name",
    "score",
    "strand",
    "thickStart",
    "thickEnd",
]

DETAILED_PEAK_COLUMNS: list[str] = [
    *BED8_COLUMNS,
    "region_uid",
    "expr_stratum",
    "gene_strand",
    "tss",
    "rel_start",
    "rel_end",
    "rel_center",
    "width",
    "peak_score",
    "peak_sum",
    "inter_peak_dist",
]


def call_peaks_profiles(
    profiles: dict,
    out_dir: str | Path | None = None,
    modes: Sequence[str] = ("L",),
    orientation: str = "genomic",
    window_size: int = 1000,
    smoother: bool = True,
    sgf_window: int = 21,
    sgf_order: int = 2,
    min_len: int | None = None,
    max_len: int | None = None,
    vari_cutoff: float = 5.0,
    max_gap_step: int = 5,
    valid_chroms: set[str] | frozenset[str] | None = SNYDER_CHROM_NAMES,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Run Snyder peak calling across all regions in `profiles` for each requested mode.

    Also stores TSS-oriented Snyder locally-adjusted WPS arrays in
    `profiles[mode][stratum]['snyder_adj_wps']` for single-region inspection.

    Returns
    -------
    peaks_by_mode : dict[mode -> DataFrame]
        Detailed table of per-region called peaks (genomic BED8 + TSS-relative coords).
    summary_by_mode : dict[mode -> DataFrame]
        Summary statistics of called peaks per expression stratum.
    """
    out_path = Path(out_dir) if out_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    peaks_by_mode: dict[str, pd.DataFrame] = {}
    summary_by_mode: dict[str, pd.DataFrame] = {}

    for mode in modes:
        if mode not in profiles:
            raise ValueError(f"Mode {mode!r} not found in profiles")
        preset = PEAK_PRESETS.get(mode, PEAK_PRESETS["L"])
        m_min = int(preset["min_len"]) if min_len is None else int(min_len)
        m_max = int(preset["max_len"]) if max_len is None else int(max_len)

        all_calls: list[dict] = []
        summary_rows: list[dict] = []

        for group in STRATA:
            d = profiles[mode][group]
            wps_gen = d["wps_genomic"]
            metas = d["meta"]
            snyder_adj_list: list[np.ndarray] = []
            group_calls: list[dict] = []

            for idx_r, meta in enumerate(metas):
                calls, adj_gen = call_peaks_region(
                    wps_gen[idx_r],
                    chrom=meta["chrom"],
                    rstart=meta["start"],
                    rend=meta["end"],
                    tss=meta["tss"],
                    gene_strand=meta["strand"],
                    orientation=orientation,
                    region_uid=meta["region_uid"],
                    expr_stratum=group,
                    window_size=window_size,
                    smoother=smoother,
                    sgf_window=sgf_window,
                    sgf_order=sgf_order,
                    min_len=m_min,
                    max_len=m_max,
                    vari_cutoff=vari_cutoff,
                    max_gap_step=max_gap_step,
                    valid_chroms=valid_chroms,
                )
                adj_tss = adj_gen[::-1].copy() if meta["reversed"] else adj_gen
                snyder_adj_list.append(adj_tss)

                # Sort region calls by TSS-relative center to compute inter-peak spacing
                calls_sorted = sorted(calls, key=lambda c: c["rel_center"])
                for ci, ck in enumerate(calls_sorted):
                    ck["inter_peak_dist"] = (
                        float(ck["rel_center"] - calls_sorted[ci - 1]["rel_center"])
                        if ci > 0
                        else np.nan
                    )
                group_calls.extend(calls_sorted)

            d["snyder_adj_wps"] = np.stack(snyder_adj_list)
            all_calls.extend(group_calls)

            n_reg = len(metas)
            gdf = pd.DataFrame(group_calls, columns=DETAILED_PEAK_COLUMNS)
            dists = gdf["inter_peak_dist"].dropna() if not gdf.empty else pd.Series(dtype=float)
            summary_rows.append(
                {
                    "mode": mode,
                    "expr_stratum": group,
                    "regions": n_reg,
                    "regions_with_peaks": int(gdf["region_uid"].nunique()) if not gdf.empty else 0,
                    "total_peaks": int(len(gdf)),
                    "mean_peaks_per_region": float(len(gdf) / n_reg) if n_reg > 0 else 0.0,
                    "median_width_bp": float(gdf["width"].median()) if not gdf.empty else np.nan,
                    "median_peak_score": float(gdf["peak_score"].median()) if not gdf.empty else np.nan,
                    "median_inter_peak_bp": float(dists.median()) if not dists.empty else np.nan,
                }
            )

        peaks_df = (
            pd.DataFrame(all_calls, columns=DETAILED_PEAK_COLUMNS)
            if all_calls
            else pd.DataFrame(columns=DETAILED_PEAK_COLUMNS)
        )
        summary_df = pd.DataFrame(summary_rows)
        peaks_by_mode[mode] = peaks_df
        summary_by_mode[mode] = summary_df

        if out_path is not None:
            bed_file = out_path / f"calls_{mode}.bed"
            # Sort BED output in genomic coordinate order
            bed_df = (
                peaks_df.sort_values(["chrom", "chromStart", "chromEnd"])[BED8_COLUMNS]
                if not peaks_df.empty
                else pd.DataFrame(columns=BED8_COLUMNS)
            )
            bed_df.to_csv(bed_file, sep="\t", header=False, index=False)
            peaks_df.to_csv(out_path / f"calls_{mode}_detailed.csv", index=False)
            summary_df.to_csv(out_path / f"calls_{mode}_summary.csv", index=False)

    return peaks_by_mode, summary_by_mode


def compute_peak_density(
    peaks_df: pd.DataFrame,
    half_width: int,
    regions_per_group: dict[str, int],
    smooth_window: int = 15,
) -> dict[str, dict[str, np.ndarray]]:
    """Compute TSS-aligned per-region peak occupancy and dyad density per stratum.

    Returns `density[group] = {'span_fraction': ..., 'dyad_density': ...}` on
    `x = np.arange(-half_width, half_width + 1)`.
    """
    n_pos = 2 * half_width + 1
    out: dict[str, dict[str, np.ndarray]] = {}
    for group in STRATA:
        n_reg = max(1, int(regions_per_group.get(group, 1)))
        span_diff = np.zeros(n_pos + 2, dtype=float)
        dyad_counts = np.zeros(n_pos, dtype=float)

        if not peaks_df.empty:
            sub = peaks_df[peaks_df["expr_stratum"] == group]
            if not sub.empty:
                rs = sub["rel_start"].to_numpy(dtype=np.int64)
                re = sub["rel_end"].to_numpy(dtype=np.int64)
                rc = sub["rel_center"].to_numpy(dtype=np.int64)

                keep = (rs <= re) & (re >= -half_width) & (rs <= half_width)
                if keep.any():
                    a = np.clip(rs[keep], -half_width, half_width) + half_width
                    b = np.clip(re[keep], -half_width, half_width) + half_width
                    np.add.at(span_diff, a, 1.0)
                    np.add.at(span_diff, b + 1, -1.0)

                in_bounds = (rc >= -half_width) & (rc <= half_width)
                if in_bounds.any():
                    np.add.at(dyad_counts, rc[in_bounds] + half_width, 1.0)

        span_frac = np.cumsum(span_diff)[:n_pos] / n_reg
        dyad_rate = dyad_counts / n_reg
        if smooth_window and smooth_window > 1:
            dyad_rate = running(dyad_rate, smooth_window)
        out[group] = {"span_fraction": span_frac, "dyad_density": dyad_rate}
    return out


def call_peaks_aggregate_curve(
    adj_curve: np.ndarray,
    x_coords: np.ndarray,
    mode: str = "L",
    smoother: bool = True,
    sgf_window: int = 21,
    sgf_order: int = 2,
    window_size: int = 1000,
    min_len: int | None = None,
    max_len: int | None = None,
    vari_cutoff: float | str = "auto",
    raw_baseline: float | None = None,
    n_regions: int | None = None,
    raw_vari_cutoff: float = 5.0,
    max_gap_step: int = 5,
) -> tuple[pd.DataFrame, float]:
    """Call phased consensus peaks on an aggregate Adjusted WPS curve using
    Snyder's `callPeaks` segmentation and median-core algorithm.

    When `vari_cutoff == 'auto'`, scales Snyder's per-region `raw_vari_cutoff`
    (`5.0`) to the flank-normalized `N`-region aggregate scale via
    `raw_vari_cutoff / (abs(raw_baseline) * sqrt(n_regions))`.
    """
    preset = PEAK_PRESETS.get(mode, PEAK_PRESETS["L"])
    m_min = int(preset["min_len"]) if min_len is None else int(min_len)
    m_max = int(preset["max_len"]) if max_len is None else int(max_len)

    if vari_cutoff == "auto":
        if raw_baseline is None or n_regions is None or n_regions <= 0 or abs(raw_baseline) <= 1e-12:
            eff_cutoff = 0.0
        else:
            eff_cutoff = float(raw_vari_cutoff) / (abs(float(raw_baseline)) * math.sqrt(int(n_regions)))
    else:
        eff_cutoff = float(vari_cutoff)

    # Apply Snyder local running-median adjustment + optional SGF smoother
    snyder_sig = snyder_adjust_wps(
        adj_curve,
        window_size=window_size,
        smoother=smoother,
        sgf_window=sgf_window,
        sgf_order=sgf_order,
    )
    raw_calls = call_peaks_from_adjusted(
        snyder_sig,
        chrom="1",
        rstart=0,
        region_length=len(adj_curve) - 1,
        min_len=m_min,
        max_len=m_max,
        vari_cutoff=eff_cutoff,
        max_gap_step=max_gap_step,
        valid_chroms=None,
    )

    rows = []
    for pk in raw_calls:
        idx_start = pk["chromStart"]
        idx_end = pk["chromEnd"] - 1
        idx_center = pk["thickStart"]
        rows.append(
            {
                "rel_start": int(x_coords[idx_start]),
                "rel_end": int(x_coords[idx_end]),
                "rel_center": int(x_coords[idx_center]),
                "width": int(pk["width"]),
                "peak_score": float(pk["peak_score"]),
                "curve_value": float(adj_curve[idx_center]),
                "smoothed_value": float(snyder_sig[idx_center]),
            }
        )
    cols = [
        "rel_start",
        "rel_end",
        "rel_center",
        "width",
        "peak_score",
        "curve_value",
        "smoothed_value",
    ]
    return pd.DataFrame(rows, columns=cols), eff_cutoff


def call_peaks_wig_stream(
    instream: Iterable[str],
    outstream,
    smoother: bool = False,
    debug: bool = False,
    window_size: int = 1000,
    min_len: int = 50,
    max_len: int = 150,
    vari_cutoff: float = 5.0,
    region_length: int = 4000,
    valid_chroms: set[str] | frozenset[str] | None = SNYDER_CHROM_NAMES,
) -> int:
    """Process a `fixedStep` WIG stream exactly like `callPeaks.py` CLI."""
    n_peaks = 0
    chrom: str | None = None
    rstart: int = 0
    step: int = 1
    buf: list[float] = []

    def _flush() -> None:
        nonlocal n_peaks
        if chrom is None or len(buf) < window_size:
            return
        adj = snyder_adjust_wps(buf, window_size=window_size, smoother=smoother)
        if debug:
            for idx, val in enumerate(adj):
                ipos = rstart + 1 + idx * step
                outstream.write(f"{chrom}\t{ipos}\t{val:.1f}\t{buf[idx]:.1f}\t({idx})\n")
            return
        calls = call_peaks_from_adjusted(
            adj,
            chrom=chrom,
            rstart=rstart,
            region_length=region_length,
            min_len=min_len,
            max_len=max_len,
            vari_cutoff=vari_cutoff,
            step=step,
            valid_chroms=valid_chroms,
        )
        for pk in calls:
            outstream.write(
                f"{pk['chrom']}\t{pk['chromStart']}\t{pk['chromEnd']}\t"
                f"{pk['name']}\t{pk['score']}\t{pk['strand']}\t"
                f"{pk['thickStart']}\t{pk['thickEnd']}\n"
            )
        n_peaks += len(calls)

    for line in instream:
        if line.startswith("fixedStep"):
            fields = line.split()
            nchrom = fields[1].split("=")[1].replace("chr", "")
            nrstart = int(fields[2].split("=")[1]) - 1
            nstep = int(fields[3].split("=")[1])
            if chrom is not None and nchrom == chrom and nstep == step and nrstart == rstart + len(buf) * step:
                continue
            _flush()
            chrom = nchrom
            rstart = nrstart
            step = nstep
            buf = []
        else:
            s = line.strip()
            if not s:
                continue
            buf.append(float(s))

    _flush()
    return n_peaks


# ======================================================================
# 4. Plotting & Export Helpers
# ======================================================================

def _style_tss_axes(axes: Sequence[plt.Axes], grid_spacing: int, xlim: tuple[int, int]) -> None:
    """Apply consistent TSS-centered publication styling across subplots."""
    for ax in axes:
        ax.axvline(0, color="0.45", ls=":", lw=0.85)
        ax.xaxis.set_major_locator(MultipleLocator(grid_spacing))
        ax.set_axisbelow(True)
        ax.grid(axis="x", which="major", linestyle="--", linewidth=0.6, color="0.75", alpha=0.65)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(*xlim)


def _style_legend(ax: plt.Axes, **kwargs) -> None:
    """Place a readable legend with a subtle translucent white backing."""
    defaults = {
        "frameon": True,
        "facecolor": "white",
        "framealpha": 0.86,
        "edgecolor": "none",
        "fontsize": 7.5,
    }
    defaults.update(kwargs)
    ax.legend(**defaults)


def plot_raw_wps(
    data: dict,
    control: dict | None,
    out_dir: str | Path,
    half_width: int,
    flank: int = 500,
    n_boot: int = 200,
    seed: int = 42,
    display_smoothing: int | None = None,
    show_coverage: bool = True,
    figsize: tuple[float, float] = (6.5, 5.2),
    xlim: tuple[int, int] | None = None,
    raw_wps_ylim: tuple[float, float] | None = None,
    coverage_ylim: tuple[float, float] | None = None,
    grid_spacing: int = 250,
    figure_dpi: int = 300,
    modes_to_plot: Sequence[str] | None = ("L",),
    title_prefix: str = "param_8",
) -> dict[str, pd.DataFrame]:
    """Plot 1: Unadjusted aggregate Raw WPS across expression strata (plus optional coverage)."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    x = np.arange(-half_width, half_width + 1)
    if modes_to_plot is None:
        modes_to_plot = tuple(MODES)
    if isinstance(modes_to_plot, str):
        modes_to_plot = (modes_to_plot,)
    if not modes_to_plot or any(m not in MODES for m in modes_to_plot):
        raise ValueError(f"modes_to_plot must contain one or more of {tuple(MODES)}")
    if grid_spacing <= 0:
        raise ValueError("grid_spacing must be positive")
    if xlim is None:
        xlim = (-min(1500, half_width), min(1500, half_width))

    exported: dict[str, pd.DataFrame] = {}
    for mode in modes_to_plot:
        nrows = 2 if show_coverage else 1
        fig, raw_axes = plt.subplots(
            nrows, 1, figsize=figsize, sharex=True, constrained_layout=True
        )
        axes = [raw_axes] if nrows == 1 else list(raw_axes)
        export = pd.DataFrame({"position_relative_to_tss": x})

        for gi, group in enumerate(STRATA):
            d = data[mode][group]
            c = None if control is None else control[mode][group]
            y, low, high, bd, _ = raw_summary(d, c, flank=flank, n_boot=n_boot, seed=seed + gi)
            shown = running(y, display_smoothing) if display_smoothing else y
            axes[0].plot(
                x,
                shown,
                color=COLORS[group],
                lw=1.5,
                label=f"{group} (n={len(d['wps'])}, flank={bd:.1f})",
            )
            if low is not None and not display_smoothing:
                axes[0].fill_between(x, low, high, color=COLORS[group], alpha=0.13, linewidth=0)
            export[f"{group}_raw_wps"] = y
            if low is not None:
                export[f"{group}_raw_wps_ci_low"] = low
                export[f"{group}_raw_wps_ci_high"] = high

            if show_coverage:
                cov, n_cov = coverage_mean(d["cov"])
                axes[1].plot(x, cov, color=COLORS[group], lw=1.5, label=f"{group} (n={n_cov})")
                export[f"{group}_coverage"] = cov

        if control is not None:
            axes[0].axhline(0, color="0.5", ls="--", lw=0.7)
        if show_coverage:
            axes[1].axhline(1, color="0.5", ls="--", lw=0.7)
            axes[1].set_ylabel("Flank-normalized coverage")
            if coverage_ylim is not None:
                axes[1].set_ylim(*coverage_ylim)

        _style_tss_axes(axes, grid_spacing=grid_spacing, xlim=xlim)
        for ax in axes:
            _style_legend(ax, loc="upper right", ncol=2)

        ctrl_suffix = " (data − matched control)" if control is not None else " (no matched control)"
        axes[0].set_title(f"{title_prefix}: Raw {mode}-WPS{ctrl_suffix}")
        axes[0].set_ylabel(f"Raw {mode}-WPS" + (" difference" if control is not None else ""))
        if raw_wps_ylim is not None:
            axes[0].set_ylim(*raw_wps_ylim)
        axes[-1].set_xlabel("Position relative to TSS (bp)")
        axes[-1].tick_params(axis="x", labelrotation=45)

        for ext in ("png", "pdf"):
            fig.savefig(
                out_path / f"{mode}_raw_expression_strata.{ext}",
                dpi=figure_dpi,
                bbox_inches="tight",
            )
        export.to_csv(out_path / f"{mode}_raw_expression_strata_profiles.csv", index=False)
        exported[mode] = export
        plt.show()

    return exported


def plot_adjusted_wps_with_peaks(
    data: dict,
    control: dict | None,
    peaks_by_mode: dict[str, pd.DataFrame],
    out_dir: str | Path,
    half_width: int,
    flank: int = 500,
    n_boot: int = 200,
    seed: int = 42,
    min_baseline: float = 1e-8,
    display_smoothing: int | None = None,
    smoother: bool = True,
    sgf_window: int = 21,
    sgf_order: int = 2,
    window_size: int = 1000,
    peak_min_len: int | None = None,
    peak_max_len: int | None = None,
    raw_vari_cutoff: float = 5.0,
    aggregate_vari_cutoff: float | str = "auto",
    figsize_combined: tuple[float, float] = (7.2, 7.6),
    figsize_faceted: tuple[float, float] = (7.5, 7.2),
    xlim: tuple[int, int] | None = None,
    wps_ylim: tuple[float, float] | None = None,
    coverage_ylim: tuple[float, float] | None = None,
    grid_spacing: int = 250,
    figure_dpi: int = 300,
    modes_to_plot: Sequence[str] | None = ("L",),
    title_prefix: str = "param_8",
) -> dict[str, pd.DataFrame]:
    """Plot 2: Adjusted WPS (notebook flank-normalized + high-pass filtered) overlaid
    with Snyder called peaks (both aggregate consensus peaks & per-region peak occupancy).

    Produces:
    - `{mode}_adjusted_wps_with_peaks.png/.pdf`: 3-panel combined plot
      (Adjusted WPS + peak dyads, Per-region called peak occupancy, Flank-normalized coverage).
    - `{mode}_adjusted_wps_peaks_by_stratum.png/.pdf`: 4-row faceted plot showing shaded
      called peak spans `[rel_start, rel_end]` and dyad centers per expression stratum.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    x = np.arange(-half_width, half_width + 1)
    if modes_to_plot is None:
        modes_to_plot = tuple(MODES)
    if isinstance(modes_to_plot, str):
        modes_to_plot = (modes_to_plot,)
    if not modes_to_plot or any(m not in MODES for m in modes_to_plot):
        raise ValueError(f"modes_to_plot must contain one or more of {tuple(MODES)}")
    if xlim is None:
        xlim = (-min(1500, half_width), min(1500, half_width))

    baselines: list[dict] = []
    agg_peaks_out: dict[str, pd.DataFrame] = {}

    for mode in modes_to_plot:
        peaks_df = peaks_by_mode.get(mode, pd.DataFrame(columns=DETAILED_PEAK_COLUMNS))
        reg_counts = {g: len(data[mode][g]["wps"]) for g in STRATA}
        density = compute_peak_density(peaks_df, half_width=half_width, regions_per_group=reg_counts)

        # --- Figure A: 3-panel combined overview ---
        fig, axes = plt.subplots(
            3,
            1,
            figsize=figsize_combined,
            sharex=True,
            gridspec_kw={"height_ratios": [1.35, 0.9, 1.0]},
            constrained_layout=True,
        )
        export = pd.DataFrame({"position_relative_to_tss": x})

        stratum_curves: dict[str, dict] = {}
        mode_agg_peaks: list[pd.DataFrame] = []

        for gi, group in enumerate(STRATA):
            d = data[mode][group]
            c = None if control is None else control[mode][group]
            y, low, high, bd, bc = summary(d, c, mode, flank, n_boot, seed + gi, min_baseline)

            agg_pks, eff_cut = call_peaks_aggregate_curve(
                y,
                x,
                mode=mode,
                smoother=smoother,
                sgf_window=sgf_window,
                sgf_order=sgf_order,
                window_size=window_size,
                min_len=peak_min_len,
                max_len=peak_max_len,
                vari_cutoff=aggregate_vari_cutoff,
                raw_baseline=bd,
                n_regions=len(d["wps"]),
                raw_vari_cutoff=raw_vari_cutoff,
            )
            agg_pks_vis = agg_pks[
                (agg_pks["rel_center"] >= xlim[0]) & (agg_pks["rel_center"] <= xlim[1])
            ].copy()
            if not agg_pks.empty:
                agg_copy = agg_pks.copy()
                agg_copy.insert(0, "expr_stratum", group)
                agg_copy.insert(0, "mode", mode)
                mode_agg_peaks.append(agg_copy)

            baselines.append(
                {
                    "mode": mode,
                    "group": group,
                    "data_raw_flank_wps": bd,
                    "control_raw_flank_wps": bc,
                    "regions": len(d["wps"]),
                    "aggregate_peak_cutoff": eff_cut,
                    "aggregate_peaks_in_xlim": len(agg_pks_vis),
                }
            )

            shown = running(y, display_smoothing) if display_smoothing else y
            axes[0].plot(
                x,
                shown,
                color=COLORS[group],
                lw=1.45,
                label=f"{group} (n={len(d['wps'])}, peaks={len(agg_pks_vis)})",
            )
            if low is not None and not display_smoothing:
                axes[0].fill_between(x, low, high, color=COLORS[group], alpha=0.12, linewidth=0)

            # Overlay called peak markers at window crests within [rel_start, rel_end]
            if not agg_pks_vis.empty:
                crest_x = []
                crest_y = []
                for pk in agg_pks_vis.itertuples(index=False):
                    i0 = max(0, int(pk.rel_start) + half_width)
                    i1 = min(len(shown) - 1, int(pk.rel_end) + half_width)
                    i_max = i0 + int(np.argmax(shown[i0 : i1 + 1]))
                    crest_x.append(int(x[i_max]))
                    crest_y.append(float(shown[i_max]))
                axes[0].scatter(
                    crest_x,
                    crest_y,
                    color=COLORS[group],
                    edgecolors="white",
                    linewidths=0.65,
                    s=26,
                    zorder=5,
                )

            # Panel 2: Per-region called peak span occupancy
            span_frac = density[group]["span_fraction"]
            n_reg_peaks = int((peaks_df["expr_stratum"] == group).sum()) if not peaks_df.empty else 0
            axes[1].plot(
                x,
                span_frac,
                color=COLORS[group],
                lw=1.4,
                label=f"{group} ({n_reg_peaks} region calls)",
            )

            # Panel 3: Flank-normalized coverage
            cov, n_cov = coverage_mean(d["cov"])
            axes[2].plot(x, cov, color=COLORS[group], lw=1.45, label=f"{group} (n={n_cov})")

            export[f"{group}_adjusted_wps"] = y
            if low is not None:
                export[f"{group}_wps_ci_low"] = low
                export[f"{group}_wps_ci_high"] = high
            export[f"{group}_per_region_peak_occupancy"] = span_frac
            export[f"{group}_coverage"] = cov

            stratum_curves[group] = {
                "y": y,
                "shown": shown,
                "low": low,
                "high": high,
                "agg_peaks": agg_pks,
                "agg_peaks_vis": agg_pks_vis,
                "eff_cut": eff_cut,
                "n_regions": len(d["wps"]),
            }

        axes[0].axhline(0, color="0.5", ls="--", lw=0.7)
        axes[2].axhline(1, color="0.5", ls="--", lw=0.7)
        _style_tss_axes(axes, grid_spacing=grid_spacing, xlim=xlim)
        for ax in axes:
            ax.margins(y=0.14)
            _style_legend(ax, fontsize=7.2, loc="upper right", ncol=2)

        ctrl_suffix = " (data − matched control)" if control is not None else " (no matched control)"
        axes[0].set_title(f"{title_prefix}: Adjusted {mode}-WPS with Snyder Called Peaks{ctrl_suffix}")
        axes[0].set_ylabel(f"Adjusted {mode}-WPS" + (" diff." if control is not None else ""))
        axes[1].set_ylabel("Per-region peak\noccupancy (frac.)")
        axes[2].set_ylabel("Flank-normalized\ncoverage")
        axes[2].set_xlabel("Position relative to TSS (bp)")
        axes[2].tick_params(axis="x", labelrotation=45)

        if wps_ylim is not None:
            axes[0].set_ylim(*wps_ylim)
        if coverage_ylim is not None:
            axes[2].set_ylim(*coverage_ylim)

        for ext in ("png", "pdf"):
            fig.savefig(
                out_path / f"{mode}_adjusted_wps_with_peaks.{ext}",
                dpi=figure_dpi,
                bbox_inches="tight",
            )
        export.to_csv(out_path / f"{mode}_expression_strata_profiles.csv", index=False)
        plt.show()

        # --- Figure B: 4-row per-stratum faceted view showing called peak spans ---
        fig_f, axes_f = plt.subplots(
            len(STRATA),
            1,
            figsize=figsize_faceted,
            sharex=True,
            sharey=True,
            constrained_layout=True,
        )
        for gi, group in enumerate(STRATA):
            ax = axes_f[gi]
            sc = stratum_curves[group]
            shown = sc["shown"]
            ax.plot(x, shown, color=COLORS[group], lw=1.45, label=f"{group} (n={sc['n_regions']})")
            if sc["low"] is not None and not display_smoothing:
                ax.fill_between(
                    x, sc["low"], sc["high"], color=COLORS[group], alpha=0.14, linewidth=0
                )
            ax.axhline(0, color="0.5", ls="--", lw=0.65)
            ax.axhline(
                sc["eff_cut"],
                color=COLORS[group],
                ls=":",
                lw=0.75,
                alpha=0.75,
                label=f"cutoff={sc['eff_cut']:.3f}",
            )

            pks_vis = sc["agg_peaks_vis"]
            crest_x = []
            crest_y = []
            for pi, pk in enumerate(pks_vis.itertuples(index=False)):
                ax.axvspan(
                    pk.rel_start,
                    pk.rel_end,
                    color=COLORS[group],
                    alpha=0.15,
                    lw=0,
                    label=f"called peaks (n={len(pks_vis)})" if pi == 0 else None,
                )
                ax.axvline(pk.rel_center, color=COLORS[group], ls=":", lw=0.55, alpha=0.45)
                i0 = max(0, int(pk.rel_start) + half_width)
                i1 = min(len(shown) - 1, int(pk.rel_end) + half_width)
                i_max = i0 + int(np.argmax(shown[i0 : i1 + 1]))
                crest_x.append(int(x[i_max]))
                crest_y.append(float(shown[i_max]))
            if crest_x:
                ax.scatter(
                    crest_x,
                    crest_y,
                    color=COLORS[group],
                    edgecolors="white",
                    linewidths=0.65,
                    s=26,
                    zorder=5,
                )

            ax.set_ylabel(group, fontweight="bold", color=COLORS[group])
            ax.margins(y=0.16)
            if wps_ylim is not None:
                ax.set_ylim(*wps_ylim)
            _style_legend(ax, fontsize=7.2, loc="upper right", ncol=3)

        _style_tss_axes(axes_f, grid_spacing=grid_spacing, xlim=xlim)
        axes_f[0].set_title(
            f"{title_prefix}: Adjusted {mode}-WPS & Called Nucleosome Peak Windows by Expression Stratum"
        )
        axes_f[-1].set_xlabel("Position relative to TSS (bp)")
        axes_f[-1].tick_params(axis="x", labelrotation=45)

        for ext in ("png", "pdf"):
            fig_f.savefig(
                out_path / f"{mode}_adjusted_wps_peaks_by_stratum.{ext}",
                dpi=figure_dpi,
                bbox_inches="tight",
            )
        plt.show()

        agg_df = (
            pd.concat(mode_agg_peaks, ignore_index=True)
            if mode_agg_peaks
            else pd.DataFrame(
                columns=[
                    "mode",
                    "expr_stratum",
                    "rel_start",
                    "rel_end",
                    "rel_center",
                    "width",
                    "peak_score",
                    "curve_value",
                    "smoothed_value",
                ]
            )
        )
        agg_df.to_csv(out_path / f"{mode}_aggregate_called_peaks.csv", index=False)
        agg_peaks_out[mode] = agg_df

    pd.DataFrame(baselines).to_csv(out_path / "wps_flank_baselines.csv", index=False)
    return agg_peaks_out


def plot_example_region_peaks(
    profiles: dict,
    peaks_by_mode: dict[str, pd.DataFrame],
    out_dir: str | Path,
    half_width: int,
    mode: str = "L",
    region_uid: str | None = None,
    stratum: str = "high",
    window_size: int = 1000,
    vari_cutoff: float = 5.0,
    xlim: tuple[int, int] | None = None,
    grid_spacing: int = 250,
    figsize: tuple[float, float] = (7.2, 4.8),
    figure_dpi: int = 300,
    title_prefix: str = "param_8",
) -> str:
    """Plot 3: Inspect an individual region's Raw WPS, 1-kb running median baseline,
    and Snyder locally-adjusted + smoothed WPS (`callPeaks.py -s`) with called peaks."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    if xlim is None:
        xlim = (-min(1500, half_width), min(1500, half_width))
    x = np.arange(-half_width, half_width + 1)

    peaks_df = peaks_by_mode.get(mode, pd.DataFrame(columns=DETAILED_PEAK_COLUMNS))

    # Locate target region
    found_group = None
    found_idx = None
    if region_uid is not None:
        for g in STRATA:
            uids = profiles[mode][g]["uids"]
            if region_uid in uids:
                found_group = g
                found_idx = uids.index(region_uid)
                break
        if found_group is None:
            raise ValueError(f"region_uid {region_uid!r} not found in profiles[{mode!r}]")
    else:
        found_group = stratum
        uids = profiles[mode][found_group]["uids"]
        # Pick the region in `stratum` with a representative/strong number of called peaks in xlim
        if not peaks_df.empty:
            sub = peaks_df[
                (peaks_df["expr_stratum"] == found_group)
                & (peaks_df["rel_center"] >= xlim[0])
                & (peaks_df["rel_center"] <= xlim[1])
            ]
            if not sub.empty:
                best_uid = sub.groupby("region_uid").size().idxmax()
                found_idx = uids.index(best_uid)
        if found_idx is None:
            found_idx = 0

    d = profiles[mode][found_group]
    uid = d["uids"][found_idx]
    meta = d["meta"][found_idx]
    raw_w = d["wps"][found_idx]
    run_med = snyder_running_median(raw_w, window_size=window_size)
    if "snyder_adj_wps" in d:
        snyder_adj = d["snyder_adj_wps"][found_idx]
    else:
        snyder_adj = snyder_adjust_wps(raw_w, window_size=window_size, smoother=True)

    reg_peaks = (
        peaks_df[peaks_df["region_uid"] == uid].sort_values("rel_center")
        if not peaks_df.empty
        else pd.DataFrame(columns=DETAILED_PEAK_COLUMNS)
    )
    reg_peaks_vis = reg_peaks[
        (reg_peaks["rel_center"] >= xlim[0]) & (reg_peaks["rel_center"] <= xlim[1])
    ]

    color = COLORS[found_group]
    fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True, constrained_layout=True)

    # Panel 1: Raw single-region WPS + 1kb running median
    axes[0].plot(x, raw_w, color="0.35", lw=1.0, alpha=0.85, label=f"Raw {mode}-WPS")
    axes[0].plot(
        x,
        run_med,
        color="#2878a5",
        ls="--",
        lw=1.3,
        label=f"{window_size}-bp running median",
    )
    axes[0].set_ylabel(f"Raw {mode}-WPS")
    axes[0].set_title(
        f"{title_prefix} — Region {uid} ({found_group}, strand {meta['strand']}): "
        f"Raw vs. Snyder Adjusted {mode}-WPS"
    )

    # Panel 2: Snyder locally-adjusted WPS + called peaks
    axes[1].plot(
        x,
        snyder_adj,
        color=color,
        lw=1.3,
        label=f"Snyder locally-adjusted {mode}-WPS",
    )
    axes[1].axhline(0, color="0.45", ls="--", lw=0.7)
    axes[1].axhline(
        vari_cutoff,
        color="0.25",
        ls=":",
        lw=0.85,
        label=f"variCutoff = {vari_cutoff:g}",
    )

    crest_x = []
    crest_y = []
    for pi, pk in enumerate(reg_peaks_vis.itertuples(index=False)):
        axes[1].axvspan(
            pk.rel_start,
            pk.rel_end,
            color=color,
            alpha=0.18,
            lw=0,
            label=f"called peaks in view (n={len(reg_peaks_vis)})" if pi == 0 else None,
        )
        axes[1].axvline(pk.rel_center, color=color, ls=":", lw=0.6, alpha=0.5)
        i0 = max(0, int(pk.rel_start) + half_width)
        i1 = min(len(snyder_adj) - 1, int(pk.rel_end) + half_width)
        i_max = i0 + int(np.argmax(snyder_adj[i0 : i1 + 1]))
        crest_x.append(int(x[i_max]))
        crest_y.append(float(snyder_adj[i_max]))
    if crest_x:
        axes[1].scatter(
            crest_x,
            crest_y,
            color=color,
            edgecolors="white",
            linewidths=0.7,
            s=30,
            zorder=5,
        )

    axes[1].set_ylabel(f"Adjusted {mode}-WPS\n(callPeaks local)")
    axes[1].set_xlabel("Position relative to TSS (bp)")
    axes[1].tick_params(axis="x", labelrotation=45)

    _style_tss_axes(axes, grid_spacing=grid_spacing, xlim=xlim)
    for ax in axes:
        ax.margins(y=0.16)
        _style_legend(ax, fontsize=7.5, loc="upper right")

    for ext in ("png", "pdf"):
        fig.savefig(
            out_path / f"{mode}_example_region_{uid}_peaks.{ext}",
            dpi=figure_dpi,
            bbox_inches="tight",
        )
    plt.show()
    return uid


# Backward-compatible alias matching original `wps_analysis_helpers.plot_and_export`
def plot_and_export(
    data: dict,
    control: dict | None,
    out_dir: str | Path,
    half_width: int,
    flank: int = 500,
    n_boot: int = 200,
    seed: int = 42,
    min_baseline: float = 1e-8,
    display_smoothing: int | None = None,
    figsize: tuple[float, float] = (4, 5),
    xlim: tuple[int, int] | None = None,
    wps_ylim: tuple[float, float] | None = None,
    coverage_ylim: tuple[float, float] | None = None,
    grid_spacing: int = 250,
    figure_dpi: int = 300,
    modes_to_plot: Sequence[str] | None = None,
    title_prefix: str = "param_8",
) -> None:
    """Original 2-panel Adjusted WPS + Coverage plot from `wps_analysis_helpers.py`."""
    peaks_empty = {m: pd.DataFrame(columns=DETAILED_PEAK_COLUMNS) for m in MODES}
    plot_adjusted_wps_with_peaks(
        data=data,
        control=control,
        peaks_by_mode=peaks_empty,
        out_dir=out_dir,
        half_width=half_width,
        flank=flank,
        n_boot=n_boot,
        seed=seed,
        min_baseline=min_baseline,
        display_smoothing=display_smoothing,
        figsize_combined=(max(figsize[0], 6.0), max(figsize[1] + 2.0, 7.0)),
        xlim=xlim,
        wps_ylim=wps_ylim,
        coverage_ylim=coverage_ylim,
        grid_spacing=grid_spacing,
        figure_dpi=figure_dpi,
        modes_to_plot=modes_to_plot,
        title_prefix=title_prefix,
    )


# ======================================================================
# 5. Self-Test & CLI Entry Point
# ======================================================================

# ============================================================================
# Unified metrics.py WPS, Coverage, Adjustment & Peak-Calling Entry Points
# ============================================================================

def _extract_inclusive_coords(
    fragment_df: pd.DataFrame,
    inclusive_origin: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Extract 0-based inclusive `(starts, ends, lengths, convention)` from `fragment_df`.

    Uses `coordinates()` whenever `frag_len` is present so 0-based half-open
    Parquet/BED intervals (`frag_len == frag_end - frag_start`) convert cleanly
    to inclusive `[frag_start, frag_end - 1]`. Falls back to 0-based half-open
    intervals when `frag_len` is absent.
    """
    if fragment_df is None or len(fragment_df) == 0:
        return EMPTY.copy(), EMPTY.copy(), EMPTY.copy(), "empty"

    if "frag_len" in fragment_df.columns:
        s = fragment_df["frag_start"].to_numpy(dtype=np.int64)
        e = fragment_df["frag_end"].to_numpy(dtype=np.int64)
        lengths = fragment_df["frag_len"].to_numpy(dtype=np.int64)
        if inclusive_origin is None and np.array_equal(lengths, e - s + 1):
            return s, e, lengths, "0-based inclusive (inferred)"
        return coordinates(fragment_df, inclusive_origin)

    s = fragment_df["frag_start"].to_numpy(dtype=np.int64)
    e = fragment_df["frag_end"].to_numpy(dtype=np.int64)
    if inclusive_origin == 0:
        return s, e, e - s + 1, "0-based inclusive"
    if inclusive_origin == 1:
        return s - 1, e - 1, e - s + 1, "1-based inclusive"
    if np.all(e > s):
        return s, e - 1, e - s, "0-based half-open (no frag_len)"
    return s, e, e - s + 1, "0-based inclusive (no frag_len)"


def calculate_wps(
    fragment_df: pd.DataFrame,
    region_start: int,
    region_end: int,
    window_size: int | None = None,
    chunk: int = 1000,
    mode: str | None = "L",
    min_len: int | None = None,
    max_len: int | None = None,
    inclusive_origin: int | None = None,
    average_reps: bool = True,
    reverse: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Windowed Protection Score (Snyder et al., Cell 2016) via exact O(N + M)
    difference-array calculation (`wps_region`).

    By default (`mode="L"`), computes **L-WPS**: filters fragments to 120-180 bp
    and uses an exact `k = 120` bp protection window `[pos - 60, pos + 59]`.
    Pass `mode="S"` for S-WPS (35-80 bp, `k = 16`), or `mode=None` to use all
    fragments without length filtering. When `rep` is present in `fragment_df`
    and `average_reps=True`, averages WPS across observed replicates exactly
    like `load_profiles`.
    """
    del chunk  # preserved for backward-compatible signature; difference arrays are O(N + M)
    rstart, rend = int(region_start), int(region_end)
    positions = np.arange(rstart, rend + 1, dtype=np.int64)
    if fragment_df is None or len(fragment_df) == 0:
        return positions, np.zeros(len(positions), dtype=np.float64)

    if mode is not None:
        if mode not in MODES:
            raise ValueError(f"Unknown WPS mode {mode!r}; expected one of {tuple(MODES)} or None")
        preset_lo, preset_hi, preset_k = MODES[mode]
        lo = preset_lo if min_len is None else int(min_len)
        hi = preset_hi if max_len is None else int(max_len)
        k = preset_k if window_size is None else int(window_size)
    else:
        lo = min_len
        hi = max_len
        k = WINDOW_SIZE if window_size is None else int(window_size)

    s, e, lengths, _ = _extract_inclusive_coords(fragment_df, inclusive_origin=inclusive_origin)
    keep = np.ones(len(s), dtype=bool)
    if lo is not None:
        keep &= lengths >= int(lo)
    if hi is not None:
        keep &= lengths <= int(hi)

    n_reps = 1
    if average_reps and "rep" in fragment_df.columns:
        reps_unique = pd.unique(fragment_df["rep"].dropna())
        if len(reps_unique) > 0:
            n_reps = len(reps_unique)

    raw_wps = wps_region(s[keep], e[keep], rstart, rend, k).astype(np.float64)
    if n_reps > 1:
        raw_wps = raw_wps / float(n_reps)
    if reverse:
        raw_wps = raw_wps[::-1].copy()
    return positions, raw_wps


def calculate_coverage(
    fragment_df: pd.DataFrame,
    region_start: int,
    region_end: int,
    chunk: int = 1000,
    mode: str | None = None,
    min_len: int | None = None,
    max_len: int | None = None,
    inclusive_origin: int | None = None,
    average_reps: bool = True,
    reverse: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-base fragment coverage via exact O(N + M) difference arrays (`coverage_region`).

    Defaults to `mode=None` (all fragment lengths) so general read-depth features
    see full coverage; pass `mode="L"` (120-180 bp) or `mode="S"` (35-80 bp) for
    fraction-specific coverage matching `load_profiles`.
    """
    del chunk  # preserved for backward-compatible signature; difference arrays are O(N + M)
    rstart, rend = int(region_start), int(region_end)
    positions = np.arange(rstart, rend + 1, dtype=np.int64)
    if fragment_df is None or len(fragment_df) == 0:
        return positions, np.zeros(len(positions), dtype=np.float64)

    if mode is not None:
        if mode not in MODES:
            raise ValueError(f"Unknown coverage mode {mode!r}; expected one of {tuple(MODES)} or None")
        preset_lo, preset_hi, _ = MODES[mode]
        lo = preset_lo if min_len is None else int(min_len)
        hi = preset_hi if max_len is None else int(max_len)
    else:
        lo = min_len
        hi = max_len

    s, e, lengths, _ = _extract_inclusive_coords(fragment_df, inclusive_origin=inclusive_origin)
    keep = np.ones(len(s), dtype=bool)
    if lo is not None:
        keep &= lengths >= int(lo)
    if hi is not None:
        keep &= lengths <= int(hi)

    n_reps = 1
    if average_reps and "rep" in fragment_df.columns:
        reps_unique = pd.unique(fragment_df["rep"].dropna())
        if len(reps_unique) > 0:
            n_reps = len(reps_unique)

    cov = coverage_region(s[keep], e[keep], rstart, rend).astype(np.float64)
    if n_reps > 1:
        cov = cov / float(n_reps)
    if reverse:
        cov = cov[::-1].copy()
    return positions, cov


def rolling_median(signal: Sequence[float] | np.ndarray, window: int = 1000) -> np.ndarray:
    """Snyder/Kircher boundary-clamped running median baseline (`callPeaks.py`)."""
    return snyder_running_median(signal, window_size=window)


# Convenient aliases for per-region vs multi-region WPS adjustment
adjust_wps_region = snyder_adjust_wps
adjust_wps_aggregate = adjust_aggregate


def call_wps_regions(
    positions: Sequence[int] | np.ndarray,
    wps: Sequence[float] | np.ndarray,
    smooth_window: int = 21,
    polyorder: int = 2,
    median_window: int = 1000,
    min_len: int = 50,
    max_len: int = 150,
    max_gap: int = 5,
    vari_cutoff: float = 5.0,
    smoother: bool = True,
    chrom: str = "chr1",
    tss: int | None = None,
    gene_strand: str = "+",
    orientation: str = "genomic",
    region_uid: str | None = None,
    expr_stratum: str | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Snyder et al. (`callPeaks.py`) local WPS adjustment + nucleosome peak caller.

    Steps (faithful to Martin Kircher's `callPeaks.py -s`):
      1. Compute 1,000-bp boundary-clamped running median on raw `wps` and
         smooth `wps` with a reflection-padded 21-bp 2nd-order Savitzky-Golay
         filter (`snyder_adjust_wps`).
      2. Segment contiguous `adjusted > 0` runs, bridging up to `max_gap - 1` (4)
         non-positive bases (`ipos <= cend + 5`, padded with `0.0` in region list).
      3. For 50-150 bp runs: extract the maximum-sum contiguous sub-window above
         the run median and keep if its maximum height exceeds `vari_cutoff` (5.0).
         For 150-450 bp runs: split into all contiguous above-median sub-windows
         of width 50-150 bp whose maximum height exceeds `vari_cutoff`.

    Returns `(peaks_df, adjusted)` where `peaks_df` provides both the legacy
    `metrics.py` columns (`start`, `end`, `midpoint`, `width`, `score`, `max_height`)
    and full Snyder BED8 / TSS-relative columns (`chrom`, `chromStart`, `chromEnd`,
    `bed_score`, `thickStart`, `thickEnd`, `rel_start`, `rel_end`, `rel_center`).
    """
    pos_arr = np.asarray(positions, dtype=np.int64)
    wps_arr = np.asarray(wps, dtype=np.float64)
    cols = [
        "start", "end", "midpoint", "width", "score", "max_height",
        "chrom", "chromStart", "chromEnd", "bed_score", "thickStart", "thickEnd",
        "region_uid", "expr_stratum", "gene_strand", "tss",
        "rel_start", "rel_end", "rel_center",
    ]
    if len(wps_arr) == 0 or len(pos_arr) == 0:
        return pd.DataFrame(columns=cols), np.asarray([], dtype=np.float64)

    rstart = int(pos_arr[0])
    rend = int(pos_arr[-1])
    calls, adjusted = call_peaks_region(
        raw_wps_genomic=wps_arr,
        chrom=str(chrom),
        rstart=rstart,
        rend=rend,
        tss=tss,
        gene_strand=gene_strand,
        orientation=orientation,
        region_uid=region_uid,
        expr_stratum=expr_stratum,
        window_size=median_window,
        smoother=smoother,
        sgf_window=smooth_window,
        sgf_order=polyorder,
        min_len=min_len,
        max_len=max_len,
        vari_cutoff=vari_cutoff,
        max_gap_step=max_gap,
        valid_chroms=None,
    )
    if not calls:
        return pd.DataFrame(columns=cols), adjusted

    rows = []
    for pk in calls:
        rows.append(
            {
                "start": int(pk["chromStart"]),
                "end": int(pk["chromEnd"] - 1),
                "midpoint": int(pk["thickStart"]),
                "width": int(pk["width"]),
                "score": float(pk["peak_sum"]),
                "max_height": float(pk["peak_score"]),
                "chrom": pk["chrom"],
                "chromStart": int(pk["chromStart"]),
                "chromEnd": int(pk["chromEnd"]),
                "bed_score": int(pk["score"]),
                "thickStart": int(pk["thickStart"]),
                "thickEnd": int(pk["thickEnd"]),
                "region_uid": pk["region_uid"],
                "expr_stratum": pk["expr_stratum"],
                "gene_strand": pk["gene_strand"],
                "tss": int(pk["tss"]),
                "rel_start": int(pk["rel_start"]),
                "rel_end": int(pk["rel_end"]),
                "rel_center": int(pk["rel_center"]),
            }
        )
    return pd.DataFrame(rows, columns=cols), adjusted

# ============================================================================
# 1. LENGTH-BASED (len_*)
# ============================================================================

def length_features(frag_df):
    lens = frag_df["frag_len"].values.astype(float)
    hist, edges = np.histogram(lens, bins=np.arange(0, 500, 5))
    mode = edges[np.argmax(hist)] + 2.5 if hist.sum() > 0 else np.nan
    short = np.sum((lens >= 100) & (lens <= 150))
    long_ = np.sum((lens >= 151) & (lens <= 220))
    fsr = short / long_ if long_ > 0 else np.nan  # DELFI-style short:long ratio
    # Fragment-length entropy (normalized Shannon entropy of the length
    # distribution, 50-405 bp in 10-bp bins, divided by log2(K_total)).
    # Same quantity as ent_fragment_length in entropy_features(); exposed
    # here as len_entropy so the length family carries its own entropy.
    len_hist, _ = np.histogram(lens, bins=np.arange(50, 405, 10))
    len_entropy = _entropy01(len_hist)
    return {
        "len_mean": float(np.mean(lens)),
        "len_median": float(np.median(lens)),
        "len_mode": float(mode),
        "len_fsr": float(fsr),
        "len_entropy": float(len_entropy),
    }


# ============================================================================
# 2. MOTIF-BASED (motif_*)
# ============================================================================

def extract_end_motifs(sub_df, region_seq, seq_start, k=END_MOTIF_K, separate=False):
    """Pooled (separate=False) or (five_prime, three_prime) split (separate=True)
    end-motif lists. 5' = k-mer at frag_start; 3' = revcomp of k-mer ending at
    frag_end (both are independent nuclease cuts on a blunt double-stranded
    fragment)."""
    five, three = [], []
    L = len(region_seq)
    for s, e in zip(sub_df["frag_start"].values.astype(int), sub_df["frag_end"].values.astype(int)):
        s_rel, e_rel = s - seq_start, e - seq_start
        # 5' k-mer occupies [s_rel, s_rel + k); valid iff s_rel + k <= L,
        # i.e. s_rel <= L - k (inclusive -- the last valid position counts).
        if 0 <= s_rel <= L - k:
            five.append(region_seq[s_rel:s_rel + k])
        if k <= e_rel <= L:
            three.append(revcomp(region_seq[e_rel - k:e_rel]))
    return (five, three) if separate else five + three


def motif_frequency_vector(motifs, k=END_MOTIF_K):
    all_kmers = ["".join(p) for p in product("ACGT", repeat=k)]
    counts = {km: 0 for km in all_kmers}

    for m in motifs:
        if len(m) != k:
            continue
        # Uppercase soft-masked FASTA bases (a/c/g/t) and skip any motif
        # containing a non-ACGT base (N or IUPAC codes R/Y/S/W/K/M/B/D/H/V).
        m_up = m.upper()
        if any(base not in "ACGT" for base in m_up):
            continue
        counts[m_up] += 1

    total = sum(counts.values())
    if total == 0:
        return all_kmers, np.full(len(all_kmers), np.nan)

    freqs = np.array(
        [counts[km] / total for km in all_kmers],
        dtype=float,
    )
    return all_kmers, freqs


def motif_diversity_score(motifs, k=END_MOTIF_K):
    """
    Motif diversity score (MDS) following Jiang et al. 2020.

    MDS = -sum(P_i * log2(P_i)) / log2(256)

    where P_i is the observed frequency of each of the 256 possible
    4-mer end motifs.
    """
    _, freqs = motif_frequency_vector(motifs, k=k)

    if np.all(np.isnan(freqs)):
        return np.nan

    positive = freqs[freqs > 0]

    entropy = -np.sum(positive * np.log2(positive))
    max_entropy = np.log2(4 ** k)  # log2(256) for k=4

    return float(entropy / max_entropy)

def js_divergence(p, q):
    p = np.asarray(p) + 1e-12
    q = np.asarray(q) + 1e-12
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * _scipy_entropy(p, m, base=2) + 0.5 * _scipy_entropy(q, m, base=2))


def _preferred_end_fraction_single(starts, ends_incl, region_start, region_end, p_threshold=0.01):
    """Poisson-enrichment preferred-end fraction for one replicate.

    Endpoints are both fragment ends: 5' = frag_start, 3' = frag_end - 1
    (last covered base for 0-based half-open intervals). Only endpoints
    inside [region_start, region_end) are counted. Under a uniform null,
    the per-position count is Poisson(lambda) with lambda = N_ends / L.
    A position is 'preferred' if P(X >= c | lambda) < p_threshold
    (Chan et al., PNAS 2016; Jiang et al., PNAS 2018). The fraction is
    the share of endpoints falling at preferred positions.
    """
    starts = np.asarray(starts, dtype=np.int64)
    ends_incl = np.asarray(ends_incl, dtype=np.int64)
    if region_start is not None and region_end is not None:
        L = int(region_end) - int(region_start)
        if L <= 0:
            return np.nan
        keep_s = (starts >= int(region_start)) & (starts < int(region_end))
        keep_e = (ends_incl >= int(region_start)) & (ends_incl < int(region_end))
        ends = np.concatenate([starts[keep_s], ends_incl[keep_e]])
    else:
        ends = np.concatenate([starts, ends_incl])
        if len(ends) == 0:
            return np.nan
        L = int(ends.max() - ends.min() + 1)
        if L <= 0:
            return np.nan
    n_ends = len(ends)
    if n_ends == 0:
        return np.nan
    lam = n_ends / float(L)
    # Per-position counts.
    _, counts = np.unique(ends, return_counts=True)
    # Poisson survival P(X >= c) = sf(c - 1).
    pvals = _scipy_poisson.sf(counts - 1, lam)
    preferred_counts = counts[pvals < p_threshold]
    return float(preferred_counts.sum() / n_ends)


def preferred_end_fraction(frag_df, region_start=None, region_end=None, p_threshold=0.01):
    """Fraction of fragment endpoints at Poisson-enriched 'preferred' positions.

    POSITION-based (not sequence-based) measure of non-random cutting
    ('preferred ends' in the fragmentomics literature), independent of the
    sequence-motif metrics above. Unlike a raw `count >= 2` rule (which is
    confounded by sequencing depth), a position is preferred only if its
    endpoint count is enriched at p < 0.01 under a uniform Poisson null
    (lambda = N_ends / region_length), evaluated across BOTH ends
    (frag_start and frag_end - 1). When a `rep` column is present the
    fraction is computed per replicate and averaged (matching
    `calculate_coverage` / `calculate_wps` replicate averaging), so pooling
    replicates does not inflate counts.
    """
    if frag_df is None or len(frag_df) == 0:
        return np.nan
    starts_all = frag_df["frag_start"].to_numpy(dtype=np.int64)
    ends_all = frag_df["frag_end"].to_numpy(dtype=np.int64) - 1  # last covered base
    if "rep" in frag_df.columns:
        reps = frag_df["rep"].to_numpy()
        uniq = pd.unique(reps[~pd.isna(reps)]) if len(reps) else []
        if len(uniq) > 1:
            vals = []
            for r in uniq:
                m = reps == r
                v = _preferred_end_fraction_single(
                    starts_all[m], ends_all[m], region_start, region_end, p_threshold
                )
                if np.isfinite(v):
                    vals.append(v)
            return float(np.mean(vals)) if vals else np.nan
    return _preferred_end_fraction_single(
        starts_all, ends_all, region_start, region_end, p_threshold
    )


def motif_features(frag_df, region_seq, region_start, region_end=None):
    """Motif metrics: MDS (Jiang et al., Cancer Discovery 2020) and the
    Poisson-enrichment preferred-end fraction (Chan et al., PNAS 2016).

    The former 5'-vs-3' JS-divergence asymmetry (`motif_end_asymmetry`)
    is removed: it compared Watson vs Crick 5' ends (not 5' vs 3' ends),
    ignored gene strand, and had huge shot noise at N ~ 100 fragments.
    """
    if region_seq is None or len(frag_df) < 10:
        return {
            "motif_mds": np.nan,
            "motif_preferred_end_frac": preferred_end_fraction(
                frag_df, region_start=region_start, region_end=region_end
            ),
        }

    five, three = extract_end_motifs(
        frag_df,
        region_seq,
        region_start,
        separate=True,
    )

    out = {
        "motif_preferred_end_frac": preferred_end_fraction(
            frag_df, region_start=region_start, region_end=region_end
        )
    }

    pooled = five + three

    if len(pooled) >= 10:
        out["motif_mds"] = motif_diversity_score(pooled)
    else:
        out["motif_mds"] = np.nan

    return out


# ============================================================================
# 3. NUCLEOSOMAL PATTERN -- WPS-derived (nucw_*, kept for continuity)
# ============================================================================

def periodogram_curve(adjusted_signal, nrl_band=(100, 250)):
    """Periods + power for plotting -- whole-trace periodogram exposed
    separately so plotting code doesn't need to duplicate call_wps_regions."""
    freqs, power = periodogram(adjusted_signal, fs=1.0, detrend="constant")
    freqs, power = freqs[1:], power[1:]
    return 1.0 / freqs, power


# ============================================================================
# 3c. NUCLEOSOMAL PATTERN -- sliding-window FFT (fft_*), Snyder et al. 2016 style
# ============================================================================
#
# Snyder et al. 2016 (Cell) didn't FFT a whole locus in one shot -- they slid
# a short window along the signal, FFT'd each window, and tracked how
# nucleosome-band spectral power (and the dominant period within it) moves
# across the region. That's what exposes local phasing -- e.g. a sharply
# periodic array flanking the TSS collapsing into a flat NDR right at the
# TSS -- which a single whole-region periodogram
# averages away. This is deliberately redundant with nucw_* (Welch/
# scipy.signal.periodogram on the whole trace) and nucn_autocorr_nrl
# (autocorrelation of raw coverage): three independent estimators of the
# same ~147-200bp periodicity, useful to cross-check against each other,
# and fft_* additionally gives you the positional TRACE for plotting
# (a mini Snyder-style spectrogram), not just a scalar.

FFT_WINDOW = 800      # bp, per-window FFT size (~4 nucleosomes; >= 3-4 periods
                      # so the NRL band is resolved -- a 200-bp window has
                      # < 1 period after Hamming tapering and only 2 RFFT
                      # bins in [100, 250] bp, forcing periods to snap to
                      # 100/200 bp)
FFT_STEP = 20         # bp, slide step
FFT_NRL_BAND = (100, 250)  # bp period band counted as "nucleosomal" power
FFT_NFFT = 4096       # zero-padding length for fine period interpolation


def fft_windowed_periodicity(signal, window=FFT_WINDOW, step=FFT_STEP,
                              nrl_band=FFT_NRL_BAND, n_fft=FFT_NFFT):
    """Slide a Hamming-windowed FFT along `signal` (adjusted-WPS or raw
    coverage, detrended). Returns:
        centers        -- bp index (into `signal`) of each window's center
        dom_period     -- dominant period (bp) in each window, restricted
                           to `nrl_band` (NaN if window too short / flat)
        band_power     -- fraction of each window's spectral power falling
                           in `nrl_band`, i.e. local "how nucleosome-like is
                           this stretch" -- this is the trace to plot as a
                           Snyder-style periodicity track along the region.

    The window is zero-padded to `n_fft` (4096) for fine period
    interpolation, and the dominant period is the band-restricted argmax
    (unrestricted argmax is hijacked by broad NDR trends at long periods).
    """
    x = np.asarray(signal, dtype=float)
    n = len(x)
    centers, dom_period, band_power = [], [], []
    if n < window:
        return np.array([]), np.array([]), np.array([])
    win = np.hamming(window)
    for start in range(0, n - window + 1, step):
        seg = x[start:start + window]
        seg = seg - seg.mean()
        if np.std(seg) == 0:
            centers.append(start + window // 2)
            dom_period.append(np.nan)
            band_power.append(0.0)
            continue
        spec = np.fft.rfft(seg * win, n=n_fft)
        power = np.abs(spec) ** 2
        freqs = np.fft.rfftfreq(n_fft, d=1.0)
        # drop DC (freq=0)
        power, freqs = power[1:], freqs[1:]
        periods = 1.0 / freqs
        total = power.sum() + 1e-12
        band_mask = (periods >= nrl_band[0]) & (periods <= nrl_band[1])
        centers.append(start + window // 2)
        if np.any(band_mask):
            band_idx = np.where(band_mask)[0]
            best = band_idx[int(np.argmax(power[band_mask]))]
            dom_period.append(float(periods[best]))
        else:
            dom_period.append(np.nan)
        band_power.append(float(power[band_mask].sum() / total))
    return np.array(centers), np.array(dom_period), np.array(band_power)


def fft_features(adjusted_wps, nrl_band=FFT_NRL_BAND):
    """Scalar summary of the sliding-window FFT trace, for the modeling
    table. Keeps the single important FFT scalar, `fft_dominant_period`
    (whole-trace NRL estimate, band-restricted to `nrl_band`); the former
    mean/max band power and period-stability scalars are removed as
    redundant with the trace. `_fft_trace` (prefixed) is only meant for
    plotting, mirroring how compute_comparison() exposes raw curves --
    don't put it through bounded_diff."""
    centers, dom_period, band_power = fft_windowed_periodicity(adjusted_wps, nrl_band=nrl_band)
    if len(band_power) == 0 or np.all(np.isnan(dom_period)):
        return {
            "fft_dominant_period": np.nan,
        }, (centers, dom_period, band_power)
    # Region-level dominant period: FFT of the whole trace (not windowed),
    # band-restricted so broad NDR trends cannot hijack the argmax.
    x = np.asarray(adjusted_wps, dtype=float)
    x = x - x.mean()
    if np.std(x) > 0:
        n_fft = max(8192, int(2 ** np.ceil(np.log2(len(x)))))
        spec = np.fft.rfft(x * np.hamming(len(x)), n=n_fft)
        power = np.abs(spec) ** 2
        freqs = np.fft.rfftfreq(n_fft, d=1.0)
        power, freqs = power[1:], freqs[1:]
        periods = 1.0 / freqs
        band_mask = (periods >= nrl_band[0]) & (periods <= nrl_band[1])
        if np.any(band_mask):
            band_idx = np.where(band_mask)[0]
            best = band_idx[int(np.argmax(power[band_mask]))]
            dominant_period = float(periods[best])
        else:
            dominant_period = np.nan
    else:
        dominant_period = np.nan
    return {
        "fft_dominant_period": dominant_period,
    }, (centers, dom_period, band_power)

def wps_pattern_features(positions, wps, tss_position=None, gene_strand="+", **peak_kwargs):
    """Scalar nucleosomal pattern feature derived from Snyder locally-adjusted
    L-WPS: `nucw_ndr`, the TSS nucleosome-depleted region (NDR) depth.

    NDR depth is the TSS-localized, strand-aware minimum of the adjusted WPS
    in the Ulz et al. (Nat Genet 2016) window [-150, +50) relative to the
    TSS, normalized by the global peak height:

        nucw_ndr = -min(adjusted in TSS window) / max(adjusted)

    For the '+' strand the window is genomic [TSS-150, TSS+50); for the
    '-' strand it is mirrored to genomic [TSS-50, TSS+150) so that
    TSS-oriented coordinates are preserved. The former global-minimum
    version (min over all ~4 kb, hard-clipped at 1.0) and the redundant
    whole-trace periodogram scalars (`nucw_dominant_period`,
    `nucw_nrl_power` -- unrestricted argmax hijacked by NDR trends and a
    150-200 bp band that clipped 195-210 bp heterochromatin spacing) are
    removed; periodicity is covered by `fft_dominant_period` and
    `nucn_autocorr_nrl`.
    """
    _peaks_df, adjusted = call_wps_regions(positions, wps, **peak_kwargs)
    if len(adjusted) == 0:
        return {"nucw_ndr": np.nan}, adjusted
    peak_height = float(adjusted.max()) if adjusted.max() > 0 else np.nan
    if not np.isfinite(peak_height) or peak_height <= 0:
        return {"nucw_ndr": np.nan}, adjusted
    pos_arr = np.asarray(positions, dtype=np.int64)
    if tss_position is None:
        tss = int(pos_arr[len(pos_arr) // 2]) if len(pos_arr) else 0
    else:
        tss = int(tss_position)
    if gene_strand == "-":
        win_lo, win_hi = tss - 50, tss + 150  # mirrored [-150, +50)
    else:
        win_lo, win_hi = tss - 150, tss + 50
    mask = (pos_arr >= win_lo) & (pos_arr < win_hi)
    if not np.any(mask):
        return {"nucw_ndr": np.nan}, adjusted
    window_min = float(np.min(adjusted[mask]))
    ndr = max(0.0, -window_min / peak_height) if window_min < 0 else 0.0
    return {"nucw_ndr": float(ndr)}, adjusted

# ============================================================================
# 3b. NUCLEOSOMAL PATTERN -- NOT derived from WPS (nucn_*)
# ============================================================================

def autocorrelation_nrl(coverage, min_lag=100, max_lag=250, detrend_window=350):
    """Nucleosome repeat length from the autocorrelation of RAW coverage
    (not the WPS spanning-minus-endpoint transform) -- an independent
    estimator of the same ~147-200 bp periodicity, useful as a cross-check
    that doesn't share WPS's assumptions/artifacts.

    The coverage is high-pass detrended by subtracting a centered 350-bp
    running mean first: without detrending the broad TSS NDR trough pins
    the argmax to the smallest lag (100 bp). Autocorrelation uses the
    unbiased N/(N-lag) normalization so lag 0 = 1.0 without the biased
    /N decay.
    """
    x = np.asarray(coverage, dtype=float)
    if len(x) <= max_lag or np.std(x) == 0:
        return np.nan, np.nan
    if detrend_window and detrend_window > 1 and len(x) > detrend_window:
        x = x - running(x, detrend_window)
    x = x - x.mean()
    if np.std(x) == 0:
        return np.nan, np.nan
    full = np.correlate(x, x, mode="full")
    mid = len(full) // 2
    n = len(x)
    ac_biased = full[mid:] / full[mid]  # biased (divide by N)
    lags = np.arange(len(ac_biased))
    # Unbiased correction: autocov(lag) = full[mid+lag] / (N - lag),
    # normalized by autocov(0) = full[mid] / N.
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.where(lags < n, n / np.maximum(n - lags, 1), 1.0)
    ac = ac_biased * corr
    ac[0] = 1.0
    lo, hi = min_lag, min(max_lag, len(ac) - 1)
    if hi <= lo:
        return np.nan, np.nan
    window = ac[lo:hi + 1]
    best_lag = int(lo + np.argmax(window))
    return float(best_lag), float(ac[best_lag])


def dyad_positioning_entropy(frag_df, region_start, region_end, bin_width=10):
    """Shannon entropy of mononucleosomal fragment-MIDPOINT positions, binned.

    Only 120-200 bp fragments (mononucleosomal) are used, so the entropy
    measures dyad positioning rather than a mixture of mono-/di-/sub-
    nucleosomal centers. Low entropy = sharply positioned dyads; high
    entropy = diffuse/random. Returns NaN if no mononucleosomal fragments
    overlap the region. (Standalone utility; not in the default scalar
    table -- see `nucn_features`.)
    """
    if frag_df is None or len(frag_df) == 0:
        return np.nan
    if "frag_len" in frag_df.columns:
        lens = frag_df["frag_len"].to_numpy(dtype=float)
    else:
        lens = (
            frag_df["frag_end"].to_numpy(dtype=float)
            - frag_df["frag_start"].to_numpy(dtype=float)
        )
    keep = (lens >= 120) & (lens <= 200)
    if not np.any(keep):
        return np.nan
    sub = frag_df[keep]
    mids = (sub["frag_start"].values + sub["frag_end"].values) / 2.0
    n_bins = max(1, int((region_end - region_start) / bin_width))
    counts, _ = np.histogram(mids, bins=n_bins, range=(region_start, region_end))
    return _entropy01(counts)

def ndr_score_from_coverage(coverage, region_start, region_end, strand="+", tss_position=None):
    """
    TSS NDR relative-coverage score (Ulz et al., Nat Genet 2016).

    Method:
    1) Define TSS as midpoint of [region_start, region_end) (requires 4000-bp
       region) unless `tss_position` is given.
    2) Compute mean coverage in the TSS-oriented NDR window [-150, +50).
       For strand '+': genomic [TSS-150, TSS+50). For strand '-': mirrored
       to genomic [TSS-50, TSS+150) so the asymmetric window is preserved
       in transcriptional orientation.
    3) Compute mean coverage in flanking windows:
       [-2000, -1000) and [+1000, +2000) relative to TSS (symmetric, so
       strand-independent).
    4) Normalize NDR mean coverage by flanking mean coverage.

    Accepts both half-open (`region_end - region_start`) and inclusive
    (`region_end - region_start + 1`, returned by `calculate_coverage`) arrays.
    Standalone utility; not in the default scalar table (see `nucn_features`).
    """
    cov = np.asarray(coverage, dtype=float)
    expected_half_open = int(region_end) - int(region_start)
    if expected_half_open != 4000:
        return np.nan
    if len(cov) == expected_half_open:
        positions = np.arange(int(region_start), int(region_end))
    elif len(cov) == expected_half_open + 1:
        positions = np.arange(int(region_start), int(region_end) + 1)
    else:
        return np.nan

    tss = int(tss_position) if tss_position is not None else (region_start + region_end) // 2

    if strand == "-":
        ndr_mask = (positions >= (tss - 50)) & (positions < (tss + 150))
    else:
        ndr_mask = (positions >= (tss - 150)) & (positions < (tss + 50))
    flank_left = (positions >= (tss - 2000)) & (positions < (tss - 1000))
    flank_right = (positions >= (tss + 1000)) & (positions < (tss + 2000))
    flank_mask = flank_left | flank_right

    if not np.any(ndr_mask) or not np.any(flank_mask):
        return np.nan

    flank_mean = float(np.mean(cov[flank_mask]))
    if flank_mean <= 0:
        return np.nan

    ndr_mean = float(np.mean(cov[ndr_mask]))
    return float(ndr_mean / flank_mean)

def calculate_nfs(
    frag_df,
    region_start,
    region_end,
    window_size=35,
    step=5,
):
    """
    Nucleosome Footprint Score (NFS).

    For each 35-bp window, tiled every 5 bp:

        NFS(x) =
            number of fragments spanning the window
            -
            number of fragments with an endpoint inside the window

    Returns the complete NFS profile, rather than collapsing it into an
    arbitrary scalar.
    """
    starts = frag_df["frag_start"].values.astype(np.int64)
    ends = frag_df["frag_end"].values.astype(np.int64)

    half = window_size // 2

    centers = np.arange(
        region_start + half,
        region_end - half + 1,
        step,
        dtype=np.int64,
    )

    nfs = np.zeros(len(centers), dtype=np.int64)

    for i, center in enumerate(centers):
        left = center - half
        right = left + window_size

        # Fragments completely spanning the 35-bp window.
        spanning = np.sum(
            (starts <= left) &
            (ends >= right)
        )

        # Fragments with either endpoint inside the window [left, right).
        # frag_end is half-open (exclusive), so the last covered base is
        # ends - 1; the 3' endpoint is inside iff ends - 1 in [left, right),
        # i.e. (ends > left) & (ends <= right).
        endpoint_in_window = np.sum(
            (
                (starts >= left) &
                (starts < right)
            ) |
            (
                (ends > left) &
                (ends <= right)
            )
        )

        nfs[i] = spanning - endpoint_in_window

    return centers, nfs

def nucn_features(frag_df, region_start, region_end, coverage):
    """Non-WPS nucleosomal scalar: `nucn_autocorr_nrl`, the nucleosome
    repeat length from detrended coverage autocorrelation (Valouev et al.,
    Nature 2011). The former autocorrelation-strength and dyad-entropy
    scalars are removed as redundant/noisy; `dyad_positioning_entropy`
    (mononucleosomal-filtered) and `ndr_score_from_coverage` (strand-aware)
    remain available as standalone utilities.
    """
    lag, _strength = autocorrelation_nrl(coverage)
    return {
        "nucn_autocorr_nrl": lag,
    }


# ============================================================================
# 4. ENTROPY (ent_*)
# ============================================================================

def _tss_window_lengths(frag_df, region_start, region_end, tss_position=None,
                        window_flank=1000):
    """Return 100--300 bp fragment lengths fully contained in a TSS window.

    EPIC-seq defines the target promoter window as TSS +/- 1 kb (2 kb total).
    `region_start`/`region_end` may describe a wider interval, such as a 4-kb
    region centered on the TSS; only the central +/-1-kb interval is used.
    If `tss_position` is omitted, the midpoint of the supplied interval is
    assumed to be the TSS. Coordinates follow BED-like half-open intervals.
    """
    region_start, region_end = int(region_start), int(region_end)
    tss = (region_start + region_end) // 2 if tss_position is None else int(tss_position)
    win_start, win_end = tss - window_flank, tss + window_flank

    # Do not silently calculate a partial-window entropy.
    if region_start > win_start or region_end < win_end:
        return np.array([], dtype=np.int64)

    starts = frag_df["frag_start"].to_numpy(dtype=np.int64)
    ends = frag_df["frag_end"].to_numpy(dtype=np.int64)
    valid = (
        (starts >= win_start) & (ends <= win_end) &
        (ends > starts) &
        ((ends - starts) >= 100) & ((ends - starts) <= 300)
    )
    return (ends[valid] - starts[valid]).astype(np.int64)


def _length_histogram_100_300(lengths):
    """Counts for all 201 integer length bins from 100 through 300 bp."""
    lengths = np.asarray(lengths, dtype=np.int64)
    lengths = lengths[(lengths >= 100) & (lengths <= 300)]
    if lengths.size == 0:
        return np.zeros(201, dtype=np.int64)
    return np.bincount(lengths - 100, minlength=201)[:201]


def _shannon_from_counts(counts):
    counts = np.asarray(counts, dtype=float)
    total = counts.sum()
    if total <= 0:
        return np.nan
    probs = counts / total
    positive = probs > 0
    return float(-np.sum(probs[positive] * np.log2(probs[positive])))


def _smooth_counts_5bp(counts, ww=5):
    """5-bp centered rolling mean of a length histogram (EPIC-seq ww=5).

    Applied to background and control histograms before forming the
    Dirichlet prior / control entropies, matching Stanford's
    `epicseq_sidefuncs.R` background smoothing.
    """
    counts = np.asarray(counts, dtype=float)
    if len(counts) == 0 or ww <= 1:
        return counts
    return pd.Series(counts).rolling(ww, center=True, min_periods=1).mean().to_numpy()


def pfe_entropy(
    frag_df,
    region_start,
    region_end,
    *,
    background_lengths=None,
    control_length_sets=None,
    tss_position=None,
    n_draws=2000,
    alpha0=20.0,
    rng=None,
):
    """Calculate EPIC-seq-style promoter fragmentation entropy (PFE),
    following Stanford's `epicseq_sidefuncs.R` (Esfahani et al., Nat
    Biotechnol 2022).

    The target uses fragments of length 100--300 bp for which *both* fragment
    endpoints lie in the TSS +/- 1-kb window. Full PFE additionally requires a
    sample-wide background length distribution and five control length sets:

    * `background_lengths`: fragment lengths pooled from the sample's distal
      TSS-flanking background windows (TSS -1000 to -750 bp and TSS +750 to
      +1000 bp across eligible promoters). These define a Dirichlet prior with
      total concentration `alpha0` (20 in EPIC-seq).
    * `control_length_sets`: five arrays of lengths from five background
      control gene sets, each prepared using the same 100--300 bp and
      both-endpoints-in-window filters.

    Background and control histograms are 5-bp rolling-mean smoothed
    (ww=5). The Dirichlet posterior is
    `updatedalpha = 1 + (distfull * 20 + counts)` (1+ base pseudocount).
    The target entropy is taken at the posterior mean, and each control
    probability is the analytical Gamma CDF
    `P(k < ent_target/ent_control - 1)` with k ~ Gamma(shape=0.5, rate=1),
    i.e. `gamma.cdf(ent_target/ent_control - 1, a=0.5, scale=1)`.
    PFE is the mean of the five control probabilities, in [0, 1]
    (clipped to [1e-5, 1-1e-5] as in EPIC-seq).

    `n_draws` / `rng` are retained for backward compatibility but ignored
    (the analytical CDF replaces stochastic Dirichlet/Gamma draws).

    If the background distribution or exactly five control sets are not
    supplied, this returns NaN rather than mislabel raw local Shannon entropy
    as the fully normalized EPIC-seq PFE. See `ent_pfe_local_entropy` for that
    raw local component. The caller is responsible for constructing the
    sample-specific distal background and random control gene sets.
    """
    del n_draws, rng  # analytical CDF; kept for signature compatibility
    if alpha0 <= 0:
        raise ValueError("alpha0 must be positive")
    target_lengths = _tss_window_lengths(
        frag_df, region_start, region_end, tss_position=tss_position
    )
    target_counts = _length_histogram_100_300(target_lengths)
    if target_counts.sum() == 0:
        return np.nan

    if background_lengths is None or control_length_sets is None:
        return np.nan
    if len(control_length_sets) != 5:
        return np.nan

    background_counts = _smooth_counts_5bp(_length_histogram_100_300(background_lengths))
    if background_counts.sum() == 0:
        return np.nan

    control_entropies = []
    for lengths in control_length_sets:
        counts = _smooth_counts_5bp(_length_histogram_100_300(lengths))
        entropy = _shannon_from_counts(counts)
        if not np.isfinite(entropy):
            return np.nan
        control_entropies.append(entropy)
    control_entropies = np.asarray(control_entropies, dtype=float)

    # EPIC-seq: updatedalpha = 1 + (distfull * 20 + counts).
    bg_probs = background_counts.astype(float) / background_counts.sum()
    prior = alpha0 * bg_probs
    posterior = 1.0 + prior + target_counts.astype(float)
    posterior_probs = posterior / posterior.sum()
    target_entropy = _shannon_from_counts(posterior_probs * posterior.sum())
    if not np.isfinite(target_entropy):
        return np.nan

    # Analytical P(k < ent_target/ent_control - 1), k ~ Gamma(0.5, rate=1).
    probs = []
    for base_ent in control_entropies:
        if base_ent <= 0:
            probs.append(0.0)
            continue
        ratio = target_entropy / base_ent - 1.0
        if ratio <= 0:
            probs.append(0.0)
        else:
            probs.append(float(_scipy_gamma.cdf(ratio, a=0.5, scale=1.0)))
    pfe = float(np.mean(probs)) if probs else np.nan
    return float(np.clip(pfe, 1e-5, 1.0 - 1e-5))


def entropy_features(
    frag_df,
    coverage,
    region_start,
    region_end,
    *,
    pfe_background_lengths=None,
    pfe_control_length_sets=None,
    tss_position=None,
    pfe_rng=None,
):
    """Entropy-based metrics.

    `ent_pfe` is the background-normalized EPIC-seq-style PFE and is NaN
    unless the sample-specific background and five control sets are provided.
    `ent_pfe_local_entropy` is the unnormalized Shannon entropy component
    (bits) for the correctly filtered TSS +/-1-kb window. `ent_coverage` is
    normalized Shannon entropy of the per-base coverage distribution.
    """
    hist, _ = np.histogram(
        frag_df["frag_len"].values,
        bins=np.arange(50, 405, 10),
    )
    fragment_length_entropy = _entropy01(hist)

    local_lengths = _tss_window_lengths(
        frag_df, region_start, region_end, tss_position=tss_position
    )
    local_entropy = _shannon_from_counts(_length_histogram_100_300(local_lengths))
    pfe = pfe_entropy(
        frag_df,
        region_start,
        region_end,
        background_lengths=pfe_background_lengths,
        control_length_sets=pfe_control_length_sets,
        tss_position=tss_position,
        rng=pfe_rng,
    )

    cov = coverage.astype(float)
    cov_ent = _entropy01(cov) if cov.sum() > 0 else np.nan

    return {
        "ent_pfe": pfe,
        "ent_pfe_local_entropy": local_entropy,
        "ent_fragment_length": fragment_length_entropy,
        "ent_coverage": cov_ent,
    }

# ============================================================================
# 5. DISPERSION (disp_*)
# ============================================================================

def dispersion_features(
    frag_df,
    coverage,
    region_start,
    region_end,
    endpoint_x=0.5,
    endpoint_window=10,
):
    """
    Fragment dispersion metrics.

    FDI follows Wang et al.:
        FDI = EDI * std(coverage)

    EDI:
        EDI = mean(x ** m_j)

    where:
        x   = endpoint dispersion parameter (default 0.5)
        m_j = number of fragment endpoints within +/- endpoint_window bp
              of endpoint j (default +/-10 bp)

    The paper computes std(coverage) using MATLAB's std function,
    so ddof=1 is used here to match MATLAB's sample standard deviation.
    Fragment-length dispersion uses the same ddof=1 for consistency.

    EDI endpoints are both fragment ends (frag_start and frag_end - 1,
    the last covered base for half-open intervals), restricted to
    [region_start, region_end). When a `rep` column is present EDI is
    computed per replicate and averaged (matching `calculate_coverage`
    replicate averaging), so pooling replicates does not inflate m_j
    (0.5**m_j decays exponentially with N).
    """
    lens = frag_df["frag_len"].values.astype(float)

    # ------------------------------------------------------------------------
    # Fragment-length dispersion metrics (ddof=1, consistent with coverage)
    # ------------------------------------------------------------------------
    mean_len = np.mean(lens) if len(lens) else np.nan
    if len(lens) > 1 and mean_len > 0:
        length_cv = float(np.std(lens, ddof=1) / mean_len)
        length_index = float(np.var(lens, ddof=1) / mean_len)
    else:
        length_cv = np.nan
        length_index = np.nan

    # ------------------------------------------------------------------------
    # Endpoint Dispersed Index (EDI)
    # ------------------------------------------------------------------------
    def _edi_single(starts, ends_incl):
        starts = np.asarray(starts, dtype=float)
        ends_incl = np.asarray(ends_incl, dtype=float)
        keep_s = (starts >= region_start) & (starts < region_end)
        keep_e = (ends_incl >= region_start) & (ends_incl < region_end)
        all_ends = np.concatenate([starts[keep_s], ends_incl[keep_e]])
        if len(all_ends) == 0:
            return np.nan
        sorted_ends = np.sort(all_ends)
        left = np.searchsorted(
            sorted_ends,
            sorted_ends - endpoint_window,
            side="left",
        )
        right = np.searchsorted(
            sorted_ends,
            sorted_ends + endpoint_window,
            side="right",
        )
        m_j = right - left
        return float(np.mean(endpoint_x ** m_j))

    starts_all = frag_df["frag_start"].to_numpy(dtype=np.int64)
    ends_all = frag_df["frag_end"].to_numpy(dtype=np.int64) - 1
    if "rep" in frag_df.columns:
        reps = frag_df["rep"].to_numpy()
        uniq = pd.unique(reps[~pd.isna(reps)]) if len(reps) else []
        if len(uniq) > 1:
            vals = []
            for r in uniq:
                m = reps == r
                v = _edi_single(starts_all[m], ends_all[m])
                if np.isfinite(v):
                    vals.append(v)
            edi = float(np.mean(vals)) if vals else np.nan
        else:
            edi = _edi_single(starts_all, ends_all)
    else:
        edi = _edi_single(starts_all, ends_all)

    # ------------------------------------------------------------------------
    # Coverage variation
    # ------------------------------------------------------------------------
    cov = coverage.astype(float)

    if len(cov) > 1:
        # Match MATLAB std(), which uses sample SD (N-1 denominator).
        coverage_sd = float(np.std(cov, ddof=1))
    else:
        coverage_sd = np.nan

    # ------------------------------------------------------------------------
    # Fragment Dispersity Index (FDI)
    # ------------------------------------------------------------------------
    fdi = (
        edi * coverage_sd
        if not (np.isnan(edi) or np.isnan(coverage_sd))
        else np.nan
    )

    return {
        "disp_length_cv": length_cv,
        "disp_length_index": length_index,

        # Wang et al. FDI components
        "disp_edi": edi,
        "disp_coverage_sd": coverage_sd,
        "disp_fdi": fdi,
    }

# ============================================================================
# TOP-LEVEL: single-fragment-set feature extraction ("stats for modeling")
# ============================================================================

SCALAR_METRIC_KEYS = None  # populated on first call to extract_locus_features

def extract_locus_features(
    frag_df,
    region_start,
    region_end,
    genome_seq=None,
    window_size=WINDOW_SIZE,
    *,
    wps_mode="L",
    pfe_background_lengths=None,
    pfe_control_length_sets=None,
    tss_position=None,
    pfe_rng=None,
    gene_strand="+",
):
    """Flat dict of every scalar metric across all 6 categories, for ONE
    fragment set. Works on real data, simulated data, or both -- this is
    the function to loop over regions/samples with to build a modeling table.

    Uses exact Snyder L-WPS (`calculate_wps(..., mode=wps_mode)`), Snyder local
    1-kb running-median + 21-bp Savitzky-Golay adjustment, and Snyder nucleosome
    peak calling (`call_wps_regions`). Exposes non-scalar tracks/calls under
    `_`-prefixed keys (`_wps_positions`, `_wps_raw`, `_wps_adjusted`, `_wps_peaks`,
    `_fft_trace`), which are excluded from `SCALAR_METRIC_KEYS` and `feature_distance`.

    Pruned scalar set (one important metric per nucleosomal family):
      len_*   : len_mean, len_median, len_mode, len_fsr, len_entropy
      motif_* : motif_mds, motif_preferred_end_frac
      nucw_*  : nucw_ndr (TSS-localized, strand-aware)
      fft_*   : fft_dominant_period (band-restricted NRL)
      nucn_*  : nucn_autocorr_nrl (detrended, unbiased)
      ent_*   : ent_pfe [0,1], ent_pfe_local_entropy, ent_fragment_length,
                ent_coverage
      disp_*  : disp_length_cv, disp_length_index, disp_edi,
                disp_coverage_sd, disp_fdi
    """
    global SCALAR_METRIC_KEYS
    out = {"n_fragments": len(frag_df)}
    if len(frag_df) < MIN_FRAGMENTS:
        out["_insufficient_data"] = True
        return out

    positions, coverage = calculate_coverage(frag_df, region_start, region_end)
    _, wps = calculate_wps(
        frag_df, region_start, region_end, window_size=window_size, mode=wps_mode
    )

    out.update(length_features(frag_df))
    out.update(motif_features(frag_df, genome_seq, region_start, region_end=region_end))
    peaks_df, _adjusted = call_wps_regions(positions, wps)
    wpsf, _ = wps_pattern_features(
        positions, wps, tss_position=tss_position, gene_strand=gene_strand
    )
    out.update(wpsf)
    out["_wps_positions"] = positions
    out["_wps_raw"] = wps
    out["_wps_adjusted"] = _adjusted
    out["_wps_peaks"] = peaks_df

    fftf, _fft_trace = fft_features(_adjusted)
    out.update(fftf)
    out["_fft_trace"] = _fft_trace
    out.update(nucn_features(frag_df, region_start, region_end, coverage))
    out.update(entropy_features(
        frag_df,
        coverage,
        region_start,
        region_end,
        pfe_background_lengths=pfe_background_lengths,
        pfe_control_length_sets=pfe_control_length_sets,
        tss_position=tss_position,
        pfe_rng=pfe_rng,
    ))
    out.update(dispersion_features(frag_df, coverage, region_start, region_end))

    if SCALAR_METRIC_KEYS is None:
        SCALAR_METRIC_KEYS = sorted(k for k in out if not k.startswith("_") and k != "n_fragments")
    return out


# ============================================================================
# PAIRED COMPARISON (real vs sim) -- for validation / optimization loss
# ============================================================================


def feature_distance(comparison, weights=None):
    """Weighted sum of every dist_* term in `comparison`. `weights` is a
    dict keyed by the same names WITHOUT the 'dist_' prefix (e.g. 'len_fsr',
    'wps_shape'); missing keys default to weight 1.0."""
    weights = weights or {}
    breakdown = {}
    for k, v in comparison.items():
        if not k.startswith("dist_"):
            continue
        name = k[len("dist_"):]
        w = weights.get(name, 1.0)
        breakdown[name] = v
    total = sum(weights.get(name, 1.0) * v for name, v in breakdown.items())
    return total, breakdown

# ============================================================================
# Self-Test & CLI (`python metrics.py selftest` / `wig-peaks` / `project-peaks`)
# ============================================================================

def selftest() -> int:
    """Verify exact parity across difference-array WPS, `calculate_wps`,
    Snyder local adjustment, `call_wps_regions`, and `extract_locus_features`."""
    rng = np.random.default_rng(0)
    for k in (16, 120):
        s = rng.integers(900, 2100, size=500, endpoint=True)
        e = s + rng.integers(35, 220, size=500, endpoint=True)
        fast = wps_region(s, e, 1000, 2000, k)
        slow = wps_region_naive(s, e, 1000, 2000, k)
        if not np.array_equal(fast, slow):
            raise AssertionError(f"Mismatch for k={k}")

    # Verify calculate_wps L-WPS filter + half-open conversion matches wps_region:
    df_test = pd.DataFrame({
        "frag_start": [1050, 1100, 1120],
        "frag_end":   [1217, 1150, 1290],   # lengths: 167 (L), 50 (S), 170 (L)
        "frag_len":   [167,  50,   170],
    })
    pos, lwps = calculate_wps(df_test, 1000, 1400, mode="L")
    expected_lwps = wps_region(
        np.array([1050, 1120]), np.array([1216, 1289]), 1000, 1400, 120
    ).astype(float)
    if not np.array_equal(lwps, expected_lwps):
        raise AssertionError("calculate_wps L-WPS mismatch against wps_region")

    _, swps = calculate_wps(df_test, 1000, 1400, mode="S")
    expected_swps = wps_region(
        np.array([1100]), np.array([1149]), 1000, 1400, 16
    ).astype(float)
    if not np.array_equal(swps, expected_swps):
        raise AssertionError("calculate_wps S-WPS mismatch against wps_region")

    # Verify Snyder peak calling via both call_peaks_region and call_wps_regions:
    x = np.arange(0, 4001, dtype=float)
    synth_raw = 8.0 * np.cos(2.0 * np.pi * (x - 2000.0) / 190.0)
    synth_pos = np.arange(10000, 14001, dtype=np.int64)
    peaks_df, adj = call_wps_regions(synth_pos, synth_raw, chrom="1", tss=12000)
    if len(peaks_df) < 10:
        raise AssertionError(f"Expected periodic peaks on synthetic wave, got {len(peaks_df)}")
    if not ((peaks_df["width"] >= 20) & (peaks_df["width"] <= 150)).all():
        raise AssertionError("Peak core width out of expected bounds")
    if not (peaks_df["max_height"] > 5.0).all():
        raise AssertionError("Called peak failed vari_cutoff > 5.0")

    # Verify extract_locus_features populates SCALAR_METRIC_KEYS cleanly:
    sim_starts = rng.integers(100, 3700, size=400)
    sim_lens = rng.integers(130, 180, size=400)
    sim_df = pd.DataFrame({
        "frag_start": sim_starts,
        "frag_end": sim_starts + sim_lens,
        "frag_len": sim_lens,
    })
    feats = extract_locus_features(sim_df, 0, 4000, "ACGT" * 1001)
    assert feats is not None and SCALAR_METRIC_KEYS is not None and len(SCALAR_METRIC_KEYS) >= 15
    # Pruned set: no motif asymmetry, one scalar per fft/nucw/nucn family.
    assert "motif_end_asymmetry" not in feats
    assert "fft_mean_band_power" not in feats and "fft_dominant_period" in feats
    assert "nucw_dominant_period" not in feats and "nucw_ndr" in feats
    assert "nucn_autocorr_strength" not in feats and "nucn_autocorr_nrl" in feats
    assert "len_entropy" in feats and "ent_fragment_length" in feats

    print(
        f"selftest ok: fast WPS == naive, calculate_wps == wps_region, "
        f"{len(peaks_df)} Snyder peaks verified, {len(SCALAR_METRIC_KEYS)} scalar metrics ready"
    )
    return 0

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Unified cfDNA WPS calculation, adjustment, and Snyder peak calling"
    )
    ap.add_argument("--selftest", action="store_true", help="Run internal verification tests")
    ap.add_argument("--frag", help="Fragment file (1-based inclusive) for WIG generation")
    ap.add_argument("--regions", help="0-based half-open BED regions for WIG generation")
    ap.add_argument("--mode", choices=["S", "L"], default="L", help="WPS preset (S or L)")
    ap.add_argument("--out", default=None, help="Output WIG path (when --frag/--regions given)")
    ap.add_argument("--call-wig", default=None, help="Call peaks on an existing WIG file ('-' for stdin)")
    ap.add_argument("--peaks-out", default=None, help="BED8 output path for --call-wig (default: stdout)")
    ap.add_argument("-s", "--smoother", action="store_true", help="Enable 21-bp Savitzky-Golay smoother")
    ap.add_argument("-d", "--debug", action="store_true", help="Report adjusted values instead of BED calls")
    ap.add_argument("--vari-cutoff", type=float, default=5.0, help="Peak height cutoff (default: 5.0)")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()

    if args.call_wig:
        instream = sys.stdin if args.call_wig == "-" else open(args.call_wig)
        outstream = _open_out(args.peaks_out) if args.peaks_out else sys.stdout
        try:
            call_peaks_wig_stream(
                instream,
                outstream,
                smoother=args.smoother,
                debug=args.debug,
                vari_cutoff=args.vari_cutoff,
            )
        finally:
            if instream is not sys.stdin:
                instream.close()
            if outstream is not sys.stdout:
                outstream.close()
        return 0

    if not args.frag or not args.regions:
        ap.error("Provide --selftest, --call-wig, or both --frag and --regions")

    preset = PRESETS[args.mode]
    min_len, max_len, k = preset["min_len"], preset["max_len"], preset["k"]
    out_wps = args.out or f"WPS_{args.mode}.wig"
    stem = out_wps[:-3] if out_wps.endswith(".gz") else out_wps
    stem = stem[:-4] if stem.endswith(".wig") else stem
    out_cov = f"{stem}_COV.wig" + (".gz" if out_wps.endswith(".gz") else "")

    bed_regs = read_bed_regions(args.regions)
    frag_idx = read_fragments(args.frag, min_len, max_len)
    with _open_out(out_wps) as wig, _open_out(out_cov) as cov:
        for chrom, rstart, rend in bed_regs:
            s, e = region_fragments(frag_idx, chrom, rstart, rend, max_len)
            wps = wps_region(s, e, rstart, rend, k)
            c = coverage_region(s, e, rstart, rend)
            wig.write(f"fixedStep chrom={chrom} start={rstart + 1} step=1\n")
            wig.write("\n".join(map(str, wps)) + "\n")
            cov.write(f"fixedStep chrom={chrom} start={rstart + 1} step=1\n")
            cov.write("\n".join(map(str, c)) + "\n")
    print(f"wrote {out_wps} and {out_cov} ({len(bed_regs)} regions)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
