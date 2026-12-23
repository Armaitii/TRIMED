import os
import json
from datetime import datetime, timezone
import numpy as np
import pyBigWig
from pyfaidx import Fasta
from scipy.ndimage import gaussian_filter1d

# =====================================================
# CONFIG
# =====================================================

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Registry of available signal sources. Add new bigwigs here.
# 'kind' controls how the raw signal is converted into a linker
# accessibility track:
#   - "mnase": raw signal ~ nucleosome occupancy -> accessibility = 1 - norm(signal)
#   - "atac":  raw signal ~ accessible/open chromatin -> accessibility = norm(signal) directly
#
# A source can also point at a nucleosome-dyad BED instead of a bigWig. Set
#   "format": "dyad_bed"   (auto-detected for paths ending in .bed / .bed.gz)
#   "sigma_bp": 25         (optional Gaussian sigma in bp, default 25)
# The BED must be bgzip-compressed and tabix-indexed (.tbi next to it); dyad
# density is computed per region on demand, so there is no giant bigWig.
BIGWIG_SOURCES = {
    "mnase_blood": {
        "path": os.path.join(PROJECT_ROOT, "Maps", "wgEncodeSydhNsomeGm12878Sig.bigWig"),
        "kind": "mnase",
    },
    "mnase_muscle": {
        "path": os.path.join(PROJECT_ROOT, "Maps", "GSM2842968_human_muscle_MNase-seq.bw"),
        "kind": "mnase",
    },
    "atac_blood": {
        "path": os.path.join(PROJECT_ROOT, "Maps", "ENCFF816ZFB.bigWig"),
        "kind": "atac",
    },
    "atac_liver": {
        "path": os.path.join(PROJECT_ROOT, "Maps", "ENCFF797APU.bigWig"),
        "kind": "atac",
    },
        "mnase_prostate": {
        "path": os.path.join(PROJECT_ROOT, "Maps", "GSM6601109_Mnase-Seq_CHD6_sh1-1_15minus.bw"),
        "kind": "mnase",
    },
    # Liver (HepG2) nucleosome dyads from GEO GSE76344/GSM3718063 (hg19).
    # Dyad BED read directly - no bigWig needed; see _DyadBedSignal below.
    "mnase_liver": {
        "path": os.path.join(PROJECT_ROOT, "Maps", "HepG2_MNase_nucleosome_dyads.hg19.bed.gz"),
        "kind": "mnase",
        "format": "dyad_bed",
        "sigma_bp": 25.0,
    },

}

GENOME_DIR = os.path.join(PROJECT_ROOT, "Maps","hg19")

REGION_CACHE_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "regions",
)

# =====================================================
# GLOBAL HANDLES
# =====================================================

_bw_handles = {}
_genome = None


# =====================================================
# DYAD-BED SIGNAL (pyBigWig-compatible)
# =====================================================

def _looks_like_dyad_bed(path):
    """True for paths we should treat as a (tabix-indexed) BED of dyads."""
    p = str(path).lower()
    return p.endswith((".bed", ".bed.gz", ".bed.bgz", ".bed.bgzip", ".bed.bgz"))


class _DyadBedSignal:
    """Minimal pyBigWig stand-in backed by a tabix-indexed nucleosome-dyad BED.

    `values(chrom, start, end, numpy=True)` returns a dense, NaN-free float32
    array of length (end - start): every dyad midpoint contributes 1.0 to its
    base, the result is Gaussian-smoothed with `sigma_bp`, so the output behaves
    like an MNase-seq occupancy track (use kind="mnase").
    """

    def __init__(self, bed_path, sigma_bp=25.0):
        import pysam  # local import: only needed when a dyad source is used

        self.path = bed_path
        self.sigma_bp = float(sigma_bp)
        self._tb = pysam.TabixFile(bed_path)
        self._contigs = list(self._tb.contigs)
        lengths = getattr(self._tb, "lengths", None) or []
        self._len = dict(zip(self._contigs, lengths))

    # -- pyBigWig API surface used by this module --------------------------
    def chroms(self):
        return {c: self._len.get(c, 0) for c in self._contigs}

    def header(self):
        return self.chroms(), 1, "bed"

    def isBigWig(self):
        return False

    def close(self):
        self._tb.close()

    def values(self, chrom, start, end, numpy=True, **kwargs):
        start, end = int(start), int(end)
        width = end - start
        margin = max(int(round(4 * self.sigma_bp)), 1)
        lo, hi = start - margin, end + margin

        counts = np.zeros(hi - lo, dtype=np.float32)
        try:
            for row in self._tb.fetch(chrom, max(lo, 0), hi):
                f = row.split("\t")
                mid = (int(f[1]) + int(f[2])) // 2
                i = mid - lo
                if 0 <= i < counts.size:
                    counts[i] += 1.0
        except (ValueError, KeyError):
            pass  # contig not in this BED -> all zeros

        if counts.any():
            counts = gaussian_filter1d(counts, sigma=self.sigma_bp, mode="constant")
        out = counts[margin:margin + width]
        if out.size < width:
            out = np.pad(out, (0, width - out.size))
        return out.astype(np.float32) if numpy else out.tolist()


def get_bigwig(source="mnase"):
    """
    Return an open pyBigWig handle for the named source ("mnase" or "atac"),
    opening and caching it on first use. `source` can also be a raw path to
    a .bigWig file not registered in BIGWIG_SOURCES.
    """
    if source in BIGWIG_SOURCES:
        entry = BIGWIG_SOURCES[source]
        path = entry["path"]
        fmt = entry.get("format") or (
            "dyad_bed" if _looks_like_dyad_bed(path) else "bigwig"
        )
        sigma_bp = float(entry.get("sigma_bp", 25.0))
        key = source
    else:
        # allow passing a raw path directly
        path = source
        key = source
        fmt = "dyad_bed" if _looks_like_dyad_bed(path) else "bigwig"
        sigma_bp = 25.0

    if key not in _bw_handles:
        if fmt == "dyad_bed":
            _bw_handles[key] = _DyadBedSignal(path, sigma_bp=sigma_bp)
        elif fmt == "bigwig":
            _bw_handles[key] = pyBigWig.open(path)
        else:
            raise ValueError(f"Unknown source format for {source!r}: {fmt!r}")
    return _bw_handles[key]


_genome_seq_cache = {}

def _find_chrom_fasta(chrom):
    candidates = [
        os.path.join(GENOME_DIR, f"{chrom}.fa.gz"),
        os.path.join(GENOME_DIR, f"{chrom}.fasta.gz"),
        os.path.join(GENOME_DIR, f"{chrom.replace('chr', '')}.fa.gz"),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    raise FileNotFoundError(f"No hg19 FASTA found for {chrom} under {GENOME_DIR} (tried: {candidates})")


def get_genome_seq(chrom, start, end):
    """Load/cache a chromosome sequence and invalidate it if FASTA changes.

    The FASTA is plain gzip (without a random-access index), so its full
    chromosome sequence is decompressed once per file signature and sliced for
    each region. The cache key includes file size and nanosecond mtime so a
    replaced reference file is not silently served from process memory.
    """
    import gzip
    path = _find_chrom_fasta(chrom)
    stat = os.stat(path)
    cache_key = (chrom, os.path.abspath(path), int(stat.st_size), int(stat.st_mtime_ns))
    if cache_key not in _genome_seq_cache:
        with gzip.open(path, "rt") as f:
            f.readline()  # discard ">chr.. " header
            seq = f.read().replace("\n", "")
        # Keep at most one in-memory sequence version per chromosome.
        for old_key in list(_genome_seq_cache):
            if old_key[0] == chrom and old_key != cache_key:
                del _genome_seq_cache[old_key]
        _genome_seq_cache[cache_key] = seq
    return _genome_seq_cache[cache_key][start:end].upper()


def register_bigwig_source(name, path, kind, format=None, sigma_bp=25.0):
    """
    Register (or overwrite) a signal source at runtime, e.g.:
        register_bigwig_source("atac_liver", "/path/to/file.bigWig", "atac")
        register_bigwig_source("mnase_liver", "/path/to/dyads.bed.gz", "mnase",
                               format="dyad_bed", sigma_bp=25)
    `kind` must be "mnase" or "atac" (controls accessibility conversion).
    `format` is "bigwig" (default) or "dyad_bed"; a .bed/.bed.gz path is treated
    as "dyad_bed" automatically.
    """
    if kind not in ("mnase", "atac"):
        raise ValueError(f"kind must be 'mnase' or 'atac', got {kind!r}")
    entry = {"path": path, "kind": kind}
    if format is not None:
        entry["format"] = format
    if sigma_bp is not None:
        entry["sigma_bp"] = float(sigma_bp)
    BIGWIG_SOURCES[name] = entry
    _bw_handles.pop(name, None)  # drop any stale cached handle


# =====================================================
# CACHE UTILITIES
# =====================================================

def region_folder(chrom, start, end, source="mnase"):
    """
    Cache folder is namespaced by signal source so MNase- and ATAC-derived
    accessibility tracks for the same region don't collide/overwrite.
    """
    tag = "" if source == "mnase" else f"_{source}"
    return os.path.join(
        REGION_CACHE_DIR,
        f"{chrom}_{start}_{end}{tag}"
    )


def region_files_exist(folder):
    """Return True when the two cached arrays are present."""
    return (
        os.path.exists(os.path.join(folder, "linker_access.npy"))
        and os.path.exists(os.path.join(folder, "sequence.npy"))
    )


def _file_signature(path):
    """Return a lightweight signature for validating cached input provenance.

    Size and nanosecond modification time avoid hashing large BigWig files on
    every cache lookup while invalidating caches when a source file is replaced
    or modified in the usual way. Return None when the file is unavailable.
    """
    if not path:
        return None
    absolute_path = os.path.abspath(path)
    try:
        stat = os.stat(absolute_path)
    except OSError:
        return None
    return {
        "path": absolute_path,
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def _read_cache_meta(folder):
    path = os.path.join(folder, "meta.json")
    try:
        with open(path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        return meta if isinstance(meta, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _cache_metadata_matches(folder, expected):
    """Check that cached arrays were built from the current inputs/settings."""
    metadata = _read_cache_meta(folder)
    if metadata is None:
        return False, "missing or unreadable metadata"

    # Exact matches are intentional: these settings define the preprocessing.
    for key, value in expected.items():
        if metadata.get(key) != value:
            return False, f"metadata mismatch for {key}"

    # Validate the saved arrays too, so truncated or malformed cache files are
    # rebuilt rather than propagated into the simulation.
    try:
        access = np.load(os.path.join(folder, "linker_access.npy"), mmap_mode="r")
        sequence = np.load(
            os.path.join(folder, "sequence.npy"), allow_pickle=True
        ).item()
        expected_length = int(expected["end"]) - int(expected["start"])
        if access.ndim != 1 or len(access) != expected_length:
            return False, "cached accessibility length/shape mismatch"
        if not isinstance(sequence, str) or len(sequence) != expected_length:
            return False, "cached sequence length/type mismatch"
    except (OSError, ValueError, EOFError, AttributeError):
        return False, "cached arrays are unreadable"

    return True, "metadata and arrays match"


# =====================================================
# SIGNAL -> ACCESSIBILITY CONVERSION
# =====================================================

def _signal_to_accessibility(signal, kind, sigma=10, gamma=0.5):
    """
    Convert a raw bigwig signal track into a linker/accessibility track
    on a comparable [0, 1] scale, regardless of source.

    kind == "mnase":
        Raw signal is high where nucleosomes are well-positioned (occupancy).
        Accessibility is the complement: 1 - normalized_signal.
    kind == "atac":
        Raw signal is itself a direct accessibility readout (cut/insertion
        density in open chromatin). We normalize and smooth it the same
        way, but do NOT invert it.
    """
    signal = np.nan_to_num(signal, nan=np.nanmean(signal))

    signal_min = signal.min()
    signal_max = signal.max()

    norm = (signal - signal_min) / (signal_max - signal_min + 1e-9)

    norm = gaussian_filter1d(norm, sigma=sigma)

    norm = (norm - norm.min()) / (norm.max() - norm.min() + 1e-9)

    if kind == "mnase":
        linker_access = 1.0 - (norm ** gamma)
    elif kind == "atac":
        linker_access = norm ** gamma
    else:
        raise ValueError(f"Unknown signal kind: {kind!r}")

    return linker_access


# =====================================================
# MAIN LOADER
# =====================================================

def load_region_maps(chrom, start, end, source="mnase", sigma=10, gamma=0.5,
                      force_rebuild=False):
    """
    Load or build the sequence and linker accessibility map
    for one genomic region, from a chosen signal source.

    Parameters
    ----------
    chrom, start, end : region coordinates
    source : str
        Either a key in BIGWIG_SOURCES ("mnase", "atac", or any source
        registered via register_bigwig_source), or a raw path to a
        .bigWig file (in which case `kind` defaults to "atac" unless the
        path was pre-registered).
    sigma : float
        Gaussian smoothing sigma applied to the normalized signal.
    gamma : float
        Exponent applied when converting normalized signal to
        accessibility (see _signal_to_accessibility).
    force_rebuild : bool
        If True, ignore any cached .npy files and recompute.

    Returns
    -------
    sequence : str
    linker_access : ndarray
    """

    if source in BIGWIG_SOURCES:
        bw_path = BIGWIG_SOURCES[source]["path"]
        kind = BIGWIG_SOURCES[source]["kind"]
        # dyad-BED sources carry their own smoothing parameter; keep it in the
        # cache metadata so changing it invalidates cached regions
        source_sigma_bp = BIGWIG_SOURCES[source].get("sigma_bp")
    else:
        # treat `source` as a raw path; default to atac-style (no inversion)
        bw_path = source
        kind = "atac"
        source_sigma_bp = None

    folder = region_folder(chrom, start, end, source=source)
    os.makedirs(folder, exist_ok=True)

    # Resolve and sign both input files before considering a cache hit. A cache
    # cannot be validated if the currently configured source files are absent.
    genome_path = _find_chrom_fasta(chrom)
    source_signature = _file_signature(bw_path)
    genome_signature = _file_signature(genome_path)
    expected_meta = {
        "chrom": str(chrom),
        "start": int(start),
        "end": int(end),
        "length": int(end) - int(start),
        "source": str(source),
        "bigwig_path": os.path.abspath(bw_path),
        "kind": kind,
        "sigma": float(sigma),
        "gamma": float(gamma),
        "source_sigma_bp": (
            float(source_sigma_bp) if source_sigma_bp is not None else None
        ),
        "source_file_signature": source_signature,
        "genome_fasta_signature": genome_signature,
    }

    ####################################################
    # Cached version: only reuse if settings, source files, and arrays match
    ####################################################

    if not force_rebuild and region_files_exist(folder):
        if source_signature is not None and genome_signature is not None:
            cache_ok, cache_reason = _cache_metadata_matches(folder, expected_meta)
        else:
            cache_ok, cache_reason = False, "one or more source files are unavailable"

        if cache_ok:
            print(f"[CACHE] Loading validated {chrom}:{start}-{end} ({source})")
            linker_access = np.load(os.path.join(folder, "linker_access.npy"))
            sequence = np.load(
                os.path.join(folder, "sequence.npy"), allow_pickle=True
            ).item()
            return sequence, linker_access

        print(f"[CACHE] Rebuilding {chrom}:{start}-{end} ({source}): {cache_reason}")

    ####################################################
    # Build
    ####################################################

    if force_rebuild:
        print(f"[BUILD] Forced rebuild for {chrom}:{start}-{end} ({source}, kind={kind})")
    else:
        print(f"[BUILD] Computing {chrom}:{start}-{end} ({source}, kind={kind})")

    bw = get_bigwig(source)

    ####################################################
    # Signal (MNase or ATAC)
    ####################################################

    signal = bw.values(
        chrom,
        start,
        end,
        numpy=True,
    )

    ####################################################
    # Sequence
    ####################################################

    sequence = get_genome_seq(chrom, start, end)

    ####################################################
    # Linker accessibility
    ####################################################

    linker_access = _signal_to_accessibility(
        signal, kind=kind, sigma=sigma, gamma=gamma
    )

    ####################################################
    # Save cache
    ####################################################

    np.save(
        os.path.join(folder, "linker_access.npy"),
        linker_access,
    )

    np.save(
        os.path.join(folder, "sequence.npy"),
        sequence,
    )

    meta = {
        **expected_meta,
        "length": len(signal),
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    with open(
        os.path.join(folder, "meta.json"),
        "w",
    ) as f:
        json.dump(meta, f, indent=2)

    return sequence, linker_access
