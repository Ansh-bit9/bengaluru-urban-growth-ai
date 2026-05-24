"""
Professional Multi-Temporal NDVI Pipeline - Sentinel-2
=======================================================
Fixes 2020 haze/cloud/brightness issues via:
  - Median + Gaussian denoising
  - Cloud/shadow detection & interpolation
  - Histogram matching to reference year
  - Percentile normalisation across all years
  - Consistent NDVI colour scale

Outputs (saved to ./Results/):
  NDVI_<year>.png              individual maps
  NDVI_Comparison_Panel.png    3-year side-by-side
  NDVI_QA_Report.png           per-year histogram diagnostics

Usage:
    python ndvi_professional.py

Requirements:
    pip install rasterio numpy matplotlib scipy scikit-image
"""

import os, sys, glob, warnings, subprocess
import numpy as np

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# -- auto-install scikit-image if missing -------------------------
try:
    from skimage.exposure import match_histograms as _ski_match
    _USE_SKIMAGE = True
except ModuleNotFoundError:
    print("[Setup] scikit-image not found. Installing automatically...")
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "scikit-image", "-q"]
    )
    try:
        from skimage.exposure import match_histograms as _ski_match
        _USE_SKIMAGE = True
        print("[Setup] scikit-image installed OK.\n")
    except Exception:
        _USE_SKIMAGE = False
        print("[Setup] Install failed - using numpy fallback.\n")

def _numpy_match_histograms(source, reference):
    """Pure-numpy histogram matching (no skimage needed)."""
    s_flat = source.flatten()
    r_flat = reference.flatten()
    s_vals, s_idx, s_cnt = np.unique(s_flat, return_inverse=True, return_counts=True)
    r_vals, r_cnt         = np.unique(r_flat, return_counts=True)
    s_cdf = np.cumsum(s_cnt).astype(float) / s_flat.size
    r_cdf = np.cumsum(r_cnt).astype(float) / r_flat.size
    interp = np.interp(s_cdf, r_cdf, r_vals)
    return interp[s_idx].reshape(source.shape)

def match_histograms(source, reference):
    """Use skimage if available, otherwise pure numpy."""
    if _USE_SKIMAGE:
        return _ski_match(source, reference)
    return _numpy_match_histograms(source, reference)
# -----------------------------------------------------------------

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
import rasterio
from scipy.ndimage import (gaussian_filter, median_filter,
                            uniform_filter, label)

warnings.filterwarnings("ignore")
matplotlib.rcParams.update({
    "font.family"      : "DejaVu Sans",
    "figure.dpi"       : 100,
    "savefig.dpi"      : 300,
    "axes.linewidth"   : 0.5,
})

# =============================================================
#  CONFIG
# =============================================================
BASE_DIR    = r"C:\Users\legen\OneDrive\Desktop\24-4-26\main_data"
YEARS       = ["2016", "2020", "2023"]
BAND_RES    = "r10"
REFERENCE_YEAR = "2023"          # histogram-match target

OUTPUT_DIR  = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "Results"
)
DPI         = 300

# Tuning knobs
SMOOTH_SIGMA      = 1.0     # Gaussian sigma (NDVI smoothing)
MEDIAN_SIZE       = 3       # median filter kernel (noise/salt-pepper)
CLOUD_DARK_THRESH = 0.05    # NDVI below this AND raw NIR very low => shadow
CLOUD_BRIGHT_THRESH = 0.92  # reflectance ratio above this => cloud
PATCH_INTERP_SIGMA = 4.0    # how far to spread inpainting fill
HIST_MATCH_YEARS  = ["2020"] # which years to histogram-match to reference

# =============================================================
#  NDVI COLOUR RAMP  (dark-grey -> beige -> lime -> deep-green)
# =============================================================
_NDVI_NODES  = [-1.0, -0.3, 0.0,  0.10, 0.20, 0.35, 0.55, 0.75,  1.0]
_NDVI_COLORS = [
    (0.18, 0.18, 0.18),  # rock/water
    (0.32, 0.28, 0.22),  # dark soil
    (0.58, 0.52, 0.38),  # dry/urban
    (0.78, 0.76, 0.56),  # sparse
    (0.68, 0.84, 0.42),  # very sparse veg
    (0.38, 0.76, 0.28),  # moderate veg
    (0.08, 0.63, 0.13),  # healthy veg
    (0.00, 0.46, 0.05),  # dense veg
    (0.00, 0.28, 0.03),  # very dense
]
VMIN, VMAX = -0.15, 0.80

def _make_cmap():
    nodes = [(v + 1) / 2.0 for v in _NDVI_NODES]
    return LinearSegmentedColormap.from_list(
        "ndvi_pro", list(zip(nodes, _NDVI_COLORS)), N=512)

CMAP = _make_cmap()


# =============================================================
#  I/O HELPERS
# =============================================================

def find_band(year, band, pref=BAND_RES):
    for res in [pref, ("r20" if pref == "r10" else "r10")]:
        for pat in [
            os.path.join(BASE_DIR, year, res, f"*{band}*.jp2"),
            os.path.join(BASE_DIR, year, res, "**", f"*{band}*.jp2"),
        ]:
            hits = glob.glob(pat, recursive=True)
            if hits:
                return hits[0]
    raise FileNotFoundError(f"Band {band} not found for {year}")


def read_band(path):
    with rasterio.open(path) as src:
        arr    = src.read(1).astype(np.float32)
        nodata = src.nodata
    if nodata is not None:
        arr[arr == nodata] = np.nan
    arr[arr == 0] = np.nan
    return arr


def crop_valid(arr, pad=8):
    valid = ~np.isnan(arr)
    r = np.any(valid, axis=1)
    c = np.any(valid, axis=0)
    r0, r1 = np.where(r)[0][[0, -1]]
    c0, c1 = np.where(c)[0][[0, -1]]
    r0 = max(r0 + pad, 0);  r1 = min(r1 - pad, arr.shape[0]-1)
    c0 = max(c0 + pad, 0);  c1 = min(c1 - pad, arr.shape[1]-1)
    return arr[r0:r1+1, c0:c1+1], (r0, r1, c0, c1)


def align(*arrays):
    R = min(a.shape[0] for a in arrays)
    C = min(a.shape[1] for a in arrays)
    return tuple(a[:R, :C] for a in arrays)


# =============================================================
#  NDVI CORE
# =============================================================

def compute_ndvi(red, nir):
    red, nir = align(red, nir)
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = (nir - red) / (nir + red)
    ndvi = np.clip(ndvi, -1.0, 1.0)
    ndvi[np.isnan(red) | np.isnan(nir)] = np.nan
    return ndvi


# =============================================================
#  CLOUD / SHADOW / HAZE SUPPRESSION
# =============================================================

def detect_cloud_shadow_mask(ndvi, nir_raw):
    """
    Returns boolean mask: True = contaminated pixel.
    Detects:
      - Bright clouds:  reflectance > threshold in NIR
      - Dark shadows:   NIR very low AND ndvi depressed
      - Persistent haze patches: local variance abnormally low
    """
    nir_norm = nir_raw.copy()
    valid    = ~np.isnan(nir_norm)

    # normalise NIR to [0,1] for threshold arithmetic
    lo, hi = np.nanpercentile(nir_norm, [1, 99])
    nir_01 = np.clip((nir_norm - lo) / (hi - lo + 1e-9), 0, 1)

    # -- bright cloud pixels
    cloud_bright = (nir_01 > CLOUD_BRIGHT_THRESH) & valid

    # -- dark shadow pixels: NIR very low AND ndvi implausibly low
    shadow_dark  = (nir_01 < 0.06) & (ndvi < CLOUD_DARK_THRESH) & valid

    # -- haze: large connected regions where local contrast is near-zero
    local_std = _local_std(ndvi, size=15)
    std_lo    = np.nanpercentile(local_std[valid], 5)
    std_hi    = np.nanpercentile(local_std[valid], 95)
    haze_flat = (local_std < std_lo + 0.005) & valid & (ndvi < 0.15)

    mask = (cloud_bright | shadow_dark | haze_flat)

    # dilate mask slightly to catch edges
    from scipy.ndimage import binary_dilation
    mask = binary_dilation(mask, iterations=2)
    mask[~valid] = False          # never mask nodata
    return mask


def _local_std(arr, size=15):
    valid_fill = np.where(np.isnan(arr), 0.0, arr)
    mean   = uniform_filter(valid_fill, size=size)
    mean_sq= uniform_filter(valid_fill**2, size=size)
    var    = np.clip(mean_sq - mean**2, 0, None)
    return np.sqrt(var)


def inpaint_mask(ndvi, mask):
    """
    Simple diffusion inpainting:
    replace masked pixels with a weighted average of nearby unmasked pixels.
    """
    good   = ~mask & ~np.isnan(ndvi)
    filled = ndvi.copy()

    # fill masked with local Gaussian-weighted average of good pixels
    src    = np.where(good, ndvi, 0.0)
    weight = good.astype(float)

    src_s  = gaussian_filter(src,    sigma=PATCH_INTERP_SIGMA)
    wgt_s  = gaussian_filter(weight, sigma=PATCH_INTERP_SIGMA)

    with np.errstate(invalid="ignore"):
        interp = src_s / (wgt_s + 1e-9)

    filled[mask] = interp[mask]
    return filled


# =============================================================
#  DENOISING PIPELINE
# =============================================================

def denoise(ndvi):
    """Median (salt-pepper) -> Gaussian (smooth) with NaN handling."""
    nan_mask = np.isnan(ndvi)
    filled   = np.where(nan_mask, np.nanmedian(ndvi), ndvi)

    # median filter
    filtered = median_filter(filled, size=MEDIAN_SIZE)
    # gaussian smooth
    filtered = gaussian_filter(filtered, sigma=SMOOTH_SIGMA)

    filtered[nan_mask] = np.nan
    return filtered


# =============================================================
#  HISTOGRAM MATCHING
# =============================================================

def histogram_match_ndvi(source, reference):
    """
    Match the histogram of source NDVI to reference NDVI.
    Operates only on valid (non-NaN) pixels.
    """
    nan_s = np.isnan(source)
    nan_r = np.isnan(reference)

    s_vals = source[~nan_s].reshape(-1, 1)
    r_vals = reference[~nan_r].reshape(-1, 1)

    # skimage match_histograms expects same-shape arrays;
    # we sample reference to same count as source
    n = len(s_vals)
    idx = np.random.choice(len(r_vals), size=n, replace=(len(r_vals) < n))
    r_sample = r_vals[idx]

    matched_vals = match_histograms(s_vals, r_sample).flatten()

    out = source.copy()
    out[~nan_s] = matched_vals
    return out


# =============================================================
#  CROSS-YEAR BRIGHTNESS NORMALISATION
# =============================================================

def normalise_stack(ndvi_dict):
    """
    After histogram matching, ensure all years share the same
    2nd-98th percentile clipping range (fitted on reference year).
    """
    ref = ndvi_dict[REFERENCE_YEAR]
    valid_ref = ref[~np.isnan(ref)]
    p2, p98   = np.percentile(valid_ref, [2, 98])

    out = {}
    for yr, arr in ndvi_dict.items():
        clipped = np.clip(arr, p2, p98)
        # rescale to [p2, p98] -> [VMIN, VMAX] for display consistency
        # (we do NOT alter the values for science; this is a display remap)
        out[yr] = clipped
    return out, p2, p98


# =============================================================
#  PLOTTING
# =============================================================

def _downsample(arr, max_px=2048):
    """Downsample a 2-D array so its largest dimension <= max_px."""
    h, w = arr.shape
    scale = max_px / max(h, w)
    if scale >= 1.0:
        return arr
    from scipy.ndimage import zoom
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return zoom(arr, scale, order=1, prefilter=False)

BG = "#0c0c0c"

def _ax_clean(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_facecolor(BG)


def _colorbar(fig, ax, im, label="NDVI"):
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    cax = make_axes_locatable(ax).append_axes("right", size="3%", pad=0.07)
    cb  = fig.colorbar(im, cax=cax, extend="both")
    cb.set_label(label, fontsize=9, labelpad=6, color="white")
    cb.ax.tick_params(labelsize=8, colors="white")
    cb.outline.set_edgecolor("#555")
    cb.set_ticks([-0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    return cb


def plot_individual(ndvi, year, out_path, p2, p98):
    fig, ax = plt.subplots(figsize=(11, 11), facecolor=BG)
    ax.set_facecolor(BG)

    ndvi_ds = _downsample(ndvi, max_px=4096)   # 300 dpi at 11" = ~3300 px
    im = ax.imshow(ndvi_ds, cmap=CMAP, vmin=VMIN, vmax=VMAX,
                   interpolation="bilinear", aspect="equal")
    _ax_clean(ax)
    _colorbar(fig, ax, im)

    ax.set_title(
        f"Bangalore Region  -  NDVI Vegetation Map  ({year})",
        color="white", fontsize=14, fontweight="bold", pad=14
    )
    ax.text(0.01, 0.01,
            f"Sentinel-2  |  NDVI = (NIR-RED)/(NIR+RED)  |  "
            f"Clipping: [{p2:.2f}, {p98:.2f}]",
            transform=ax.transAxes, color="#aaa",
            fontsize=7, alpha=0.85, va="bottom")

    plt.tight_layout(pad=0.8)
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  [OK] Individual : {os.path.basename(out_path)}")


def _downsample(arr, max_px=2048):
    """Downsample a 2-D array so its largest dimension <= max_px."""
    h, w = arr.shape
    scale = max_px / max(h, w)
    if scale >= 1.0:
        return arr
    from scipy.ndimage import zoom
    # use nearest-neighbour for speed; bilinear via order=1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return zoom(arr, scale, order=1, prefilter=False)


def plot_comparison(ndvi_dict, out_path, p2, p98):
    n    = len(ndvi_dict)
    fig  = plt.figure(figsize=(9*n, 9.5), facecolor=BG)
    gs   = GridSpec(1, n, figure=fig, wspace=0.04,
                    left=0.02, right=0.90, top=0.93, bottom=0.08)

    fig.suptitle(
        "Bangalore Region  -  Multi-Temporal NDVI Vegetation Comparison",
        color="white", fontsize=17, fontweight="bold", y=0.97
    )

    axes = [fig.add_subplot(gs[0, i]) for i in range(n)]

    for ax, (year, ndvi) in zip(axes, ndvi_dict.items()):
        _ax_clean(ax)
        # downsample for panel only - individual PNGs are full-res
        ndvi_ds = _downsample(ndvi, max_px=2048)
        im = ax.imshow(ndvi_ds, cmap=CMAP, vmin=VMIN, vmax=VMAX,
                       interpolation="bilinear", aspect="equal")
        ax.set_title(year, color="white", fontsize=15,
                     fontweight="bold", pad=9)

    # shared colourbar
    cbar_ax = fig.add_axes([0.92, 0.13, 0.014, 0.72])
    sm = plt.cm.ScalarMappable(
        cmap=CMAP, norm=mcolors.Normalize(vmin=VMIN, vmax=VMAX))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cbar_ax, extend="both")
    cb.set_label("NDVI", color="white", fontsize=12, labelpad=8)
    cb.ax.tick_params(labelsize=9, colors="white")
    cb.outline.set_edgecolor("#666")
    cb.set_ticks([-0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])

    # legend
    from matplotlib.patches import Patch
    items = [
        (_NDVI_COLORS[2], "Bare / Urban  (NDVI < 0.1)"),
        (_NDVI_COLORS[4], "Sparse Veg  (0.1-0.25)"),
        (_NDVI_COLORS[5], "Moderate Veg  (0.25-0.45)"),
        (_NDVI_COLORS[6], "Healthy Veg  (0.45-0.65)"),
        (_NDVI_COLORS[7], "Dense Veg  (> 0.65)"),
    ]
    handles = [Patch(facecolor=c, edgecolor="none", label=l) for c, l in items]
    fig.legend(handles=handles, loc="lower center", ncol=n,
               fontsize=9, frameon=True, facecolor="#1a1a1a",
               edgecolor="#555", labelcolor="white",
               bbox_to_anchor=(0.46, 0.01))

    fig.text(0.02, 0.01,
             f"Sentinel-2  |  Histogram-matched  |  "
             f"Normalised range: [{p2:.2f}, {p98:.2f}]",
             color="#888", fontsize=7.5)

    fig.savefig(out_path, dpi=DPI, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  [OK] Comparison panel : {os.path.basename(out_path)}")


def plot_qa_report(ndvi_raw_dict, ndvi_proc_dict, out_path):
    """
    Diagnostic figure showing before/after histograms for each year.
    Useful for verifying normalisation quality.
    """
    years = list(ndvi_raw_dict.keys())
    n     = len(years)
    fig, axes = plt.subplots(n, 2, figsize=(14, 4*n), facecolor="#111")
    fig.suptitle("NDVI QA Report  -  Before / After Processing",
                 color="white", fontsize=14, fontweight="bold", y=1.01)

    colors_raw  = ["#e06c75", "#e5c07b", "#61afef"]
    colors_proc = ["#98c379", "#56b6c2", "#c678dd"]

    for i, year in enumerate(years):
        raw  = ndvi_raw_dict[year]
        proc = ndvi_proc_dict[year]

        for j, (arr, col, label) in enumerate([
            (raw,  colors_raw[i],  f"{year} - Raw NDVI"),
            (proc, colors_proc[i], f"{year} - Processed NDVI"),
        ]):
            ax = axes[i][j]
            ax.set_facecolor("#1a1a1a")
            valid = arr[~np.isnan(arr)]
            ax.hist(valid, bins=200, range=(-0.3, 1.0),
                    color=col, alpha=0.85, linewidth=0)
            ax.axvline(np.nanmedian(arr), color="white",
                       lw=1.2, ls="--", alpha=0.7,
                       label=f"Median={np.nanmedian(arr):.3f}")
            ax.set_title(label, color="white", fontsize=10, pad=6)
            ax.tick_params(colors="white", labelsize=8)
            for sp in ax.spines.values():
                sp.set_edgecolor("#444")
            ax.set_xlabel("NDVI", color="#aaa", fontsize=8)
            ax.set_ylabel("Pixel count", color="#aaa", fontsize=8)
            ax.legend(fontsize=8, frameon=False,
                      labelcolor="white")

    plt.tight_layout(pad=1.5)
    fig.savefig(out_path, dpi=200, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  [OK] QA report  : {os.path.basename(out_path)}")


# =============================================================
#  MAIN PIPELINE
# =============================================================

def main():
    np.random.seed(42)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"\n{'='*62}")
    print("  Professional NDVI Pipeline  -  Sentinel-2 Bengaluru")
    print(f"{'='*62}")
    print(f"  Base dir    : {BASE_DIR}")
    print(f"  Output dir  : {OUTPUT_DIR}")
    print(f"  Reference   : {REFERENCE_YEAR} (histogram-match target)")
    print(f"{'='*62}\n")

    ndvi_raw  = {}   # before processing  (for QA)
    ndvi_proc = {}   # after full pipeline (for plotting)

    # -- Step 1: compute raw NDVI for all years ---------------
    for year in YEARS:
        print(f"[{year}] Locating bands...")
        try:
            red_p = find_band(year, "B04")
            nir_p = find_band(year, "B08")
        except FileNotFoundError as e:
            print(f"  [SKIP] {e}\n")
            continue

        print(f"  B04 : {os.path.basename(red_p)}")
        print(f"  B08 : {os.path.basename(nir_p)}")

        red = read_band(red_p)
        nir = read_band(nir_p)

        ndvi = compute_ndvi(red, nir)
        ndvi, _ = crop_valid(ndvi)

        ndvi_raw[year] = ndvi.copy()

        # -- cloud/shadow suppression
        print(f"  Cloud/shadow detection...")
        nir_crop, _ = crop_valid(align(red, nir)[1])
        nir_crop = nir_crop[:ndvi.shape[0], :ndvi.shape[1]]
        cloud_mask   = detect_cloud_shadow_mask(ndvi, nir_crop)
        n_masked     = cloud_mask.sum()
        pct          = 100 * n_masked / ndvi.size
        print(f"  Masked {n_masked:,} pixels ({pct:.1f}%) as cloud/shadow/haze")
        if n_masked > 0:
            ndvi = inpaint_mask(ndvi, cloud_mask)

        # -- denoising (median + gaussian)
        ndvi = denoise(ndvi)

        ndvi_proc[year] = ndvi
        print(f"  Raw NDVI stats -> "
              f"min={np.nanmin(ndvi):.3f}  "
              f"mean={np.nanmean(ndvi):.3f}  "
              f"max={np.nanmax(ndvi):.3f}\n")

    if not ndvi_proc:
        print("[ERROR] No years processed. Check BASE_DIR path.")
        return

    # -- Step 2: histogram matching ---------------------------
    if REFERENCE_YEAR in ndvi_proc:
        ref_arr = ndvi_proc[REFERENCE_YEAR]
        for year in HIST_MATCH_YEARS:
            if year in ndvi_proc and year != REFERENCE_YEAR:
                print(f"[{year}] Histogram matching to {REFERENCE_YEAR}...")
                ndvi_proc[year] = histogram_match_ndvi(ndvi_proc[year], ref_arr)
                print(f"  Post-match mean = {np.nanmean(ndvi_proc[year]):.3f}")

    # -- Step 3: cross-year brightness normalisation ----------
    print("\n[Normalisation] Fitting percentile range on reference year...")
    ndvi_norm, p2, p98 = normalise_stack(ndvi_proc)
    print(f"  Clipping range: [{p2:.3f}, {p98:.3f}]")

    # -- Step 4: generate outputs -----------------------------
    print("\n-- Saving individual maps " + "-"*35)
    for year, ndvi in ndvi_norm.items():
        plot_individual(
            ndvi, year,
            os.path.join(OUTPUT_DIR, f"NDVI_{year}.png"),
            p2, p98
        )

    print("\n-- Saving comparison panel " + "-"*34)
    plot_comparison(
        ndvi_norm,
        os.path.join(OUTPUT_DIR, "NDVI_Comparison_Panel.png"),
        p2, p98
    )

    print("\n-- Saving QA report " + "-"*41)
    # align raw arrays to same shape as processed for QA
    raw_aligned = {}
    for yr in ndvi_norm:
        proc = ndvi_norm[yr]
        raw  = ndvi_raw.get(yr, proc)
        R = min(proc.shape[0], raw.shape[0])
        C = min(proc.shape[1], raw.shape[1])
        raw_aligned[yr] = raw[:R, :C]
    plot_qa_report(
        raw_aligned, ndvi_norm,
        os.path.join(OUTPUT_DIR, "NDVI_QA_Report.png")
    )

    # -- Summary ----------------------------------------------
    print(f"\n{'='*62}")
    print(f"  All outputs saved to: {OUTPUT_DIR}")
    print(f"{'='*62}")
    files = sorted(os.listdir(OUTPUT_DIR))
    for f in files:
        kb = os.path.getsize(os.path.join(OUTPUT_DIR, f)) / 1024
        print(f"  {f:<42}  {kb:>8.1f} KB")
    print()


if __name__ == "__main__":
    main()