#!/usr/bin/env python3
"""
03_features_comp.py

Window-level vibrato features and recording-level tables for the statistics
(Vibrato_Final.rmd).

Two ways to run it
    1. From the stored contours:
           python 03_features_comp.py --parquet final_mid50_contours_20261201.parquet \
               --classifier vibrato_classifier_extent_depth1.json --peak-rule first
       (the output of 02_extract_middle50_contours.py after the anonymisation step)
       Every 1 s window (1000 pitch frames, step 10 frames = 10 ms) is cut from
       pitch_contour, rms_contour and the Hilbert envelopes hilbert_f0, hilbert_2f0, ...
       (all on the pitch frames, 50 ms Hanning window; see 02).
    2. From a saved window table (--from-windows windows.parquet): reproduces
       df_final.csv and df_final_vib.csv exactly.

Per window
    FM   vib_rate_fm (autocorrelation, --peak-rule), vib_extent_fm (cents),
         vib_rate_fm_highest / _first / _relative (all three peak rules),
         vib_rate_fm_fft (FFT as in VibratoWorkflow.py, 1 Hz bins; check only),
         sampen, Det, L
    AM   Hilbert extent of every harmonic stored in the parquet (hilbert_f0, hilbert_2f0, ...;
         --harmonics N to use only 1..N): vae_h1, vae_h2, ... (mean-to-peak = half the peak
         prominence, like the RMS depth and the pitch extent) and RMS depth
         (rms_contour, 50 ms Hanning on the pitch frames)
    is_vibrato  decision-tree label from (vib_rate_fm, vib_extent_fm), from --classifier
                (results: vibrato_classifier_extent_depth1.json, extent > 13 cents, trained on
                expert ratings by train_vibrato_classifier.py); built-in tree if none given

Rate search range: 3-10 Hz by default; --rate-min lowers the bottom end (autocorrelation
lags and FFT band alike). With 1 s windows, a rate of 2 Hz gives only 2 cycles per window.

Per recording (entire middle-50 % segment)
    seg_rate_highest / _first / _relative / _fft, seg_n_unvoiced

Recording identity and time
    Recordings are identified by rec_id = vpnummer + days since the singer's first
    recording (no filename or date needed). yearDiff = days / 365.25, taken from
    'dateDiff' (or computed from 'date' when dateDiff is absent).
    mic_era (<2008, 2008-2018, >=2019) is computed from 'date' when present,
    otherwise read from the 'mic_era' column written by the anonymisation step.

Analysed sample and harmonics
    Before the window analysis: yearDiff <= 4 (--max-years) and singers with more than one
    recording date in that range. After classifying the windows, the highest analysable
    harmonic is the band limit of the largest vibrato extent among the vibrato windows of
    the recordings with amplitude data (2008 on): h <= 0.5 / (2^(c/1200) - 1), because the
    band-pass of harmonic h passes h*F0 +- F0/2 (--harmonic-limit; harmonic_limit.txt).
    Higher stored harmonics are dropped before the recording tables and the VAE PCA.

Outputs
    harmonic_limit.txt            extents of the vibrato windows and the harmonic limit
    windows.parquet               all windows with recording metadata (no audio)
    df_final.csv                  recording level, all windows
    df_final_vib.csv              recording level, vibrato windows only
    vibrato_window_summary.csv    per recording: windows, vibrato windows, included?
    pca_loadings_am.csv, pca_loadings_reg.csv
    features_cache/               per-recording window results (re-runs skip them)

Changes relative to VibratoWorkflow.py (submitted version; see CHANGES.md for the full list)
    Segmentation (02_extract_middle50_contours.py)
      * reference pitch = median of the voiced frames within +-125 ms of the trial midpoint
        (was: the single midpoint frame); sustained interval ~260 cents below it (was: a minor
        third, 316 cents); frames mapped to audio by their times (was: index * fs ratio)
      * mean F0 from voiced frames only (was: including unvoiced 0 Hz frames)
    Contours (02)
      * pitch contour computed once per middle-50 % segment and cut into windows here
        (was: Praat rerun on every 1 s audio window); sampling rate = 1 / Praat time step
      * RMS: 50 ms Hanning-weighted RMS on the pitch frames (was: block RMS of 1/8 vibrato
        cycle, 50 % overlap, at the audio rate)
      * Hilbert envelopes: band-pass (unchanged: Butterworth order 4, zero phase, h*F0 +- F0/2)
        applied once to the whole segment (was: to each 1 s window), smoothed with the same
        50 ms Hanning window and sampled on the pitch frames (was: unsmoothed, audio rate)
    Window features (this file; functions marked "CHANGED")
      * vibrato rate: first significant autocorrelation peak in 3-10 Hz (--peak-rule first;
        was: highest significant peak)
      * Hilbert amplitude extent: half the peak prominence (mean-to-peak), as for the RMS depth
        and the pitch extent (was: full prominence)
      * regularity (SampEn, RQA; parameters unchanged) for every window (was: only windows with
        a valid rate); RegPC1 sign fixed in the PCA (was: "* -1" in the Rmd)
      * vibrato classification active: depth-1 tree on expert ratings, extent > 13 cents
        (was: loaded but switched off, every window counted); df_final_vib.csv = vibrato
        windows (main analysis), df_final.csv = all windows (sensitivity analysis)
      * unchanged: VFE (compute_vibrato_extent_cents), 1 s windows with 10 ms step,
        -23 LUFS loudness normalisation, recording values = medians over windows
    Sample and recording tables (this file)
      * yearDiff = years since the start of studies (as measured from Oct. 1st of that year) from the anonymisation step
        (was: days since the singer's first recording / 365.25)
      * analysed sample selected before the window analysis: yearDiff <= 4 and more than one
        recording (was: more than one recording, no year limit)
      * harmonics H1-Hmax with Hmax = floor(0.5 / (2^(c/1200) - 1)) for the largest vibrato
        extent c of the analysed sample (was: H1-H3, fixed); written to harmonic_limit.txt
      * VAE PCA over H1-Hmax on the recording medians, signs fixed, applied to both tables
      * amplitude features (RMS, Hilbert, VAE PCA) only for recordings from 2008 on
        (mic_era 2008-2018 / >=2019); missing for earlier recordings, whose microphone setup
        is unknown (--amp-all-eras to override)
      * recordings identified by vpnummer + days since the first recording (no names)
      * removed (unused in the submission): DecisionTree.pkl, rolling_rms and the dB amplitude
        extent, amplitude-envelope rates, SPL columns, Voice_Type
      * removed in the revision: the audio mode (per-window recomputation from the audio with
        the original block RMS and H1-H3), kept earlier as a check; all results use the
        stored contours of 02
"""

import os
import sys
import json
import math
import argparse
import warnings
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import statsmodels.api as sm
import antropy as ant
from scipy.signal import find_peaks, peak_prominences, detrend
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore", category=RuntimeWarning)   # empty medians etc.

try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:                       # interactive session (Spyder/Jupyter/exec)
    HERE = os.getcwd()
CACHE_VERSION = "v8"   # v8: Hilbert extent mean-to-peak (half prominence); v7: original FFT check
                       # rate; v6: regularity for every window; v5: Hilbert on pitch frames
WINDOW_S = 1.0
STEP_S = 0.01
RATE_MIN_HZ = 3.0           # lower end of the vibrato rate search (--rate-min); upper end 10 Hz
RATE_MAX_HZ = 10.0
A4 = 440.0


def hilbert_col(h):
    """Column name of harmonic h in the recording parquet: hilbert_f0, hilbert_2f0, ..."""
    return "hilbert_f0" if h == 1 else f"hilbert_{h}f0"


def h_max(cents):
    """Highest harmonic whose vibrato excursion stays inside its band-pass (h*F0 +- F0/2):
    h * F0 * (2^(c/1200) - 1) <= F0/2  ->  h <= 0.5 / (2^(c/1200) - 1). Independent of F0."""
    return int(np.floor(0.5 / (2 ** (float(cents) / 1200) - 1)))


def select_sample(meta, max_years):
    """Analysed sample: yearDiff <= max_years, then singers with > 1 recording date left."""
    if max_years is not None:
        meta = meta[meta.yearDiff <= max_years]
    n_dates = meta.groupby("vpnummer").days.nunique()
    return meta[meta.vpnummer.isin(n_dates[n_dates > 1].index)]

# Decision tree from train_vibrato_classifier.py (expert ratings, max_depth=1),
# used when no classifier file is found: vibrato if extent > 13 cents.
DEFAULT_TREE = {
    "leaf": False, "feature": "extent_cents", "threshold": 13.0,
    "if_less_or_equal": {"leaf": True, "label": 0, "decision": "non-vibrato"},
    "if_greater": {"leaf": True, "label": 1, "decision": "vibrato"},
}


# ===========================================================================
# Window-level functions (from VibratoWorkflow.py unless marked CHANGED)
# ===========================================================================
PEAK_RULES = ("highest", "first", "relative")
SEG_COLS = [f"seg_rate_{r}" for r in PEAK_RULES] + ["seg_rate_fft", "seg_n_unvoiced"]


def acf_rates(pitch_contour, f_s_contour, ratio=0.5, fmin=RATE_MIN_HZ):
    """CHANGED: autocorrVib3HzLocal with three ways of choosing among the significant
    autocorrelation peaks in the 3-10 Hz lag range (one ACF computation):
        highest   strongest peak (vibrato.py's rule)
        first     shortest-lag peak
        relative  shortest-lag peak at least `ratio` x the strongest (octave-error
                  correction as in YIN / Praat's octave cost)"""
    out = {r: np.nan for r in PEAK_RULES}
    x = pitch_contour
    n = len(x)
    acorr = sm.tsa.acf(x, nlags=n - 1)
    highCI = 1.96 / math.sqrt(n)
    frame10Hz = math.floor(f_s_contour / RATE_MAX_HZ)
    frame3Hz = math.floor(f_s_contour / fmin)            # CHANGED: lower bound from --rate-min
    acorr_segment = acorr[frame10Hz:frame3Hz]
    peaks, _ = find_peaks(acorr_segment)
    if len(peaks) == 0:
        return out
    valid = peaks[acorr_segment[peaks] > highCI]          # significant peaks, by lag
    if len(valid) == 0:
        return out
    heights = acorr_segment[valid]
    lag = {"highest": valid[np.argmax(heights)],
           "first": valid[0],
           "relative": valid[np.where(heights >= ratio * heights.max())[0][0]]}
    return {r: f_s_contour / (lag[r] + frame10Hz) for r in PEAK_RULES}


def fftVib3HzLocal(envelope, fs, fmin=3.0):
    """FFT vibrato rate as in VibratoWorkflow.py (unchanged): 
    strongest bin between 3 and 10 Hz. Bin spacing = fs / N, i.e.
    whole hertz for a 1 s window. Used only as a coarse check of the autocorrelation."""
    env = envelope - np.mean(envelope)
    N = len(env)
    fft_vals = np.fft.rfft(env)
    freqs = np.fft.rfftfreq(N, d=1/fs)
    magnitude = np.abs(fft_vals)
    band_mask = (freqs >= fmin) & (freqs <= 10)          # fmin: 3 Hz in VibratoWorkflow.py
    if not np.any(band_mask):
        return np.nan
    band_mag = magnitude[band_mask]
    band_freqs = freqs[band_mask]
    peak_freq = band_freqs[np.argmax(band_mag)]
    return peak_freq


def fft_rate(contour, fs, fmin=RATE_MIN_HZ):
    """FFT check rate: the original fftVib3HzLocal on the pitch contour (same search range
    as the autocorrelation)."""
    return fftVib3HzLocal(np.asarray(contour, dtype=float), fs, fmin)


def compute_vibrato_extent_cents(pitch_contour, f_s_contour, vibFreq, windowFactor=0):
    if np.isnan(vibFreq):
        return np.nan
    wavelength = 1.0 / vibFreq * f_s_contour
    window = math.floor(wavelength * windowFactor)
    if window == 0:
        window = 1
    maxPeaks = find_peaks(pitch_contour, distance=window)[0]
    prominences = peak_prominences(pitch_contour, maxPeaks)[0] / 2
    ampEstimate = prominences[1:-1].mean()
    meanFreq = pitch_contour[1:-1].mean()
    return 1200 * np.log(1 + ampEstimate / meanFreq) / np.log(2)


def extract_nonlinear_features(pitch_contour, use_log=True, detrend_signal=True):
    from pyunicorn.timeseries import RecurrencePlot
    ts = np.array(pitch_contour, dtype=float)
    ts[ts <= 0] = np.nan
    ts = ts[~np.isnan(ts)]
    if use_log:
        ts = np.log(ts)
    if detrend_signal:
        ts = detrend(ts)
    if len(ts) < 50:
        return np.nan, np.nan, np.nan
    std = np.std(ts)
    sampen = 0.0 if std == 0 else ant.sample_entropy(ts, order=3, tolerance=0.1 * std,
                                                      metric="chebyshev")
    rp = RecurrencePlot(ts.reshape(-1, 1), dim=3, tau=4, recurrence_rate=0.05,
                        metric="supremum", silence_level=2)
    return sampen, rp.determinism(), rp.average_diaglength()

# For raw RMS value:
def compute_vibrato_extent(envelope, samplerate, vibAmpGuess):
    wavelength = 1.0 / vibAmpGuess * samplerate
    window = int(np.floor(wavelength * 0.75))
    if window <= 0:
        window = 1
    maxPeaks = find_peaks(envelope, distance=window)[0]
    if len(maxPeaks) < 3:
        return np.nan
    prominences = peak_prominences(envelope, maxPeaks)[0] / 2
    return np.nanmedian(prominences[1:-1])

# This differs from RMS only in that it also computes depth in the function
def compute_vibrato_extent_hilbert(envelope, samplerate, vibAmpGuess):
    if ~np.isnan(vibAmpGuess):
        wavelength = 1.0 / vibAmpGuess * samplerate
    else:
        wavelength = 1.0 / 5.5 * samplerate
    window = np.floor(np.floor(wavelength * 0.75))
    if window <= 0:
        window = 1
    maxPeaks = find_peaks(envelope, distance=window)[0]
    if len(maxPeaks) < 3:
        return np.nan, np.nan
    # CHANGED: half prominence = mean-to-peak, as for the RMS depth and the pitch extent
    prominences = peak_prominences(envelope, maxPeaks)[0] / 2
    meanAmp = envelope[maxPeaks[1]:maxPeaks[-1]].mean()
    extentEstimate = np.nanmedian(prominences[1:-1])
    return extentEstimate, extentEstimate / meanAmp


def contour_window_features(pc, fs_c, rms, hil, fs_h, peak_rule="first", peak_ratio=0.5,
                            fmin=RATE_MIN_HZ):
    """All features of one window, from slices of the stored contours (vibTremorDecision5 +
    analyze_vibrato_amp). pc and rms are on the pitch frames (fs_c); hil = {h: slice} at fs_h.
    vib_rate_fm (and everything that depends on it: extent, AM) uses `peak_rule`; the rates of
    all three rules are stored for comparison."""
    nan = np.nan
    row = dict(vib_rate_fm=nan, vib_rate_fm_fft=nan, vib_extent_fm=nan,
               sampen=nan, Det=nan, L=nan, vib_extent_rms=nan, vib_extent_rmsDepth=nan,
               **{f"vae_h{h}": nan for h in hil},
               **{f"vae_depth_h{h}": nan for h in hil})
    rates = acf_rates(pc, fs_c, peak_ratio, fmin)
    for r in PEAK_RULES:
        row[f"vib_rate_fm_{r}"] = rates[r]
    row["n_unvoiced"] = int((pc <= 0).sum())
    rate = rates[peak_rule]
    row["vib_rate_fm_fft"] = fft_rate(pc, fs_c, fmin)
    # CHANGED: regularity does not use the rate, so it is computed for every window
    row["sampen"], row["Det"], row["L"] = extract_nonlinear_features(pc)
    if np.isnan(rate):
        return row                       # FM invalid -> extent and AM invalid
    row["vib_rate_fm"] = rate
    row["vib_extent_fm"] = compute_vibrato_extent_cents(pc, fs_c, rate, windowFactor=0.75)

    ext_rms = compute_vibrato_extent(rms, fs_c, rate)
    row["vib_extent_rms"] = ext_rms
    row["vib_extent_rmsDepth"] = ext_rms / rms.mean() # Convert RMS to amplitude depth
    for h in hil:
        row[f"vae_h{h}"], row[f"vae_depth_h{h}"] = compute_vibrato_extent_hilbert(hil[h], fs_h, rate)
    return row


def process_recording_contours(rec_id, pc, fs_c, t0, rms, hil_full, fs_h, step_s,
                               peak_rule="first", peak_ratio=0.5, fmin=RATE_MIN_HZ,
                               window_s=WINDOW_S):
    """Sliding windows (window_s, default 1 s) over the stored contours of one recording.
    Window k covers pitch frames [k*step, k*step + 1 s); the Hilbert slice covers
    the same time span (Hilbert arrays start at the segment start, pitch frames at t0)."""
    pc = np.asarray(pc, dtype=float)
    rms = np.asarray(rms, dtype=float)
    hil_full = {h: np.asarray(v, dtype=float) for h, v in hil_full.items()}
    w = int(round(window_s * fs_c))
    s = max(1, int(round(step_s * fs_c)))
    if len(pc) < w:
        return pd.DataFrame({"filename": [rec_id], "window_idx": [-1]}), f"shorter than {window_s:g} s"
    seg = {f"seg_rate_{r}": v for r, v in acf_rates(pc, fs_c, peak_ratio, fmin).items()}
    seg["seg_rate_fft"] = fft_rate(pc, fs_c, fmin)
    seg["seg_n_unvoiced"] = int((pc <= 0).sum())
    wh = int(round(window_s * fs_h))
    # Hilbert contours on the pitch frames (same length and rate as pc): same slice as pc;
    # otherwise (e.g. full-rate envelopes starting at the segment start): slice by time
    on_frames = all(len(v) == len(pc) for v in hil_full.values()) and abs(fs_h - fs_c) < 1e-9
    rows = []
    for k, j in enumerate(range(0, len(pc) - w + 1, s)):
        t_start = t0 + j / fs_c                          # time of the window's first frame
        i = j if on_frames else int(round(t_start * fs_h))
        hil = {h: v[i:i + wh] for h, v in hil_full.items()}
        if any(len(v) < wh for v in hil.values()):       # Hilbert arrays end earlier
            break
        r = contour_window_features(pc[j:j + w], fs_c, rms[j:j + w], hil, fs_h,
                                    peak_rule, peak_ratio, fmin)
        r.update(filename=rec_id, window_idx=k, window_start=t_start, **seg)
        rows.append(r)
    return pd.DataFrame(rows), "ok"


# If the recordings have already been processed with the exact settings, saved result is loaded instead of processed again
def _cached_worker_contours(args):
    rec_id, arrays, step_s, peak_rule, peak_ratio, fmin, window_s, cache_path = args
    if os.path.exists(cache_path):
        return rec_id, pd.read_parquet(cache_path), "cached"
    df, status = process_recording_contours(rec_id, step_s=step_s, peak_rule=peak_rule,
                                            peak_ratio=peak_ratio, fmin=fmin,
                                            window_s=window_s, **arrays)
    df.to_parquet(cache_path, index=False)
    return rec_id, df, status


# ===========================================================================
# Classifier
# ===========================================================================
def load_tree(path):
    """Classifier from JSON: a decision tree ("tree", train_vibrato_classifier.py) or a
    logistic regression ("logistic", fit_vibrato_logistic.py)."""
    if path and os.path.exists(path):
        with open(path) as f:
            j = json.load(f)
        if "logistic" in j:
            lg = j["logistic"]
            terms = " + ".join(f"{v:.4g}*{k}" for k, v in lg["coef"].items())
            return {"logistic": lg}, (f"{path} (logistic: logit P = {lg['intercept']:.4g} + "
                                      f"{terms}; vibrato if P > {lg.get('threshold', 0.5)})")
        return j["tree"], path
    return DEFAULT_TREE, "built-in depth-1 tree (vibrato if extent > 13 cents)"


def p_vibrato(clf, rate_hz, extent_cents):
    """P(heard as vibrato) from a logistic classifier; NaN for trees or invalid windows."""
    if "logistic" not in clf or not (np.isfinite(rate_hz) and np.isfinite(extent_cents)):
        return np.nan
    lg = clf["logistic"]
    vals = {"rate_hz": rate_hz, "extent_cents": extent_cents,
            "rate_x_extent": rate_hz * extent_cents}
    z = lg["intercept"] + sum(b * vals[k] for k, b in lg["coef"].items())
    return 1.0 / (1.0 + math.exp(-z))


def predict_tree(tree, rate_hz, extent_cents):
    if not (np.isfinite(rate_hz) and np.isfinite(extent_cents)):
        return 0                                  # no valid estimate -> not vibrato
    if "logistic" in tree:
        return int(p_vibrato(tree, rate_hz, extent_cents) > tree["logistic"].get("threshold", 0.5))
    vals = {"rate_hz": rate_hz, "extent_cents": extent_cents}
    d = tree
    while not d["leaf"]:
        d = d["if_less_or_equal"] if vals[d["feature"]] <= d["threshold"] else d["if_greater"]
    return d["label"]


# ===========================================================================
# Recording metadata (works with the full and the published parquet)
# ===========================================================================
MIC_ERA_BINS = [(None, 2008, "<2008"), (2008, 2019, "2008-2018"), (2019, None, ">=2019")]
# Amplitude features (RMS, Hilbert envelopes, VAE PCA) only for recordings from these eras:
# the microphone setup before 2008 is unknown.
AMP_ERAS = ("2008-2018", ">=2019")
AMP_COLS = ["vib_extent_rms", "vib_extent_rmsDepth"]   # + every vae_h* / vae_depth_h* column
# extra columns carried through to windows.parquet and the CSVs when present
EXTRA_META = ["Stimmfach", "stimme.lage.beginn", "beginDiff", "Year", "yearFloor", "yearCeiling"]


def to_days(x):
    """dateDiff as days, whether stored as timedelta, number of days or text."""
    if pd.api.types.is_timedelta64_dtype(x):
        return x.dt.days.astype(float)
    if pd.api.types.is_numeric_dtype(x):
        return x.astype(float)
    return pd.to_timedelta(x).dt.days.astype(float)


def recording_meta(rec):
    """One row per recording from the anonymised parquet: rec_id, vpnummer, days since the
    singer's first recording, yearDiff (years since the start of studies), mic_era, ..."""
    missing = [c for c in ["vpnummer", "dateDiff", "yearDiff", "mic_era"] if c not in rec]
    if missing:
        raise SystemExit(f"the parquet lacks {missing} (written by the anonymisation step)")
    m = pd.DataFrame(index=rec.index)
    m["vpnummer"] = rec["vpnummer"]
    m["days"] = to_days(rec["dateDiff"])
    m["yearDiff"] = pd.to_numeric(rec["yearDiff"]).astype(float)
    m["mic_era"] = rec["mic_era"]
    for c in ["meanF0", "segment_duration_s"] + EXTRA_META:
        if c in rec:
            m[c] = rec[c]
    # stable recording id that does not reveal the date: vpnummer + days since the first recording
    m["rec_id"] = m.vpnummer.astype(str) + "_d" + m.days.astype(int).astype(str).str.zfill(5)
    dup = m.rec_id.duplicated(keep=False)
    if dup.any():
        print("WARNING: several recordings of the same singer on the same day:",
              ", ".join(sorted(m.rec_id[dup].unique())))
        m["rec_id"] = m.rec_id + m.groupby("rec_id").cumcount().map(lambda k: "" if k == 0 else f"_{k}")
    return m
    
# ===========================================================================
# Recording level
# ===========================================================================
def vae_cols(win):
    """vae_h1, vae_h2, ... present in the window table, in harmonic order."""
    return sorted([c for c in win.columns if c.startswith("vae_h")], key=lambda c: int(c[5:]))


def aggregate(win):
    """Window table -> one row per recording (medians, as in VibratoWorkflow.py)."""
    return win.groupby("rec_id").agg(
        vib_rate_fm_mean=("vib_rate_fm", "mean"),
        vib_rate_fm_median=("vib_rate_fm", "median"),
        vib_rate_fm_std=("vib_rate_fm", lambda x: np.nanstd(x)),
        vib_rate_fm_fft_median=("vib_rate_fm_fft", "median"),
        vib_extent_fm_mean=("vib_extent_fm", "mean"),
        vib_extent_fm_median=("vib_extent_fm", "median"),
        vib_extent_fm_std=("vib_extent_fm", lambda x: np.nanstd(x)),
        sampen_median=("sampen", "median"),
        Det_median=("Det", "median"),
        L_median=("L", "median"),
        **{f"VAE_Hilbert_{c[5:]}": (c, "median") for c in vae_cols(win)},
        vib_extent_rmsDepth=("vib_extent_rmsDepth", "median"),
        RegPC1=("RegPC1_window", "median"),
        n_windows_used=("window_idx", "size"),
        rate_agree_fraction=("rate_agree", "mean"),
        **{c: (c, "first") for c in SEG_COLS},
    ).reset_index()


def orient(pca, cols, ref):
    """Fix PCA signs (the solver's sign is arbitrary).
    ref: {component index: column whose loading must be positive}."""
    for k, col in ref.items():
        if pca.components_[k, cols.index(col)] < 0:
            pca.components_[k] *= -1


CONTOUR_COLS = ["pitch_contour", "fs_contour", "pitch_t0_s", "rms_contour", "hilbert_f0", "fs_hilbert"]


def stored_harmonics(available, n_max=None):
    """Harmonics 1, 2, ... whose Hilbert column is in the parquet (consecutive from 1)."""
    h = 1
    while hilbert_col(h + 1) in available and (n_max is None or h + 1 <= n_max):
        h += 1
    return list(range(1, h + 1))


def compute_windows(args, cache_dir):
    """Recording parquet (stored contours) -> window table."""
    import pyarrow.parquet as pq
    available = set(pq.read_schema(args.parquet).names)
    missing = [c for c in CONTOUR_COLS if c not in available]
    if missing:
        raise SystemExit(f"{args.parquet} lacks {missing} "
                         f"(output of 02_extract_middle50_contours.py + anonymisation)")
    harmonics = stored_harmonics(available, args.harmonics) # Reading only up to --harmonics harmonic_max as entered in the python call
    print(f"Hilbert envelopes: H1-H{harmonics[-1]}")
    signal_cols = CONTOUR_COLS + [hilbert_col(h) for h in harmonics[1:]]
    wanted = signal_cols + ["vpnummer", "id", "date", "dateDiff", "yearDiff", "mic_era", "filename",
                            "meanF0", "segment_duration_s"] + EXTRA_META
    rec = pd.read_parquet(args.parquet, columns=[c for c in dict.fromkeys(wanted) if c in available])
    print(f"{len(rec)} recordings in {args.parquet}")
    meta = recording_meta(rec)
    n0, s0 = len(meta), meta.vpnummer.nunique()
    meta = select_sample(meta, args.max_years)
    print(f"sample: {n0} recordings / {s0} singers -> "
          + (f"yearDiff <= {args.max_years:g} and " if args.max_years is not None else "")
          + f"> 1 recording: {len(meta)} recordings / {meta.vpnummer.nunique()} singers")
    rec = rec.loc[meta.index]

    rule_tag = args.peak_rule + (f"{round(args.peak_ratio*100)}" if args.peak_rule == "relative" else "")
    range_tag = "" if args.rate_min == 3.0 else f"_min{args.rate_min:g}Hz"
    win_tag = "" if args.window == WINDOW_S else f"_win{round(args.window*1000)}ms"   # 1 s: old cache names
    win_tag += "" if harmonics == [1, 2, 3] else f"_h{harmonics[-1]}"                 # H1-H3: old cache names
    tasks = []
    #Cashes autocorrelation peak rule, lower VR limit, and window length
    for i, r in meta.iterrows():
        cache = os.path.join(cache_dir, f"{r.rec_id}__{CACHE_VERSION}_contours"   # name kept: old caches stay valid
                                        f"_step{round(args.step*1000)}ms_{rule_tag}{range_tag}{win_tag}.parquet")
        arrays = dict(pc=rec.at[i, "pitch_contour"], fs_c=float(rec.at[i, "fs_contour"]),
                      t0=float(rec.at[i, "pitch_t0_s"]), rms=rec.at[i, "rms_contour"],
                      hil_full={h: rec.at[i, hilbert_col(h)] for h in harmonics},
                      fs_h=float(rec.at[i, "fs_hilbert"]))
        tasks.append((r.rec_id, arrays, args.step, args.peak_rule, args.peak_ratio,
                      args.rate_min, args.window, cache))
    worker = _cached_worker_contours
    results = []
    # Process files in parallel or one by one
    if args.jobs > 1:
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            futs = [ex.submit(worker, t) for t in tasks]
            for n, f in enumerate(as_completed(futs), 1):
                key, df, st = f.result()
                results.append(df)
                print(f"[{n}/{len(tasks)}] {st:8s} {key}", flush=True)
    else:
        for n, t in enumerate(tasks, 1):
            key, df, st = worker(t)
            results.append(df)
            print(f"[{n}/{len(tasks)}] {st:8s} {key}", flush=True)
    win = pd.concat(results, ignore_index=True).rename(columns={"filename": "rec_id"})
    win = win[win.window_idx >= 0].copy()
    win["peak_rule"] = rule_tag
    win["rate_min_hz"] = args.rate_min
    win["mode"] = "contours"                             # column kept for older readers of windows.parquet
    return win.merge(meta, on="rec_id")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", default=os.path.join(HERE, 'final_mid50_contours_20261201.parquet'),
                    help="recording parquet with the stored contours (02 + anonymisation)")
    ap.add_argument("--from-windows", metavar="WINDOWS_PARQUET",
                    help="skip the window step and start from a saved windows.parquet")
    ap.add_argument("--classifier", default=os.path.join(HERE, "vibrato_classifier.json"))
    ap.add_argument("--out-dir", default=HERE)
    ap.add_argument("--step", type=float, default=STEP_S, help="window step in s (default 0.01)")
    ap.add_argument("--window", type=float, default=WINDOW_S,
                    help="analysis window length in s (default 1.0; e.g. 0.75 or 1.5 for the "
                         "window-length sensitivity check). Needs >= 2 cycles at --rate-min.")
    ap.add_argument("--peak-rule", choices=PEAK_RULES, default="first",
                    help="autocorrelation peak used for vib_rate_fm (default: highest, as in "
                         "vibrato.py; 'first' = shortest lag; 'relative' = shortest lag with "
                         "height >= --peak-ratio x strongest)")
    ap.add_argument("--peak-ratio", type=float, default=0.5,
                    help="only for --peak-rule relative: the shortest-lag peak is chosen if its "
                         "height is at least this fraction of the strongest peak (default 0.5)")
    ap.add_argument("--rate-min", type=float, default=RATE_MIN_HZ,
                    help="lowest vibrato rate searched, autocorrelation and FFT (default 3 Hz; "
                         "upper limit 10 Hz)")
    ap.add_argument("--harmonics", type=int, default=None,
                    help="use only harmonics 1..N of those stored in the parquet (default: all; "
                         "see harmonic_limit.py)")
    ap.add_argument("--max-years", type=float, default=4.0,
                    help="analysed sample: yearDiff <= this (default 4), then singers with more "
                         "than one recording; applied before the window analysis ('none' via "
                         "--max-years -1 keeps all years)")
    ap.add_argument("--harmonic-limit", choices=["max", "p99.9", "p99", "recmedian", "none"],
                    default="max",
                    help="highest harmonic analysed = band limit of this vibrato extent of the "
                         "vibrato windows with amplitude data (default: largest window); "
                         "'none' keeps all stored harmonics (or --harmonics N)")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1)) # Allows for parallel processing
    ap.add_argument("--amp-all-eras", action="store_true",
                    help="compute amplitude features for all recordings (default: only "
                         "mic_era 2008-2018 and >=2019; earlier setups are unknown)")
    ap.add_argument("--min-vib-fraction", type=float, default=0.0,
                    help="df_final_vib keeps a recording only if more than this fraction "
                         "of its windows is classified as vibrato (default 0: at least "
                         "one 1 s vibrato window)")
    args = ap.parse_args()
    if args.max_years is not None and args.max_years < 0:
        args.max_years = None

    out = args.out_dir
    cache_dir = os.path.join(out, "features_cache")
    os.makedirs(cache_dir, exist_ok=True)
    if "--classifier" in sys.argv and not os.path.exists(args.classifier):
        sys.exit(f"classifier file not found: {os.path.abspath(args.classifier)}")
    tree, tree_src = load_tree(args.classifier)
    print(f"classifier: {tree_src}")
    if not args.from_windows:
        print(f"autocorrelation peak rule: {args.peak_rule}"
              + (f" (ratio {args.peak_ratio})" if args.peak_rule == "relative" else "")
              + f"; rate search {args.rate_min:g}-{RATE_MAX_HZ:g} Hz"
              + f"; window {args.window:g} s, step {args.step*1000:g} ms")
        if args.window < 2 / args.rate_min:
            print(f"WARNING: a {args.window:g} s window holds fewer than 2 cycles at "
                  f"{args.rate_min:g} Hz; the slowest rates cannot be estimated reliably")

    # ---------------- window table ----------------
    if args.from_windows:
        win = pd.read_parquet(args.from_windows)
        print(f"{win.rec_id.nunique()} recordings, {len(win)} windows from {args.from_windows}"
              + (f" (peak rule: {win.peak_rule.iloc[0]})" if "peak_rule" in win else ""))
    else:
        win = compute_windows(args, cache_dir)
        win["window_s"] = args.window
        win.to_parquet(os.path.join(out, "windows.parquet"), index=False)
        print(f"wrote windows.parquet ({len(win)} windows)")
    win = win.copy()
    meta_cols = [c for c in ["vpnummer", "days", "yearDiff", "mic_era", "meanF0",
                             "segment_duration_s"] + EXTRA_META if c in win]
    meta = win.groupby("rec_id")[meta_cols].first().reset_index()

    # ---------------- amplitude features: recordings from 2008 on only ----------
    if not args.amp_all_eras:
        no_amp = ~meta.mic_era.isin(AMP_ERAS)              # <2008 and unknown era
        drop_ids = set(meta.rec_id[no_amp])
        cols = [c for c in win.columns if c in AMP_COLS or c.startswith(("vae_h", "vae_depth_h"))]
        win.loc[win.rec_id.isin(drop_ids), cols] = np.nan
        print(f"amplitude features (RMS, Hilbert, VAE PCA): {int((~no_amp).sum())} recordings "
              f"from {', '.join(AMP_ERAS)}; set to missing for {int(no_amp.sum())} recordings "
              f"({meta.mic_era[no_amp].fillna('unknown').value_counts().to_dict()})")

    # ---------------- classifier + rate check ----------------
    win["is_vibrato"] = [bool(predict_tree(tree, r, e))
                         for r, e in zip(win.vib_rate_fm, win.vib_extent_fm)]
    if "logistic" in tree:                        # keep the probability too
        win["p_vibrato"] = [p_vibrato(tree, r, e) for r, e in zip(win.vib_rate_fm, win.vib_extent_fm)]
    # agreement with the FFT check: FFT bins are 1 / window wide (1 Hz for 1 s windows),
    # so a difference of up to half a bin is within one bin of the autocorrelation rate
    window_s = float(win.window_s.iloc[0]) if "window_s" in win else args.window
    half_bin = 0.5 / window_s
    diff = (win.vib_rate_fm - win.vib_rate_fm_fft).abs()
    win["rate_agree"] = np.where(diff.notna(), (diff <= half_bin).astype(float), np.nan)

    # ---------------- recording selection ----------------
    meta["Voice_Group"] = np.where(meta.meanF0 < A4, "Ten/Bari/Bass", "Sop/Mezzo/Alto")
    meta = select_sample(meta, args.max_years)                 # yearDiff <= 4, > 1 recording
    win = win[win.rec_id.isin(meta.rec_id)].copy()

    # ---------------- highest analysable harmonic (band limit) ----------------
    # from the vibrato windows of the analysed recordings with amplitude data
    amp_ids = set(meta.rec_id[meta.mic_era.isin(AMP_ERAS)]) if not args.amp_all_eras else set(meta.rec_id)
    vw = win[win.is_vibrato & win.rec_id.isin(amp_ids)]
    ext = vw.vib_extent_fm.dropna()
    stored_h = [int(c[5:]) for c in vae_cols(win)]
    lines = []
    if len(ext):
        stats = {"max": ext.max(), "p99.9": ext.quantile(.999), "p99": ext.quantile(.99),
                 "p95": ext.quantile(.95), "recmedian": vw.groupby("rec_id").vib_extent_fm.median().max()}
        names = {"max": "largest window extent", "p99.9": "99.9th percentile",
                 "p99": "99th percentile", "p95": "95th percentile",
                 "recmedian": "largest recording median"}
        lines.append(f"harmonic limit: {len(ext)} vibrato windows, {vw.rec_id.nunique()} recordings "
                     f"with amplitude data (analysed sample)")
        lines.append(f"{'':28s}{'extent (cents)':>15s}{'highest harmonic':>18s}")
        lines += [f"{names[k]:28s}{v:15.1f}{h_max(v):18d}" for k, v in stats.items()]
    if args.harmonic_limit != "none" and len(ext):
        n_keep = min(h_max(stats[args.harmonic_limit]), stored_h[-1])
        if h_max(stats[args.harmonic_limit]) > stored_h[-1]:
            lines.append(f"WARNING: band limit H{h_max(stats[args.harmonic_limit])} is above the "
                         f"highest stored harmonic H{stored_h[-1]}")
    else:
        n_keep = stored_h[-1]
    lines.append(f"-> harmonics analysed: H1-H{n_keep} (stored: H1-H{stored_h[-1]}; "
                 f"--harmonic-limit {args.harmonic_limit})")
    drop = [c for h in stored_h if h > n_keep for c in (f"vae_h{h}", f"vae_depth_h{h}") if c in win]
    win = win.drop(columns=drop)
    print("\n" + "\n".join(lines) + "\n")
    with open(os.path.join(out, "harmonic_limit.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # ---------------- regularity PCA (window level, fitted on all windows) ----
    reg_cols = ["sampen", "Det", "L"]
    complete = win[reg_cols].notna().all(axis=1)
    reg_scaler = StandardScaler().fit(win.loc[complete, reg_cols])
    reg_pca = PCA(n_components=3).fit(reg_scaler.transform(win.loc[complete, reg_cols]))
    orient(reg_pca, reg_cols, {0: "sampen"})      # Rmd's "RegPC1 * -1" -> regularity
    win["RegPC1_window"] = np.nan
    win.loc[complete, "RegPC1_window"] = reg_pca.transform(
        reg_scaler.transform(win.loc[complete, reg_cols]))[:, 0]

    # ---------------- recording tables ----------------
    def finish(agg):
        df = agg.merge(meta, on="rec_id")
        try:
            df["vpnummer"] = df.vpnummer.astype(int)
        except (ValueError, TypeError):
            pass
        return df

    all_rec = finish(aggregate(win))
    vib_rec = finish(aggregate(win[win.is_vibrato]))

    summ = (win.groupby("rec_id")
            .agg(n_windows=("window_idx", "size"),
                 n_valid=("vib_rate_fm", lambda x: x.notna().sum()),
                 n_vibrato=("is_vibrato", "sum"))
            .reset_index())
    summ["vibrato_fraction"] = summ.n_vibrato / summ.n_windows
    summ["in_df_final_vib"] = summ.vibrato_fraction > args.min_vib_fraction
    summ = summ.merge(meta[["rec_id", "vpnummer", "yearDiff", "mic_era", "Voice_Group"]], on="rec_id")
    vib_rec = vib_rec[vib_rec.rec_id.isin(summ.rec_id[summ.in_df_final_vib])].copy()

    # ---------------- VAE PCA (recording level, fitted on all windows) ----------
    am_cols = [f"VAE_Hilbert_{c[5:]}" for c in vae_cols(win)]
    n_pc = len(am_cols)
    pc_cols = [f"VAEPC{k+1}" for k in range(n_pc)]
    ok = all_rec[am_cols].notna().all(axis=1)
    am_scaler = StandardScaler().fit(all_rec.loc[ok, am_cols])
    am_pca = PCA(n_components=n_pc).fit(am_scaler.transform(all_rec.loc[ok, am_cols]))
    if n_pc == 3:                                 # as before
        orient(am_pca, am_cols, {0: "VAE_Hilbert_1", 1: "VAE_Hilbert_3", 2: "VAE_Hilbert_2"})
    else:                                         # PC1 positive on H1; others: largest loading positive
        for k in range(n_pc):
            ref = 0 if k == 0 else int(np.argmax(np.abs(am_pca.components_[k])))
            if am_pca.components_[k, ref] < 0:
                am_pca.components_[k] *= -1
    for df in (all_rec, vib_rec):
        m = df[am_cols].notna().all(axis=1)
        for c in pc_cols:
            df[c] = np.nan
        df.loc[m, pc_cols] = am_pca.transform(am_scaler.transform(df.loc[m, am_cols]))

    # ---------------- write ----------------
    cols = (["rec_id", "vpnummer", "yearDiff", "mic_era", "Voice_Group"]
            + [c for c in EXTRA_META if c in all_rec]
            + ["meanF0", "segment_duration_s",
               "vib_rate_fm_median", "vib_rate_fm_mean", "vib_rate_fm_std",
               "vib_rate_fm_fft_median", "rate_agree_fraction"] + SEG_COLS + [
               "vib_extent_fm_median", "vib_extent_fm_mean", "vib_extent_fm_std",
               "sampen_median", "Det_median", "L_median", "RegPC1",
               *am_cols, *pc_cols,
               "vib_extent_rmsDepth", "n_windows_used"])
    for df, name in ((all_rec, "df_final.csv"), (vib_rec, "df_final_vib.csv")):
        df.sort_values(["vpnummer", "yearDiff"])[cols].to_csv(os.path.join(out, name), index=False)
    summ.to_csv(os.path.join(out, "vibrato_window_summary.csv"), index=False)
    pd.DataFrame(reg_pca.components_, columns=reg_cols, index=["PC1", "PC2", "PC3"]).assign(
        explained_variance=reg_pca.explained_variance_ratio_).to_csv(
        os.path.join(out, "pca_loadings_reg.csv"))
    pd.DataFrame(am_pca.components_, columns=am_cols, index=[f"PC{k+1}" for k in range(n_pc)]).assign(
        eigenvalue=am_pca.explained_variance_,
        explained_variance=am_pca.explained_variance_ratio_).to_csv(
        os.path.join(out, "pca_loadings_am.csv"))

    # ---------------- report ----------------
    valid = win.vib_rate_fm.notna()
    print(f"\nwindows: {len(win)} total, {int(valid.sum())} with a valid rate, "
          f"{int(win.is_vibrato.sum())} classified as vibrato "
          f"({100 * win.is_vibrato.sum() / max(valid.sum(), 1):.1f} % of valid)")
    vg = win.merge(meta[["rec_id", "Voice_Group"]], on="rec_id")
    print("vibrato windows by voice group (% of valid windows):")
    print((vg[vg.vib_rate_fm.notna()].groupby("Voice_Group").is_vibrato.mean() * 100)
          .round(1).to_string())
    print("recordings per microphone era:", meta.mic_era.value_counts(dropna=False).to_dict())
    print(f"recordings with VAE features: df_final {int(all_rec.VAEPC1.notna().sum())}, "
          f"df_final_vib {int(vib_rec.VAEPC1.notna().sum())}; "
          f"VAE PCA fitted on {int(ok.sum())} recordings")
    print(f"VAE PCA over H1-H{n_pc}; eigenvalues: "
          + ", ".join(f"PC{k+1} {v:.2f}" for k, v in enumerate(am_pca.explained_variance_)))
    print(f"df_final.csv: {len(all_rec)} recordings; df_final_vib.csv: {len(vib_rec)} recordings "
          f"(vibrato fraction > {args.min_vib_fraction})")


if __name__ == "__main__":
    main()
