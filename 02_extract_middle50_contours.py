#!/usr/bin/env python3
"""
02_extract_middle50_contours.py

Final segmentation + per-recording signal extraction for the vibrato pipeline.

Segmentation (per "dreiklang" recording, trial '2'):
    1. selectMiddleTrial           (unchanged from initial submission, only necessary for 2012-2013 files)
    2. reference pitch = median of voiced frames within 250 ms centred on the
       midpoint of the middle trial's pitch contour. Previously: Frequency of middle frame
    3. sustained interval = frames above a threshold halfway between a whole
       step (9:8) and a minor third (6:5) below the reference (~260 cents). 
       In the initial submission, this was a minor third, which overestimated the middle sample if the reference pitch was low
    4. middle 50 % of that interval

Saved per recording in pitch_contours_middle50.parquet:
In the initial submission, the measures were calculated on rolling windows 
    identification  filename, id, date (raw string from the filename), trial,
                    segment_start_s, segment_end_s (relative to recording start),
                    segment_duration_s
    pitch           pitch_contour (Hz, 0 = unvoiced; Praat 1 ms step, floor
                    60 Hz, ceiling 1000 Hz as in returnContour), fs_contour
                    (true frame rate = 1 / time step), pitch_t0_s (time of the
                    first contour frame relative to segment start),
                    fs_contour_legacy (VibratoWorkflow.py's formula, for comparison)
    level           meanF0 (mean of voiced frames in the middle 50 %), refF0
    vibrato rate    vibRate_global (autocorrVib3HzLocal on the whole contour)
    RMS             rms_contour: Hanning-weighted RMS of the loudness-normalised
                    audio with the pitch contour's own window (3 / 60 Hz = 50 ms),
                    centred on every pitch frame -> same length, sampling rate
                    (fs_contour) and start (pitch_t0_s) as pitch_contour;
                    rms_window_s
    Hilbert         hilbert_f0, hilbert_2f0, hilbert_3f0, ... (one per harmonic; --harmonics N,
                    default 3, or --max-freq F: every harmonic whose band h*F0 + F0/2 stays below
                    F Hz and the Nyquist frequency, e.g. --max-freq 8000; harmonics above that
                    are stored as all-NaN contours; 03 chooses the highest usable one from the
                    vibrato extent of the analysed sample): |hilbert| of the
                    loudness-normalised audio band-passed at h*meanF0 +- meanF0/2
                    (as in analyze_vibrato_amp) at full fidelity, then smoothed with
                    the same 50 ms Hanning window on the pitch frames (weighted
                    amplitude average); fs_hilbert = fs_contour
    audio           audio (raw segment, float32 in [-1, 1]), samplerate,
                    loudness_lufs (integrated loudness before normalising to
                    -23 LUFS)

Next step: the anonymisation script (vpnummer instead of names, start of studies,
yearDiff, mic_era; identifying columns dropped), which writes the analysis object
for 03_features_comp.py. This file contains names and dates: keep it local.

Also writes segmentation_plots/<wav stem>.png (QC figure) and, if anything
fails, segmentation_failures.csv.

Load later with:
    df = pd.read_parquet("pitch_contours_middle50.parquet")
    contour = np.asarray(df.loc[0, "pitch_contour"])
"""

import os
import glob
import math
import argparse
import traceback

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # must be set before importing pyplot
import matplotlib.pyplot as plt
import statsmodels.api as sm
import pyloudnorm as pyln
from scipy.io.wavfile import read
from scipy.signal import hilbert, find_peaks, butter, filtfilt, fftconvolve
from parselmouth import Sound
from parselmouth.praat import call

# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
TRIAL = "2"                       # "dreiklang" trials, as in VibratoWorkflow.py
OUT_PARQUET = "pitch_contours_middle50.parquet"   # input for the anonymisation script (local)
PLOT_DIR = "segmentation_plots"

REF_WINDOW_S = 0.25               # reference = median F0 within +-125 ms
MINOR_THIRD_CENTS = 1200 * np.log2(6 / 5)
WHOLE_STEP_CENTS = 1200 * np.log2(9 / 8)
INTERVAL_CENTS = (WHOLE_STEP_CENTS + MINOR_THIRD_CENTS) / 2   # ~260 cents

HARMONICS = (1, 2, 3)             # --harmonics N -> (1, ..., N)


def hilbert_col(h):
    """Column name of harmonic h: hilbert_f0, hilbert_2f0, hilbert_3f0, ..."""
    return "hilbert_f0" if h == 1 else f"hilbert_{h}f0"
TARGET_LUFS = -23.0               # as in extract_vibrato_windows
PITCH_FLOOR_HZ = 60.0             # Praat pitch floor for the stored contour
PERIODS_PER_WINDOW = 3            # Praat "To Pitch" (AC, Hanning) window = 3 / floor
MIN_LOUDNESS_S = 0.4              # pyloudnorm needs at least one 400 ms block


def moving_average(a, n=3):
    ret = np.cumsum(a, dtype=float)
    ret[n:] = ret[n:] - ret[:-n]
    return ret[n - 1:] / n


# --------------------------------------------------------------------------
# Segmentation
# --------------------------------------------------------------------------
def select_middle_trial(wav_filename):
    """selectMiddleTrial from VibratoWorkflow.py, also returning plot info."""
    samplerate, data = read(wav_filename)
    if data.ndim > 1:  # stereo -> left channel
        data = data[:, 0]

    amplitude_envelope = np.abs(hilbert(data))
    env_smooth = moving_average(amplitude_envelope, n=round(samplerate / 2))

    peak_threshold = env_smooth.max() / 2**3
    a1 = np.where(env_smooth < peak_threshold, 0, env_smooth)
    peaks = find_peaks(a1)[0]
    if peaks.size == 0:
        raise ValueError("selectMiddleTrial: no envelope peaks found")
    peak_index = peaks[np.argmin(np.abs(peaks - round(len(a1) / 2)))]

    trial_threshold = env_smooth[peak_index] / 2**4
    a = np.where(env_smooth < trial_threshold, 0, env_smooth)

    zeros_before = np.where(a[:peak_index] == 0)[0]
    start = zeros_before[-1] if zeros_before.size else 0
    zeros_after = np.where(a[peak_index:] == 0)[0]
    finish = peak_index + zeros_after[0] if zeros_after.size else len(data)

    info = dict(data=data, envelope=env_smooth, peak_threshold=peak_threshold,
                trial_threshold=trial_threshold, peak_index=peak_index,
                start=int(start), finish=int(finish))
    return samplerate, data[start:finish], info


def isolate_middle50(samplerate, middle_trial):
    """Final segmentation: 250 ms median reference, ~260 cent threshold."""
    sound = Sound(middle_trial, samplerate)
    pitch = call(sound, "To Pitch", 0.0, 60, 1000)
    contour = pitch.selected_array["frequency"]
    times = pitch.xs()                     # frame centres, s from trial start

    mid_index = round(len(contour) / 2)
    in_win = np.where(np.abs(times - times[mid_index]) <= REF_WINDOW_S / 2)[0]
    ref_lo, ref_hi = in_win[0], in_win[-1] + 1
    win_vals = contour[ref_lo:ref_hi]
    win_vals = win_vals[win_vals > 0]
    if win_vals.size == 0:
        raise ValueError("no voiced frames in the 250 ms reference window")
    ref_freq = float(np.median(win_vals))
    threshold_freq = ref_freq / 2 ** (INTERVAL_CENTS / 1200)

    below_before = np.where(contour[:mid_index] < threshold_freq)[0]
    if below_before.size == 0:
        raise ValueError("no frame below threshold before the midpoint")
    begin_interval = below_before[-1]
    below_after = np.where(contour[mid_index:] < threshold_freq)[0]
    end_interval = mid_index + below_after[0] if below_after.size else len(contour)

    begin50 = begin_interval + round((end_interval - begin_interval) * 0.25)
    end50 = begin_interval + round((end_interval - begin_interval) * 0.75)

    # Map contour frames to audio samples via the frame times themselves.
    # (VibratoWorkflow.py used index * fs_audio / fs_contour, which ignores the offset
    # of the first frame and shifts the cut by ~10-25 ms.)
    begin_audio = int(round(times[begin50] * samplerate))
    end_audio = int(round(times[min(end50, len(times) - 1)] * samplerate))
    middle50 = middle_trial[begin_audio:end_audio]

    seg = contour[begin50:end50]
    voiced_seg = seg[seg > 0]
    if voiced_seg.size == 0:
        raise ValueError("middle 50% contains no voiced frames")
    mean_f0 = float(voiced_seg.mean())

    info = dict(contour=contour, times=times, ref_lo=int(ref_lo), ref_hi=int(ref_hi),
                ref_freq=ref_freq, threshold_freq=threshold_freq,
                begin_interval=int(begin_interval), end_interval=int(end_interval),
                begin50=int(begin50), end50=int(end50),
                begin_audio=begin_audio, end_audio=end_audio)
    return middle50, mean_f0, info


# --------------------------------------------------------------------------
# Signal extraction (functions as in VibratoWorkflow.py)
# --------------------------------------------------------------------------
def return_contour(data, samplerate):
    sound = Sound(data, samplerate)
    pitch = call(sound, "To Pitch", 0.001, PITCH_FLOOR_HZ, 1000)
    contour = pitch.selected_array["frequency"]
    fs_true = 1.0 / pitch.dt
    fs_legacy = contour.size / sound.values.size * sound.sampling_frequency
    return contour, fs_true, fs_legacy, float(pitch.xs()[0])


def autocorrVib3HzLocal(pitch_contour, f_s_contour):
    x = pitch_contour
    n = len(x)
    acorr = sm.tsa.acf(x, nlags=n - 1)
    highCI = 1.96 / math.sqrt(n)
    frame10Hz = math.floor(f_s_contour / 10)
    frame3Hz = math.floor(f_s_contour / 3)
    acorr_segment = acorr[frame10Hz:frame3Hz]
    peaks, _ = find_peaks(acorr_segment)
    vibratoFreq = np.nan
    if len(peaks) > 0:
        peak_values = acorr_segment[peaks]
        valid = np.where(peak_values > highCI)[0]
        if len(valid) > 0:
            best = valid[np.argmax(peak_values[valid])]
            vibratoFreq = f_s_contour / (peaks[best] + frame10Hz)
    return vibratoFreq


def rms_contour(audio, sr, t0, fs_contour, n_frames, floor_hz=PITCH_FLOOR_HZ):
    """Hanning-weighted RMS with the pitch analysis window (3 / floor_hz), centred on
    the pitch frames t0 + k / fs_contour: one RMS value per pitch value, covering
    the same audio. Odd-length kernel, so the centre sample is the frame time."""
    x = np.asarray(audio, dtype=float)
    n = int(round(PERIODS_PER_WINDOW / floor_hz * sr)) | 1 # Here we define an odd number of samples to ensure a centered 50 ms window, like in the pitch contour
    w = np.hanning(n)
    # power = np.convolve(x ** 2, w, mode="same") / w.sum() # This is extremely slow
    power = fftconvolve(x ** 2, w, mode="same") / w.sum() # This is much faster
    idx = np.clip(np.round((t0 + np.arange(n_frames) / fs_contour) * sr).astype(int), 0, len(x) - 1)
    return np.sqrt(np.maximum(power[idx], 0)).astype(np.float32)


def frame_mean(env, sr, t0, fs_contour, n_frames, floor_hz=PITCH_FLOOR_HZ):
    """Hanning-weighted mean (amplitude average) of an envelope over the pitch window
    (3 / floor_hz), centred on the pitch frames t0 + k / fs_contour."""
    e = np.asarray(env, dtype=float)
    n = int(round(PERIODS_PER_WINDOW / floor_hz * sr)) | 1
    w = np.hanning(n)
    smooth = fftconvolve(e, w, mode="same") / w.sum()
    idx = np.clip(np.round((t0 + np.arange(n_frames) / fs_contour) * sr).astype(int), 0, len(e) - 1)
    return np.maximum(smooth[idx], 0).astype(np.float32)


def bandpass_filter(signal, fs, f_center, bandwidth=1.0, order=4):
    nyquist = fs / 2
    low = max((f_center - bandwidth / 2) / nyquist, 1e-6)
    high = min((f_center + bandwidth / 2) / nyquist, 0.999999)
    if low >= high:
        raise ValueError(f"invalid bandpass around {f_center:.1f} Hz")
    b, a = butter(order, [low, high], btype="band")
    return filtfilt(b, a, signal)


def to_float_audio(x):
    """Integer PCM -> float in [-1, 1]; float input is passed through."""
    if np.issubdtype(x.dtype, np.integer):
        return x.astype(np.float64) / np.iinfo(x.dtype).max
    return x.astype(np.float64)


def harmonics_below(mean_f0, sr, max_freq):
    """Harmonics 1..H whose band-pass (h*F0 +- F0/2) stays below max_freq and Nyquist."""
    top = min(max_freq, 0.999 * sr / 2)
    return tuple(range(1, max(1, int((top - mean_f0 / 2) // mean_f0)) + 1))


def extract_signals(middle50, sr, mean_f0, harmonics=HARMONICS):
    contour, fs_contour, fs_legacy, t0 = return_contour(middle50, sr)
    vib_rate = autocorrVib3HzLocal(contour, fs_contour)

    audio = to_float_audio(middle50)
    duration = audio.size / sr
    if duration < MIN_LOUDNESS_S:
        raise ValueError(f"middle 50% is {duration:.2f} s; loudness "
                         f"normalisation needs >= {MIN_LOUDNESS_S} s")
    loudness = pyln.Meter(sr).integrated_loudness(audio)
    audio_norm = pyln.normalize.loudness(audio, loudness, TARGET_LUFS)

    rms = rms_contour(audio_norm, sr, t0, fs_contour, contour.size)

    hilb = {}
    for h in harmonics:                    # full fidelity, then the pitch window on the pitch frames
        env = np.abs(hilbert(bandpass_filter(audio_norm, sr, h * mean_f0, mean_f0)))
        hilb[h] = frame_mean(env, sr, t0, fs_contour, contour.size)
    fs_hilbert = fs_contour

    return dict(
        pitch_contour=contour.astype(np.float32),
        fs_contour=float(fs_contour),
        pitch_t0_s=t0,
        fs_contour_legacy=float(fs_legacy),
        vibRate_global=float(vib_rate),
        rms_contour=rms,
        rms_window_s=PERIODS_PER_WINDOW / PITCH_FLOOR_HZ,
        **{hilbert_col(h): hilb[h] for h in harmonics},
        fs_hilbert=float(fs_hilbert),
        audio=audio.astype(np.float32),
        samplerate=int(sr),
        loudness_lufs=float(loudness),
    )


# --------------------------------------------------------------------------
# QC plot
# --------------------------------------------------------------------------
def voiced(x):
    x = np.asarray(x, dtype=float).copy()
    x[x <= 0] = np.nan
    return x


def plot_segmentation(title, sr, sel, iso, rec, out_path):
    fig, axes = plt.subplots(4, 1, figsize=(12, 14))
    t_trial = sel["start"] / sr          # all times relative to recording start
    t_seg = t_trial + iso["begin_audio"] / sr

    # (0) selectMiddleTrial
    ax = axes[0]
    data, env = sel["data"], sel["envelope"]
    step = max(1, len(data) // 200_000)
    ax.plot(np.arange(0, len(data), step) / sr, data[::step], color="0.75", lw=0.4,
            label="waveform")
    ax.plot(np.arange(len(env)) / sr, env, color="C0", lw=1.2,
            label="Hilbert envelope (0.5 s moving avg)")
    ax.axhline(sel["peak_threshold"], color="C1", ls="--", lw=1,
               label="peak threshold (max / 8)")
    ax.axhline(sel["trial_threshold"], color="C2", ls=":", lw=1,
               label="trial boundary threshold (peak / 16)")
    ax.plot(sel["peak_index"] / sr, env[sel["peak_index"]], "kv", ms=8,
            label="peak closest to midpoint")
    ax.axvspan(sel["start"] / sr, sel["finish"] / sr, color="C0", alpha=0.12,
               label="selected middle trial")
    ax.set_title("selectMiddleTrial")
    ax.set_ylabel("Amplitude")
    ax.legend(loc="upper right", fontsize=7)

    # (1) full contour of the middle trial, middle 50 % in red
    ax = axes[1]
    tc = t_trial + iso["times"]
    c = voiced(iso["contour"])
    b50, e50 = iso["begin50"], iso["end50"]
    ax.plot(tc, c, color="0.3", lw=1, label="pitch contour (middle trial)")
    ax.axvspan(tc[iso["begin_interval"]], tc[min(iso["end_interval"], len(tc) - 1)],
               color="C1", alpha=0.08, label="sustained interval")
    ax.axvspan(tc[iso["ref_lo"]], tc[iso["ref_hi"] - 1], color="C2", alpha=0.35,
               label="250 ms reference window")
    ax.axhline(iso["ref_freq"], color="C2", lw=0.8,
               label=f"reference {iso['ref_freq']:.1f} Hz")
    ax.axhline(iso["threshold_freq"], color="C1", ls="--", lw=1,
               label=f"threshold {iso['threshold_freq']:.1f} Hz "
                     f"({INTERVAL_CENTS:.0f} cents below)")
    ax.plot(tc[b50:e50], c[b50:e50], color="red", lw=2,
            label=f"middle 50% ({rec['segment_duration_s']:.2f} s)")
    ax.set_title("Pitch contour of middle trial, middle 50% in red")
    ax.set_ylabel("F0 (Hz)")
    ax.legend(loc="lower center", fontsize=7)

    # (2) saved pitch contour
    ax = axes[2]
    pc = np.asarray(rec["pitch_contour"])
    tp = t_seg + rec["pitch_t0_s"] + np.arange(pc.size) / rec["fs_contour"]
    ax.plot(tp, voiced(pc), color="red", lw=1)
    rate = rec["vibRate_global"]
    rate_txt = f"{rate:.2f} Hz" if np.isfinite(rate) else "n/a"
    ax.set_title(f"Saved pitch contour: mean F0 {rec['meanF0']:.1f} Hz, "
                 f"global vibrato rate {rate_txt}")
    ax.set_ylabel("F0 (Hz)")

    # (3) saved amplitude envelopes, each divided by its mean
    ax = axes[3]
    y = np.asarray(rec["rms_contour"], dtype=float)
    ax.plot(tp, y / y.mean(), color="0.2", lw=1.2,
            label=f"RMS contour ({1000 * rec['rms_window_s']:.0f} ms Hanning, pitch frames)")
    for key, lbl, col in [("hilbert_f0", "Hilbert f0", "C0"),
                          ("hilbert_2f0", "Hilbert 2f0", "C1"),
                          ("hilbert_3f0", "Hilbert 3f0", "C2")]:
        y = np.asarray(rec[key], dtype=float)
        m = y[y > 0].mean() if np.any(y > 0) else 1.0
        ax.plot(tp, y / m, color=col, lw=1, label=lbl)
    ax.set_title("Saved amplitude envelopes (each divided by its mean)")
    ax.set_ylabel("Relative amplitude")
    ax.legend(loc="upper right", fontsize=7, ncol=4)

    for ax in axes:
        ax.set_xlabel("Time (s)")
    axes[3].set_xlim(axes[2].get_xlim())
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def parse_name(basename):
    stem = os.path.splitext(basename)[0]
    parts = stem.split("&")
    vp_id = parts[0] if len(parts) > 0 else None
    date = parts[1] if len(parts) > 1 else None
    return stem, vp_id, date, stem[-1]


def plot_title(basename):
    """File name without the id and date fields: 'id&date&rest.wav' -> 'rest.wav'."""
    stem, ext = os.path.splitext(basename)
    parts = stem.split("&")
    return "&".join(parts[2:]) + ext if len(parts) > 2 else basename


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default=os.getcwd(), help="folder with .wav files")
    parser.add_argument("--no-plots", action="store_true", help="skip QC figures")
    parser.add_argument("--harmonics", type=int, default=len(HARMONICS),
                        help="Hilbert envelopes of harmonics 1..N (default 3)")
    parser.add_argument("--max-freq", type=float, default=None,
                        help="instead of --harmonics: every harmonic whose band stays below this "
                             "frequency (Hz) and the recording's Nyquist frequency, e.g. 8000")
    args = parser.parse_args()
    if args.max_freq:
        print(f"Hilbert envelopes: all harmonics with band edge below {args.max_freq:g} Hz")

    os.chdir(args.dir)
    os.makedirs(PLOT_DIR, exist_ok=True)

    wav_files = sorted(f for f in glob.glob("*.wav")
                       if os.path.splitext(f)[0][-1] == TRIAL)
    print(f"{len(wav_files)} files with trial '{TRIAL}'")

    records, failures = [], []
    for n, path in enumerate(wav_files, 1):
        basename = os.path.basename(path)
        stem, vp_id, date, trial = parse_name(basename)
        try:
            sr, data = read(path)
            if len(data) / sr < 0.2:
                raise ValueError("recording shorter than 0.2 s")
            sr, middle_trial, sel = select_middle_trial(path)
            middle50, mean_f0, iso = isolate_middle50(sr, middle_trial)
            rec = dict(
                filename=basename, id=vp_id, date=date, trial=trial,
                segment_start_s=(sel["start"] + iso["begin_audio"]) / sr,
                segment_end_s=(sel["start"] + iso["end_audio"]) / sr,
                segment_duration_s=middle50.size / sr,
                meanF0=mean_f0, refF0=iso["ref_freq"],
            )
            harm = (harmonics_below(mean_f0, sr, args.max_freq) if args.max_freq
                    else tuple(range(1, args.harmonics + 1)))
            rec.update(extract_signals(middle50, sr, mean_f0, harm))
            records.append(rec)
            if not args.no_plots:
                plot_segmentation(plot_title(basename), sr, sel, iso, rec,
                                  os.path.join(PLOT_DIR, f"{stem}.png"))
            print(f"[{n}/{len(wav_files)}] ok    {basename}  "
                  f"{rec['segment_duration_s']:.2f} s, F0 {mean_f0:.1f} Hz")
        except Exception as e:
            failures.append(dict(filename=basename, error=repr(e),
                                 traceback=traceback.format_exc()))
            print(f"[{n}/{len(wav_files)}] FAIL  {basename}: {e}")

    if records:
        # same Hilbert columns in every row: harmonics a recording does not have (above
        # --max-freq / Nyquist) are all-NaN contours of the pitch contour's length
        h_top = max(int(k[8:-2]) if k != "hilbert_f0" else 1
                    for r in records for k in r if k.startswith("hilbert_") and k.endswith("f0"))
        for r in records:
            for h in range(1, h_top + 1):
                r.setdefault(hilbert_col(h), np.full(len(r["pitch_contour"]), np.nan, dtype=np.float32))
        df_out = pd.DataFrame(records)
        df_out = df_out[[c for c in df_out if not c.startswith("hilbert_") or c == "fs_hilbert"]
                        + [hilbert_col(h) for h in range(1, h_top + 1)]]
        df_out.to_parquet(OUT_PARQUET, index=False)
        print(f"Hilbert envelopes stored: H1-H{h_top}")
        print(f"Saved {len(records)} recordings to {OUT_PARQUET} (next: anonymisation script)")
    if failures:
        pd.DataFrame(failures).to_csv("segmentation_failures.csv", index=False)
        print(f"{len(failures)} failures logged to segmentation_failures.csv")


if __name__ == "__main__":
    main()
