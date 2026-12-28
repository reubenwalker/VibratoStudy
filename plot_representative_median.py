#!/usr/bin/env python3
"""
plot_representative.py

One figure with the two representative singers, stacked, each block with its own title:
    Treble:      pitch contour (cents re mean) and the H5 and H6 envelopes
    Non-Treble:  pitch contour (cents re mean) and the H2, H5 and H6 envelopes
    (envelopes as amplitude depth, % re linear trend; harmonics set with --treble-harmonics
     and --nontreble-harmonics)

Columns: every recording of the singer up to --max-years, in order of years of study. Each
panel shows the longest stretch of perceptual vibrato in that recording: the longest run of
consecutive 1 s windows classified as vibrato in the 03 run (windows.parquet), from the start
of its first window to the end of its last. Recordings without a vibrato window are left out.
With --middle S only the middle S seconds of that stretch are shown (the whole stretch if it is
shorter). With --first N only the first N recordings that have a vibrato window are shown.
With --pick median each panel instead shows the single 1 s vibrato window whose extent (VFE) is
closest to the recording's median VFE over its vibrato windows (the recording value that enters
the statistics); pitch and amplitude rows show that same window.
Panel widths are proportional to the stretch's duration, so the time scale (and therefore the
apparent vibrato rate) is the same in every panel.

Vibrato windows: the classifier JSON if given (--classifier), otherwise a valid rate and an
extent above --threshold cents (13, the depth-1 tree on expert ratings).
The pitch rows share one y-axis, and each harmonic's rows share theirs across both singers.
Recordings before 2008 have no amplitude analysis: their envelope panels are left empty.

Other singers / non-vibrato examples
    --singers A B [...] with --titles "..." "..." and --harmonics H ... (default: none, pitch
    only) plots any singers instead of the Treble / Non-Treble pair.
    --window-set all uses every window with a valid rate and extent instead of the vibrato
    windows (for singers with little or no vibrato); --threshold-lines draws the vibrato
    threshold (+- threshold cents around the mean) on the pitch rows.
    --ends shows only each singer's first and last recording; --full shows the whole middle-50 %
    segment; --highlight-vibrato shades the time covered by windows classified as vibrato.

Usage
    python plot_representative.py --treble 528 --nontreble 533 \
        --parquet pitch_contours_middle50_rms20261201.parquet --windows run_first_3/windows.parquet
    (add --middle 2 for the middle 2 s of each stretch)
Writes representative_development.pdf
"""
import json
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H_COLOURS = {1: "#E69F00", 2: "#D55E00", 3: "#CC79A7", 4: "#56B4E9", 5: "#0072B2", 6: "#009E73",
             7: "#F0E442", 8: "#999999"}            # Okabe-Ito; pitch in black
AMP_ERAS = ("2008-2018", ">=2019")


def hilbert_col(h):
    return "hilbert_f0" if h == 1 else f"hilbert_{h}f0"


def env_row(h):
    return (hilbert_col(h), f"H{h} envelope (%)", H_COLOURS.get(h, "#555555"))


def cents(y):
    y = np.where(y > 0, y, np.nan)                      # unvoiced frames as gaps
    c = 1200 * np.log2(y)
    return c - np.nanmean(c)                            # centred on the mean of the stretch


def depth(y):
    tt = np.arange(y.size)
    ok = np.isfinite(y)
    trend = np.polyval(np.polyfit(tt[ok], y[ok], 1), tt)
    return 100 * (y / trend - 1)                        # % deviation from the linear trend


def vibrato_rule(path, threshold):
    if path:
        with open(path) as f:
            tree = json.load(f)["tree"]

        def rule(rate, ext):
            if not (np.isfinite(rate) and np.isfinite(ext)):
                return False
            vals, d = {"rate_hz": rate, "extent_cents": ext}, tree
            while not d["leaf"]:
                d = d["if_less_or_equal"] if vals[d["feature"]] <= d["threshold"] else d["if_greater"]
            return bool(d["label"])
        return rule
    return lambda rate, ext: bool(np.isfinite(rate) and np.isfinite(ext) and ext > threshold)


def longest_run(idx):
    """Longest run of consecutive window indices -> (first, last) index, or None."""
    idx = np.sort(np.asarray(idx))
    if idx.size == 0:
        return None
    breaks = np.where(np.diff(idx) != 1)[0]
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks, idx.size - 1]
    k = np.argmax(ends - starts)
    return idx[starts[k]], idx[ends[k]]


def to_days(x):
    if pd.api.types.is_timedelta64_dtype(x):
        return x.dt.days.astype(int)
    if pd.api.types.is_numeric_dtype(x):
        return x.astype(int)
    return pd.to_timedelta(x).dt.days.astype(int)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--treble", help="vpnummer of the treble singer")
    ap.add_argument("--nontreble", help="vpnummer of the non-treble singer")
    ap.add_argument("--singers", nargs="+", help="instead of --treble/--nontreble: any singers, one block each")
    ap.add_argument("--titles", nargs="+", help="block titles for --singers")
    ap.add_argument("--harmonics", type=int, nargs="*", default=[],
                    help="envelope rows for --singers (default: none, pitch only)")
    ap.add_argument("--window-set", choices=["vibrato", "all"], default="vibrato",
                    help="windows to choose from: vibrato windows (default) or all windows with "
                         "a valid rate and extent")
    ap.add_argument("--ends", action="store_true",
                    help="show only the first and the last recording of each singer")
    ap.add_argument("--full", action="store_true",
                    help="show the whole middle-50 %% segment instead of a selected stretch")
    ap.add_argument("--highlight-vibrato", action="store_true",
                    help="shade the time covered by 1 s windows classified as vibrato")
    ap.add_argument("--threshold-lines", action="store_true",
                    help="draw +- the vibrato threshold (cents) on the pitch rows")
    ap.add_argument("--parquet", default="pitch_contours_middle50_rms.parquet")
    ap.add_argument("--windows", default="run_first_3/windows.parquet",
                    help="windows.parquet of the 03 run (window rates and extents)")
    ap.add_argument("--classifier", default=None, help="optional classifier JSON (tree)")
    ap.add_argument("--threshold", type=float, default=13.0,
                    help="vibrato: extent above this (cents), if no --classifier")
    ap.add_argument("--max-years", type=float, default=4.0)
    ap.add_argument("--pick", choices=["longest", "median"], default="longest",
                    help="longest: longest stretch of vibrato windows (default); median: the 1 s "
                         "vibrato window whose VFE is closest to the recording's median VFE")
    ap.add_argument("--first", type=int, default=None,
                    help="show only the first N recordings (with a vibrato window) per singer")
    ap.add_argument("--middle", type=float, default=None,
                    help="show only the middle S seconds of each vibrato stretch")
    ap.add_argument("--treble-harmonics", type=int, nargs="*", default=[5, 6],
                    help="envelope rows for the treble singer (default: 5 6)")
    ap.add_argument("--nontreble-harmonics", type=int, nargs="*", default=[2, 5, 6],
                    help="envelope rows for the non-treble singer (default: 2 5 6)")
    ap.add_argument("--out", default="representative_development.pdf")
    ap.add_argument("--fig-width", type=float, default=None,
                    help="figure width in inches (default: from the panel durations, "
                         "2.2 in per second; set e.g. 7 so text keeps its size in the paper)")
    ap.add_argument("--font-size", type=float, default=10,
                    help="base font size in pt (default 10); e.g. 14 to match the R figures "
                         "(ggplot base_size 15 at 9.25 in width)")
    args = ap.parse_args()
    fsz = args.font_size
    plt.rcParams.update({"font.size": fsz, "axes.labelsize": fsz, "axes.titlesize": fsz,
                         "xtick.labelsize": 0.85 * fsz, "ytick.labelsize": 0.85 * fsz,
                         "legend.fontsize": 0.85 * fsz, "figure.titlesize": 1.1 * fsz})
    if not args.singers and not (args.treble and args.nontreble):
        ap.error("give --treble and --nontreble, or --singers")

    harm = (sorted(set(args.harmonics)) if args.singers
            else sorted(set(args.treble_harmonics) | set(args.nontreble_harmonics)))
    cols = ["vpnummer", "yearDiff", "dateDiff", "mic_era", "pitch_contour", "fs_contour",
            "pitch_t0_s"] + [hilbert_col(h) for h in harm]
    df = pd.read_parquet(args.parquet, columns=cols)
    df["vpnummer"] = df["vpnummer"].astype(str)
    # recording id as in 03: vpnummer + days since the singer's first recording
    df["rec_id"] = df.vpnummer + "_d" + to_days(df.dateDiff).astype(str).str.zfill(5)
    df["rec_id"] = df.rec_id + df.groupby("rec_id").cumcount().map(lambda k: "" if k == 0 else f"_{k}")

    win = pd.read_parquet(args.windows, columns=["rec_id", "window_idx", "window_start",
                                                 "vib_rate_fm", "vib_extent_fm"])
    window_s = 1.0
    try:
        window_s = float(pd.read_parquet(args.windows, columns=["window_s"]).window_s.iloc[0])
    except Exception:
        pass
    rule = vibrato_rule(args.classifier, args.threshold)
    win["is_vib"] = [rule(r, e) for r, e in zip(win.vib_rate_fm, win.vib_extent_fm)]
    win_vib = win[win.is_vib]                                # for --highlight-vibrato
    if args.window_set == "vibrato":
        win = win[[rule(r, e) for r, e in zip(win.vib_rate_fm, win.vib_extent_fm)]]
    else:                                                    # every window with a valid estimate
        win = win[np.isfinite(win.vib_rate_fm) & np.isfinite(win.vib_extent_fm)]
    kind = "vibrato" if args.window_set == "vibrato" else "valid"

    def stretches(sid):
        rec = df[(df.vpnummer == str(sid)) & (df.yearDiff <= args.max_years)].sort_values("yearDiff")
        if rec.empty:
            raise SystemExit(f"singer {sid}: no recordings up to {args.max_years:g} years")
        if args.ends and len(rec) > 1:
            rec = rec.iloc[[0, -1]]
        out = []
        for _, r in rec.iterrows():
            if args.first and len(out) >= args.first:
                break
            w = win[win.rec_id == r.rec_id]
            run = longest_run(w.window_idx)
            if run is None:
                print(f"singer {sid}, {r.yearDiff:.2f} years: no {kind} window, left out")
                continue
            if args.pick == "median":                              # window closest to the median VFE
                med = w.vib_extent_fm.median()
                k = (w.vib_extent_fm - med).abs().idxmin()
                run = (w.at[k, "window_idx"], w.at[k, "window_idx"])
                print(f"singer {sid}, {r.yearDiff:.2f} years: median VFE {med:.1f} cents; "
                      f"window {run[0]} at {w.at[k, 'window_start']:.2f} s, VFE {w.at[k, 'vib_extent_fm']:.1f} cents "
                      f"({len(w)} {kind} windows)")
            t_start = float(w.loc[w.window_idx == run[0], "window_start"].iloc[0])
            t_end = float(w.loc[w.window_idx == run[1], "window_start"].iloc[0]) + window_s
            fs = float(r.fs_contour)
            a = max(0, int(round((t_start - r.pitch_t0_s) * fs)))
            b = min(len(r.pitch_contour), int(round((t_end - r.pitch_t0_s) * fs)))
            if args.full:                                      # the whole middle-50 % segment
                a, b = 0, len(r.pitch_contour)
            full = (b - a) / fs
            # time spans covered by vibrato windows, relative to the panel start (merged)
            spans = []
            for ws in sorted(win_vib.window_start[win_vib.rec_id == r.rec_id]):
                u = max((ws - r.pitch_t0_s) * fs, a); v = min((ws - r.pitch_t0_s + window_s) * fs, b)
                if v <= u:
                    continue
                if spans and u <= spans[-1][1]:
                    spans[-1][1] = max(spans[-1][1], v)
                else:
                    spans.append([u, v])
            spans = [((u - a) / fs, (v - a) / fs) for u, v in spans]
            if args.highlight_vibrato:
                print(f"singer {sid}, {r.yearDiff:.2f} years: {sum(v - u for u, v in spans):.2f} s of "
                      f"{(b - a) / fs:.2f} s covered by vibrato windows "
                      f"({int((win_vib.rec_id == r.rec_id).sum())} windows)")
            if args.middle and full > args.middle and args.pick == "longest":   # middle S s of the stretch
                w = int(round(args.middle * fs))
                a = a + (b - a - w) // 2
                b = a + w
            out.append(dict(rec=r, a=a, b=b, dur=(b - a) / fs, spans=spans))
            if args.pick == "median" or args.full:
                continue
            print(f"singer {sid}, {r.yearDiff:.2f} years: longest {kind} stretch {full:.2f} s "
                  f"({run[1] - run[0] + 1} windows)"
                  + (f", shown: middle {(b - a) / fs:.2f} s" if args.middle else ""))
        if not out:
            raise SystemExit(f"singer {sid}: no recording with a {kind} window")
        return out

    pitch = ("pitch_contour", "F0 (cents re mean)", "#000000")
    if args.singers:
        titles = (args.titles or []) + [f"Singer {s}" for s in args.singers[len(args.titles or []):]]
        blocks = [(t, stretches(sid), [pitch] + [env_row(h) for h in args.harmonics])
                  for sid, t in zip(args.singers, titles)]
    else:
        blocks = [("Representative development: Treble", stretches(args.treble),
                   [pitch] + [env_row(h) for h in args.treble_harmonics]),
                  ("Representative development: Non-Treble", stretches(args.nontreble),
                   [pitch] + [env_row(h) for h in args.nontreble_harmonics])]
    n_rows = [len(b[2]) for b in blocks]
    total = max(sum(s["dur"] for s in b[1]) for b in blocks)

    grow = max(1.0, fsz / 10) ** 0.5                     # a little more room for larger text
    width = args.fig_width if args.fig_width else max(8, 2.2 * total + 1.5)
    fig = plt.figure(figsize=(width, (1.9 * sum(n_rows) + 0.6 * len(blocks)) * grow),
                     layout="constrained")
    subfigs = np.atleast_1d(fig.subfigures(len(blocks), 1, height_ratios=n_rows, hspace=0.05))
    pitch_axes, env_axes = [], {}
    for sf, (title, segs, rows) in zip(subfigs, blocks):
        # widths proportional to duration; a spacer column pads the shorter block to the same scale
        widths = [s["dur"] for s in segs]
        pad = total - sum(widths)
        ncol = len(segs) + (1 if pad > 1e-6 else 0)
        axes = sf.subplots(len(rows), ncol, squeeze=False,
                           gridspec_kw={"width_ratios": widths + ([pad] if pad > 1e-6 else [])})
        sf.suptitle(title)
        for i, (col, lab, colour) in enumerate(rows):
            if ncol > len(segs):
                axes[i, -1].axis("off")
            first_with_data = True                      # y tick labels on the row's first plotted panel
            for j, s in enumerate(segs):
                ax, r = axes[i, j], s["rec"]
                fs = float(r.fs_contour)
                y = np.asarray(r[col], dtype=float)[s["a"]:s["b"]]
                t = np.arange(y.size) / fs
                if i == 0:
                    ax.set_title(f"{r.yearDiff:.2f} years", fontsize=0.9 * fsz)
                if j == 0:
                    ax.set_ylabel(lab)
                if col != "pitch_contour" and r.mic_era not in AMP_ERAS:
                    ax.text(0.5, 0.5, "before 2008:\nno amplitude analysis", ha="center",
                            va="center", fontsize=0.7 * fsz, color="0.5", transform=ax.transAxes)
                    ax.set_xticks([]); ax.set_yticks([])
                    continue
                y = cents(y) if col == "pitch_contour" else depth(y)
                if args.highlight_vibrato:
                    for u, v in s["spans"]:
                        ax.axvspan(u, v, color="#F0E442", alpha=0.45, lw=0, zorder=0)
                ax.plot(t, y, color=colour, lw=0.8)
                ax.axhline(0, color="0.6", lw=0.6, ls=":")
                if args.threshold_lines and col == "pitch_contour":
                    for sign in (1, -1):
                        ax.axhline(sign * args.threshold, color="red", lw=0.8, ls="--")
                ax.set_xlim(0, s["dur"])
                if not first_with_data:
                    ax.tick_params(labelleft=False)
                first_with_data = False
                if i == len(rows) - 1:
                    ax.set_xlabel("Time (s)")
                else:
                    ax.tick_params(labelbottom=False)
                (pitch_axes if col == "pitch_contour" else env_axes.setdefault(col, [])).append(ax)
    # one y-scale per contour type: both pitch rows, and each harmonic's rows across both singers
    for group in [pitch_axes] + list(env_axes.values()):
        lo = min(a.get_ylim()[0] for a in group); hi = max(a.get_ylim()[1] for a in group)
        for a in group:
            a.set_ylim(lo, hi)
    fig.savefig(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
