import glob, os
import soundfile as sf

def autocorrVibFirstPeak(pitch_contour, f_s_contour):
    """As autocorrVib3HzLocal, but takes the shortest-lag significant peak (3-10 Hz)."""
    x = pitch_contour
    n = len(x)
    acorr = sm.tsa.acf(x, nlags=n-1)
    highCI = 1.96 / math.sqrt(n)
    frame10Hz = math.floor(f_s_contour / 10)
    frame3Hz = math.floor(f_s_contour / 3)
    acorr_segment = acorr[frame10Hz:frame3Hz]
    peaks, _ = find_peaks(acorr_segment)
    valid = peaks[acorr_segment[peaks] > highCI]
    return f_s_contour / (valid[0] + frame10Hz) if len(valid) else np.nan

import glob, os
import soundfile as sf

rows = []
for path in sorted(glob.glob(os.path.join('MaddeFiles', '*.wav'))):
    # filename: f0_VRFM_VEFM_VRFLUTTER_FLUTTERDEPTH.wav, e.g. 659_6_10_4_2.wav
    f0, vr_fm, ve_fm, vr_flutter, flutter_depth = map(float, os.path.basename(path)[:-4].split('_'))

    signal, f_s = sf.read(path)
    if signal.ndim > 1:
        signal = signal.mean(axis=1)                  # stereo -> mono
    begin50, end50 = round(len(signal)*.25), round(len(signal)*.75)
    pitch_contour, f_s_contour = returnContour(signal[begin50:end50], f_s)

    rate_highest = autocorrVib3HzLocal(pitch_contour, f_s_contour)
    rate_first = autocorrVibFirstPeak(pitch_contour, f_s_contour)
    extent = compute_vibrato_extent_cents(pitch_contour, f_s_contour, rate_first)

    rows.append({'filename': path, 'f0': f0,
                 'vibRateFM_gt': vr_fm, 'vibExtentFM_gt': ve_fm,
                 'vibRateAM_gt': vr_flutter, 'vibExtentAM_gt': flutter_depth,
                 'vibRate_f0': rate_highest, 'vibRate_f0_first': rate_first,
                 'vibExtent_f0': extent[0] if isinstance(extent, tuple) else extent})

maddeSweep = pd.DataFrame(rows)
maddeSweep.to_pickle('maddeSweep_lowVFE.pkl')
print(len(maddeSweep), 'files')
maddeSweep.head()