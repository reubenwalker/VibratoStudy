# Vibrato study: how to reproduce the analysis

All scripts are in this folder. Run the commands below in a terminal from this folder.

RandiWoodingDatabase.csv perceptual ratings provided by John Nix and Randi Wooding.

Final settings: vibrato rate from the first significant autocorrelation peak (3-10 Hz);
vibrato windows from the decision tree trained on the expert extent ratings.

The files are provided to begin the pipeline at step 3 or step 4 if desired. 
Step 3 requires the large contour .parquet file, https://doi.org/10.5281/zenodo.25730308.
Step 2 requires the raw audio, which is not provided.

## Full Pipeline
### 0. Install

python packages:
Windows: for pyunicorn, install Visual Studio with these individual
components first:
* MSVC v143 - VS 2022 C++ x64/x86 build tools (latest)
* Windows 11 SDK

```
pip install -r requirements.txt
```

R packages: dplyr, tidyr, purrr, tibble, stringr, ggplot2, patchwork, lme4, lmerTest,
parameters, broom, emmeans, sjPlot, ggeffects, mgcv, arrow, knitr, kableExtra, rmarkdown.

### 1. Method validation and measurement error of the rate (notebook)
Open notebook with 
```
jupyter notebook 01_Vibrato_Rate_and_Extent_Methods_Review.ipynb
```
and run all cells. 
Needs
`294_6_40_6_2.wav`, `parameterSweep.pkl`, `maddeSweepAutocorr.pkl`, `maddeSweepFFT.pkl`
and `maddeSweep_lowVFE.pkl` in this folder. The last cell writes
`madde_rate_error_by_extent.csv`, which the statistics need.

Or run:
```
jupyter nbconvert --to html --execute 01_Vibrato_Rate_and_Extent_Methods_Review.ipynb
```
To create a pdf, --to pdf, but will require LaTeX installations.




### 2. Segment the recordings (raw audio not provided)

From the wav files:

```
python 02_extract_middle50_contours.py --dir /path/to/wavs
```

Or, from the provided segmented contours, `SuppPub2.parquet`:
Between 02 and 02b, the number of years since beginning of studies was calculated and
the recording was de-identified

### 2b. Vibrato Classifier

Train the classifier (needs RandiWoodingDatabase.csv)
```
python 02b_train_vibrato_classifier.py --features extent --raters experts --max-depth 1   
```
### 3. Compute the vibrato measures from the pitch contours, RMS amplitude contour, and filtered harmonic amplitude envelopes 

```
python 03_features_comp.py --parquet SuppPub2.parquet --peak-rule first --rate-min 3 --harmonics 5 --classifier vibrato_classifier_extent_depth1.json --out-dir run_first_3_h5
```

(From the wav route, use `--parquet /path/to/wavs/mid50_contours_20261125.parquet`.)


### 4. Statistics

Knit RMarkdown 04_Vibrato_Final_Review.rmd

Reads `run_first_3_h5/` and `madde_rate_error_by_extent.csv`; writes the PDF, tables
(`.tex`, `.csv`) and figures (`.pdf`) into this folder. Needs pandoc and LaTeX (both come
with RStudio and TinyTeX; otherwise open the Rmd in RStudio and click Knit).

Sensitivity analysis with all windows: set `WINDOWS <- "all"` in the `rate-source`
chunk and render again (results in `results_all_windows/`).


To plot the representative examples calculated from the end of the RMarkdown, run
```
python plot_representative_median.py --treble-harmonics 5 --nontreble-harmonics 2 5 --parquet SuppPub2.parquet --windows run_first_3_h5/windows.parquet --classifier vibrato_classifier_extent_depth1.json --font-size 14 --out representative_development.pdf --treble 589 --nontreble 528 --pick median
```

To plot the non-vibrato example, run
```
python plot_representative_median.py --singers 373 --titles "" --ends --full --window-set all --highlight-vibrato --threshold-lines --parquet SuppPub2.parquet --windows run_first_3_h5/windows.parquet --classifier vibrato_classifier_extent_depth1.json --fig-width 6.5 --font-size 11 --out NonVibrato_Pitch.pdf
```
