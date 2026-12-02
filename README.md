# Speaker-independent Vowel Recognition — BT1–BT3

Python implementation aligned with the instructor's **Phân tích phổ và nhận dạng tiếng nói** exam specification. The three tasks share a 16 kHz audio loader and VAD. No neural network or pre-trained ASR is used.

## Tasks

| Task | Feature | Classifier | Parameter sweep |
|---|---|---|---|
| BT1 | Two-sided magnitude FFT, mean of stable middle third | Five mean templates + Euclidean | FFT=512/1024/2048 |
| BT2 | 13 MFCC, middle third | Mean template, and per-vowel K-means + Euclidean | K=1 (baseline), 2/3/4/5 |
| BT3 | 13/26/39 MFCC including deltas | Five independent left-to-right diagonal GMM-HMMs | 3×3×3 = 27 configs |

BT3 uses **speaker-disjoint 4-fold CV** for model selection, then retrains on all training speakers and tests exactly once. In contrast, the assignment itself asks BT1/BT2 to compare accuracies on the supplied test set. Do not call the chosen BT1/BT2 score an unbiased held-out estimate.

## Dataset and split warning

The provided ZIP contains **140 train files from 28 speakers** and **70 test files from 14 speakers** (5 vowels per speaker), rather than the 105/105 split in the exam text. The program preserves the supplied split and verifies that speaker IDs do not overlap. Ask the instructor before changing the split.

Expected layout:

```text
Dataset_vowels/
  NguyenAmHuanLuyen-16k/<speaker_id>/{a,e,i,o,u}.wav
  NguyenAmKiemThu-16k/<speaker_id>/{a,e,i,o,u}.wav
```

Do not commit teacher-provided audio without permission. `datasets/`, `*.wav` and `*.zip` are ignored.

## Installation

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

## Run experiments

```bash
python run.py --data Dataset_vowels --task bt1
python run.py --data Dataset_vowels --task bt2
python run.py --data Dataset_vowels --task bt3 --folds 4 --em-iterations 15
python run.py --data Dataset_vowels --task all
```

Fast engineering smoke test (not a full BT3 hyperparameter experiment):

```bash
python run.py --data Dataset_vowels --task bt3 --folds 2 --em-iterations 4 --quick-bt3
```

Outputs under `results/`: CSV predictions and accuracy, confusion matrices, characteristic vector graphs, EM convergence plots, training log, and serialized final HMMs. Results from `--quick-bt3` have `quick_smoke_test: true` and must **not** be reported as a 27-configuration search.

## Implementation details

1. 25 ms frames, 10 ms hop, Hamming window; dynamic short-time-energy VAD.
2. BT1/BT2 keep only the middle third of the detected vowel. Average frames to a per-file vector, then average equally across training speakers for the basic template.
3. BT1 uses a two-sided `np.fft.fft` and preserves the teacher-specified N_FFT vector length. Zero-padding does **not** create additional signal information.
4. BT2 K-means receives **all stable-region frame MFCC vectors of each vowel**, not pre-averaged speaker vectors; five separate K-means models. For testing, use one 13-D averaged vector and the minimum over 5×K Euclidean distances.
5. BT3 preserves complete detected utterance sequences (rather than temporal averages) and fits five independent Gaussian-mixture HMMs. Each HMM's hidden states have self/next transitions (left-to-right). EM trains sequence-wise without fictitious boundaries. Model score is utterance log-likelihood; argmax selects vowel.
6. The implementation uses a pure NumPy/SciPy HMM instead of `hmmlearn` to make all training parameters inspectable. A small covariance floor stabilizes mixture fitting.

## Limitations and verification

- STE threshold 0.12, HTK mel filters and FFT size 512 for MFCC are **implementation choices**, not instructor-prescribed constants. They must be documented and reused consistently.
- The basic VAD should be visually inspected, especially for very quiet vowels.
- The MFCC convention here uses coefficients C0–C12. A cited paper may use 12 coefficients plus log-energy; these conventions are not identical.
- EM traces may be non-monotone under regularization/covariance flooring. Check logs for instability. Full BT3 grid may take significant compute.
- The Git history must reflect actual development; do not claim historical stepwise authorship from synthetic commits.

## Instructor checklist

See [docs/TEACHER_REQUIREMENTS.md](docs/TEACHER_REQUIREMENTS.md) for source-to-code mapping, potential deviations and reporting guidelines.

## Predict a new WAV with saved BT3 models

```bash
python predict_bt3.py --wav "Dataset_vowels/NguyenAmKiemThu-16k/<speaker_id>/a.wav" --model-dir results/bt3
```

Always load the corresponding `best_config.json` together with `hmm_models.joblib` because MFCC dimension depends on the chosen model. Only load `.joblib` files from a trusted source.

## Source walkthrough (Vietnamese)

See [docs/CODE_WALKTHROUGH.md](docs/CODE_WALKTHROUGH.md) for step-by-step learning notes explaining where every signal-processing equation maps into the implementation.

## Verified example run (2 December 2026)

On the provided 140 Train / 70 Test WAV files:

- **BT1**: FFT 512 = **57/70 (81.43%)**; FFT 1024 = 56/70, FFT 2048 = 56/70.
- **BT2**: MFCC K=5 = **63/70 (90.00%)**; compare all K via `results/bt2/kmeans_accuracy.csv`.
- **BT3 full 27-configuration sweep, four speaker-disjoint folds, only FOUR EM updates**: selected 13 MFCC, 5 states, 1 Gaussian; average CV **90.00%**, final test **63/70 (90.00%)** after retraining. This is an engineering pilot of the full grid, *not* a converged 15-iteration tuning run. Run the default `--em-iterations 15` and report its separate metrics before a final academic submission if time allows.

The earlier `--quick-bt3` one-configuration smoke test scored 65/70, but its 92.86% number is **not** the final selected-model result; `results/bt3` contains the full 27-grid result instead.

See `results/SUMMARY_VI.md` and `results/environment.json` for detailed metrics and the SHA-256 of the original dataset archive.
