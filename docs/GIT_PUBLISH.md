# GitHub publish (only after creating and granting repository access)

Target owner: `Wendynguyen2002`. Proposed repository name: `SpeechRecognition-FFT-MFCC-HMM`. Keep teacher WAV files outside Git history.

```bash
git remote add origin https://github.com/Wendynguyen2002/SpeechRecognition-FFT-MFCC-HMM.git
git branch -M main
git push -u origin main
```

If GitHub replies `Repository not found` or `Permission denied`, first create the repository and ensure that the GitHub account and authentication method have write permission. Do **not** push to an unrelated account merely because the GitHub App is installed there.

Before submission, run `pytest -q`, check `results/bt3/grid_search.csv` contains **27 rows** and `results/bt3/best_config.json` has `quick_smoke_test=false`, and attach final PDF and slide separately.
