# MedInsight AI — Five Disease Analysis Modules

Educational BTech machine learning classification project. **Not a diagnostic tool, not clinically validated, and not for healthcare decisions.** Use public dataset examples or fictional values; do not enter identifying patient information. This is dataset-label classification, not a prediction of an individual's future disease risk.

## Quick start (Windows)
1. Extract the entire ZIP. Open the folder containing `run_windows.bat` and `app.py`.
2. You need Python 3.12 installed (`py -3.12 --version`). Double-click `run_windows.bat`. On the first run, internet is required to install libraries; the included breast cancer data can then be used offline. The launcher opens the browser at http://127.0.0.1:8502. Keep the terminal running.
3. The app starts in the breast cancer module. Click **Load held-out positive example** or **Load held-out negative example**, then **Analyze record**. Try another algorithm and download the educational PDF report.
4. Click **Prepare all five datasets** while online. The app downloads the four missing public UCI CSVs and caches them locally. It trains all three models for each module. Select a module and click **Load selected dataset & train**. Thereafter, cached datasets work without internet. Models train once per process per module, then are kept in memory.
5. To create a desktop shortcut, right-click `run_windows.bat` > Show more options > Send to > Desktop (create shortcut). Close the terminal to stop the app.

If browser does not open, manually visit http://127.0.0.1:8502. If port is occupied, stop the older MedInsight process or use `app.py --port 8503 --open`. WeatherCast uses a different port (8501).

### Manual alternative (PowerShell)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py --open
```
Optional dataset preparation: `.\.venv\Scripts\python.exe fetch_data.py`.
If downloading fails, open the CSV link in `data/SOURCES.md` in a browser and save the real file with the indicated filename in `data/`. Restart the app if replacing a previously loaded dataset. Do not use synthetic or unrelated CSVs. Only the breast cancer CSV is bundled. All five modules are implemented; four require first-time data retrieval. There is no synthetic fallback.

## Five datasets
| Module | Dataset | Target | Selected features |
|---|---|---|---|
| Heart disease | UCI Cleveland | num 1–4 vs 0 | age, sex, chest pain category, resting BP, cholesterol, maximum heart rate, exercise angina, ST depression |
| Diabetes | UCI Early Stage Diabetes | Positive vs Negative | age, gender, polyuria, polydipsia, weight loss, weakness, polyphagia, delayed healing |
| Chronic kidney disease | UCI CKD | ckd vs notckd | age, BP, urine specific gravity, urine albumin code, glucose, urea, creatinine, hemoglobin |
| Liver disease | UCI ILPD | 1 vs 2 | age, gender, total/direct bilirubin, alkaline phosphatase, ALT, AST, albumin |
| Breast cancer | UCI Wisconsin Diagnostic (via scikit-learn) | malignant vs benign | 8 mean cell-nucleus measurements; not an image upload or symptom classifier |

## Features and methodology
- Three classifiers per module: Random Forest (120 trees), Logistic Regression, SVM (RBF); fixed parameters, random seed 42. RF is the default, not automatically chosen on the test results.
- Binary labels are explicitly normalized. Unknown or missing labels are excluded. Identical feature records are deduplicated and conflicting duplicate labels excluded before splitting. 75/25 stratified training/test split. Numeric median imputation and standard scaling, categorical most-frequent imputation and one-hot encoding fitted on training data only via Pipeline. No clinical feature selection claim: eight features selected manually for teaching convenience.
- Same held-out test records for all classifiers. Accuracy, precision, recall, F1, ROC-AUC, confusion matrix and ROC curve. No external or prospective validation. Held-out permutation importance uses five repeats, ROC-AUC drop, and may be negative; repeated exploration of test scores is not a substitute for independent validation.
- Local explanation: exact **fixed-reference Shapley attribution** over 256 feature coalitions (8 features), with training median/mode reference. It decomposes the positive-class model score into contributions. It is not the SHAP package or population-background SHAP, and does not explain causal disease factors. Synthetic hybrid combinations are used internally for model explanation, not training. Score is an uncalibrated model output, not personal risk. For SVC, `predict` and probability calibration can disagree; predicted label and score are separate outputs.
- PDF report contains entered values, model score and class, test metrics and explanation. No treatment or medication recommendations. Local HTTP backend using Python standard library instead of Flask to reduce dependencies. HTML/CSS/JS frontend; no CDN or API keys. Model inputs are not written to disk; downloaded reports are saved by the browser. Do not deploy publicly as-is.

## Project layout
`app.py` local server; `config.py` feature schemas and UCI links; `model.py` validation, cleaning, training, evaluation and attribution; `report.py` PDF generation; `fetch_data.py` optional dataset download; `static/` frontend; `data/` bundled breast cancer data and sources; `tests/` unit/integration tests; `docs/` demo guide, test evidence, dashboard screenshot, sample PDF.

## Run tests
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
Tests use genuine bundled breast cancer data and generated fixtures exclusively for software tests for other modules. Live downloads and Windows startup were not tested in the build environment. See `docs/TEST_RESULTS.md`.

## GitHub
Create an empty repository named `medinsight-ai` at https://github.com/new (do not add a README). In this project's folder, run:
```powershell
git init
git add .
git commit -m "Build MedInsight AI five disease ML modules"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/medinsight-ai.git
git push -u origin main
```
Replace YOUR_USERNAME with your GitHub username. `.gitignore` excludes `.venv`, downloaded dataset caches, generated reports and Python caches. Do not commit private patient data. GitHub hosts code; GitHub Pages cannot run the local Python backend.
