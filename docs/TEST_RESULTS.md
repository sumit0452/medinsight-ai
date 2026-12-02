# Verification results

11 automated tests passed in the Linux build environment with Python 3.13, scikit-learn 1.8.0, pandas 2.2.3, NumPy 2.3.5 and ReportLab 4.4.9. Tests include all five schema training and all 15 module-algorithm prediction combinations; exact Shapley additivity; missing data; duplicate/conflicting labels; invalid inputs; PDF generation; mocked dataset download, schema validation and caching; network failure; genuine breast data and HTTP endpoints. Node syntax check passed. Chromium dashboard was tested via an HTTP bridge (direct browser localhost navigation was blocked), using genuine breast cancer data: five selectors, input sample, prediction, algorithm switch, PDF export and no JavaScript errors. Sample report is one page. Windows launcher and live UCI downloads were not executed in this environment; other four datasets tested with generated software-test fixtures, not real-data performance. No test fixtures are used in the application.

## Genuine breast cancer dataset results (75/25 split; 426 train, 143 test)
| Algorithm | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Random Forest | .9371 | .9231 | .9057 | .9143 | .9856 |
| Logistic Regression | .9371 | .8929 | .9434 | .9174 | .9870 |
| SVM | .9441 | .9091 | .9434 | .9259 | .9889 |

These are one held-out dataset split, not clinical validation. Dependency versions may change the results slightly. No performance figures are asserted for the four unbundled datasets.
