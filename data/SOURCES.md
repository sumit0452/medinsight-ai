# Public data provenance

The bundled `breast.csv` is the unmodified feature values from scikit-learn `load_breast_cancer(as_frame=True)` (569 records, 30 numeric features), with the binary target inverted so that 1 means malignant and 0 benign. The application uses eight mean features. Source: Wolberg, W., Street, W. N., and Mangasarian, O. L., Breast Cancer Wisconsin (Diagnostic), UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic ; scikit-learn dataset documentation: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html .

The following public UCI datasets are downloaded on first use and cached. The source CSV headers and sample data were verified in the web browser; the build environment could not fetch their bytes into the runtime. Download from these official URLs if automatic retrieval fails:

| Local filename | Dataset | Direct CSV | Source page |
|---|---|---|---|
| heart.csv | Cleveland Heart Disease | https://archive.ics.uci.edu/static/public/45/data.csv | https://archive.ics.uci.edu/dataset/45/heart+disease |
| diabetes.csv | Early Stage Diabetes Risk Prediction | https://archive.ics.uci.edu/static/public/529/data.csv | https://archive.ics.uci.edu/dataset/529/early+stage+diabetes+risk+prediction+dataset |
| kidney.csv | Chronic Kidney Disease | https://archive.ics.uci.edu/static/public/336/data.csv | https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease |
| liver.csv | ILPD (Indian Liver Patient Dataset), Ramana and Venkateswarlu | https://archive.ics.uci.edu/static/public/225/data.csv | https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset |

Refer to each source page for full creator attribution, citation, licence and data dictionary. Do not confuse dataset labels with real-world clinical decisions. The datasets are historical and may not represent other populations. No patient identity fields are required.
