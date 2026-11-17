# ML Project: Bank Loan Approval Prediction

## Project overview

This project applies traditional machine learning to a practical lending risk problem. The supplied dataset and notebook classify a loan record as `DEFAULT` or `NO DEFAULT` using applicant, loan, and credit-history attributes. The target is the dataset's `Current_loan_status` field. The project compares a Random Forest classifier with a Support Vector Machine (SVM); it does not use deep learning.

Estimates of repayment risk can inform how financial institutions review loan applications and portfolios. This coursework implementation is for analysis and learning, not for making real credit decisions.

## Research objective

Compare Random Forest and SVM on the supplied loan dataset using a fixed holdout test set and cross-validated hyperparameter selection. Weighted F1 is the model-selection metric. The PDF report is the source for the project's detailed motivation, results and analysis, conclusions, team contributions, and references.

## Repository contents

| Path | Description |
| --- | --- |
| `ML_Assign-3_Report.pdf` | Project report, provided separately from the implementation archive as required by the assignment. |
| `Code/ML_assign-3.ipynb` | Notebook for data preparation, model training, evaluation, and visualisation. |
| `Dataset/LoanDataset - LoansDatasest.csv` | Input loan dataset. |
| `Output/processed_loan_data (2).csv` | Processed-data output included with the supplied project files. |

## Method and experiment

The notebook cleans numeric fields, encodes categorical fields, fills missing values, and standardises numeric features. It removes the customer identifier from the predictors and uses a stratified 70/30 train/test split with `random_state=42`.

Both algorithms are tuned using five-fold cross-validation on the training set, with weighted F1 as the selection score:

- **Random Forest:** `n_estimators` in `{100, 200}`, `max_depth` in `{10, 20}`, and `min_samples_split` in `{2, 5}`.
- **SVM:** `C` in `{0.1, 1, 10}` and kernel in `{rbf, linear}`.

The held-out test set is evaluated with accuracy, weighted precision, weighted recall, weighted F1, classification reports, and confusion matrices. The notebook also plots a model-metric comparison and Random Forest feature importances. Consult the report for recorded results and their interpretation.

### Evaluation limitation

Preprocessing is performed before the train/test split in the supplied notebook. Consequently, information from the eventual test set can influence preprocessing, which may make test performance look better than it would under a leakage-free pipeline. Interpret the reported scores with this limitation in mind.

## Setup and execution

Requirements: Python 3.9 or newer, Jupyter Notebook or JupyterLab, and the following packages:

```bash
python -m pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

From the repository root, launch Jupyter:

```bash
jupyter notebook
```

Open `Code/ML_assign-3.ipynb` and run the cells from top to bottom. The notebook reads `Dataset/LoanDataset - LoansDatasest.csv` relative to the repository root and writes a newly processed file to `Output/processed_loan_data.csv`.

## Reproducibility and interpretation

The split uses a fixed random seed, but results can still vary with library versions and environment. The extracted data and notebook are preserved; the notebook's file paths were adjusted to work from the repository root. The included processed CSV is the supplied output and is distinct from the file generated when rerunning the notebook.

The PDF report is the authoritative source for detailed results, discussion, conclusions, member contributions, and references.
