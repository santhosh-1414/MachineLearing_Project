# Assignment 3: Bank Loan Approval Prediction

This project applies traditional machine learning to the practical problem of predicting whether a loan application will be approved. It compares a Random Forest classifier with a Support Vector Machine (SVM), using customer, loan, and credit-history attributes.

## Project contents

- `ML_Assign-3_Report.pdf` — the report submitted separately from the implementation files, as required by the assignment.
- `Code/ML_assign-3.ipynb` — the notebook for data preparation, model training, evaluation, and visualisation.
- `Dataset/LoanDataset - LoansDatasest.csv` — the input dataset.
- `Output/processed_loan_data (2).csv` — the supplied processed-data output.

## Method overview

The notebook cleans numerical fields, encodes categorical variables, handles missing values, and scales features. It uses a stratified 70/30 train/test split with a fixed random seed. Random Forest and SVM models are tuned with five-fold cross-validation using weighted F1 as the selection metric. The held-out test set is reported with accuracy, weighted precision, weighted recall, weighted F1, classification reports, and confusion matrices. The notebook also compares model metrics and plots Random Forest feature importance.

## Requirements

- Python 3.9 or newer
- Jupyter Notebook or JupyterLab
- `pandas`, `numpy`, `scikit-learn`, `matplotlib`, and `seaborn`

Install the Python packages with:

```bash
python -m pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

## Run the project

1. Clone this repository and change into its root directory.
2. Install the requirements above.
3. Start Jupyter from the repository root:

   ```bash
   jupyter notebook
   ```

4. Open `Code/ML_assign-3.ipynb` and run its cells from top to bottom. The notebook reads the dataset from `Dataset/LoanDataset - LoansDatasest.csv` and writes a newly processed dataset to `Output/processed_loan_data.csv`.

The model comparison uses a 30% holdout test set and five-fold cross-validation on the training portion. Results depend on the dataset and installed library versions; see the report for the project's discussion and conclusions.

## Report sections

The accompanying report documents the project motivation, method, results and analysis, conclusions, contributions, and references.
