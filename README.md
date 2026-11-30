# Insurance Cost Prediction (PRCP-1021)

A regression project that predicts individual medical insurance charges from a person's age, sex, BMI, number of children, smoking status and region.

## Dataset
- `Data/datasets_13720_18513_insurance(1).csv`: 1,338 rows, 7 columns (`age`, `sex`, `bmi`, `children`, `smoker`, `region`, `charges`)
- Target: `charges` (medical cost billed by the insurer, in USD)

## Approach
1. **EDA**: data quality checks, distributions, outliers and relationships with charges
2. **Data preparation**: removed 1 duplicate row, encoded `smoker`, created an `obese_smoker` feature (smoker with BMI ≥ 30), split train/test stratified on smoker status, and did one-hot encoding and scaling inside a scikit-learn Pipeline
3. **Modelling**: compared Linear Regression, Ridge, SVR, Random Forest, Gradient Boosting and XGBoost, tuned with `RandomizedSearchCV` and compared with 5-fold cross-validation
4. **Reports**: model comparison, error analysis and challenges faced

## Results

| Model | CV R² | CV RMSE | Test R² | Test MAE |
|---|---:|---:|---:|---:|
| **SVR (tuned)** | **0.847** | **$4,643** | **0.927** | **$1,585** |
| Linear Regression | 0.843 | $4,703 | 0.917 | $2,150 |
| XGBoost (tuned) | 0.843 | $4,706 | 0.920 | $2,128 |

- **Final model:** tuned SVR. Linear Regression is kept as an explainable alternative.
- **Key cost drivers:** smoking, obesity combined with smoking, and age.
- **Limitation:** the data has no medical history or coverage details, so a small group of high-cost non-smokers is under-predicted.

## Project files

| File | Description |
|---|---|
| `Insurance cost prediction.ipynb` | Complete notebook: EDA, modelling and reports |
| `insurance_cost_model.joblib` | Saved final model pipeline |
| `requirements.txt` | Python package versions |

## How to run
```bash
pip install -r requirements.txt
jupyter notebook "Insurance cost prediction.ipynb"
```
