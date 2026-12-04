# Insurance Cost Prediction (PRCP-1021)

A regression project that predicts individual medical insurance charges from a person's age, sex, BMI, number of children, smoking status and region.

## Dataset
- `Data/datasets_13720_18513_insurance(1).csv`: 1,338 rows, 7 columns (`age`, `sex`, `bmi`, `children`, `smoker`, `region`, `charges`)
- Target: `charges` (medical cost billed by the insurer, in USD)

## Approach
1. **EDA**: data quality checks, distributions, outliers and relationships with charges
2. **Data preparation**: removed 1 duplicate row, encoded `smoker`, created an `obese_smoker` feature (smoker with BMI ≥ 30), split train/test stratified on smoker status, and did one-hot encoding and scaling inside a scikit-learn Pipeline
3. **Modelling**: compared Linear Regression, Ridge, SVR, Random Forest, Gradient Boosting and XGBoost, tuned with `RandomizedSearchCV` on MAE (the main metric) and compared with 5-fold cross-validation
4. **Checks**: nested cross-validation for the tuned scores, an SVR `epsilon` experiment, and a total-cost check
5. **Reports**: model comparison, error analysis, challenges faced, fairness and monitoring notes

## Results

| Model | CV MAE | CV RMSE | CV R² | Test MAE | Test R² |
|---|---:|---:|---:|---:|---:|
| **SVR (tuned)** | **$1,478** | $4,772 | 0.838 | **$800** | 0.925 |
| Linear Regression | $2,704 | $4,703 | 0.843 | $2,150 | 0.917 |
| XGBoost (tuned) | $2,710 | $4,754 | 0.840 | $2,113 | 0.916 |

- **Final model:** tuned SVR (`C=100000`, `gamma=0.1`, `epsilon=0`). Its CV MAE is about 45% lower than any other model's ($1,492 with nested CV). On RMSE and R², all models are practically tied. Linear Regression is kept as an explainable alternative.
- **Saved model:** retrained on all 1,337 rows after the test evaluation.
- **Key cost drivers:** smoking, obesity combined with smoking, and age.
- **Limitations:** the data has no medical history or coverage details, so a small group of high-cost non-smokers is under-predicted. SVR estimates the *typical* cost, so its predictions add up to about 6% less than actual total charges (test set), and premiums for a whole portfolio need a margin on top.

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
A full run takes about 10 minutes, mostly for SVR tuning and nested cross-validation.
