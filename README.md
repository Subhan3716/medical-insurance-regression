# Medical Insurance Regression

This is a small machine learning practice project where I predicted medical insurance charges using regression models.

I first built a simple Linear Regression model, then improved the score by adding feature engineering. The main improvement came from creating smoker-based interaction features like `age_smoker` and `bmi_smoker`.

## What I Practiced

- Loading and checking a CSV dataset
- Basic EDA with scatter plots and correlation heatmap
- Encoding categorical columns
- Train/test split
- Linear Regression
- Ridge Regression
- Lasso Regression
- ElasticNet Regression
- RidgeCV, LassoCV, and ElasticNetCV
- Model evaluation using MAE, MSE, RMSE, R2, and Adjusted R2
- Cross-validation

## Files

- `insurance_linear_regression_project.ipynb` - final cleaned notebook
- `insurance.csv` - dataset
- `requirements.txt` - Python libraries needed to run the notebook
- `linear_regression-Copy1.ipynb` - original baseline notebook
- `linear_regression_with_feature_eng.ipynb` - original feature engineering notebook
- `lasso_regression.ipynb` - original Lasso practice notebook

## Dataset

The dataset contains these columns:

- `age`
- `sex`
- `bmi`
- `children`
- `smoker`
- `region`
- `charges`

The target column is `charges`.

## Results

The baseline Linear Regression model gave an R2 score of about `0.7811`.

After adding feature engineering, the R2 score improved to about `0.8652`.

On the final test split, Ridge Regression performed slightly better than the other models:

| Model | RMSE | R2 Score |
| --- | ---: | ---: |
| Ridge | 4562.30 | 0.8659 |
| RidgeCV | 4572.14 | 0.8653 |
| Lasso | 4573.74 | 0.8653 |
| Linear Regression | 4574.12 | 0.8652 |
| ElasticNet | 4686.48 | 0.8585 |
| LassoCV | 4770.79 | 0.8534 |
| ElasticNetCV | 4770.79 | 0.8534 |

Cross-validation with Ridge Regression gave a mean R2 score of about `0.8367`.

## Main Learning

Changing the model helped a little, but feature engineering made the bigger difference. The smoker interaction features helped the model understand that age and BMI affect charges differently for smokers and non-smokers.

## How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Open the notebook:

```bash
jupyter notebook insurance_linear_regression_project.ipynb
```

Then run the cells from top to bottom.
