# US Stocks Indicators: Machine Learning for Financial Classification and Segmentation

## Project Overview

This project analyzes a dataset of U.S. stocks using financial indicators from 2014 to 2018. The main objective is to evaluate whether company-level financial metrics can help classify stocks based on their future price variation and identify groups of companies with similar financial behavior.

The dataset contains 11,566 observations, 173 financial variables, 11 sectors, and a target variable named `Class`, which classifies stocks according to their price variation behavior.

## Business Question

Can financial indicators help identify stocks with positive price variation potential and reveal meaningful groups of companies with similar financial profiles?

## Dataset

* Observations: 11,566
* Financial variables: 173
* Period: 2014–2018
* Sectors: 11
* Target variable: `Class`

## Methodology

The project follows a complete Machine Learning workflow:

1. Data preparation and feature selection.
2. Removal of target-related variables to avoid data leakage.
3. Standardization of numerical variables.
4. One-Hot Encoding for the `Sector` variable.
5. Time-based train, validation, and test split.
6. Model comparison using Logistic Regression, Random Forest, SVM, and XGBoost.
7. Evaluation using Accuracy, F1-score, and AUC.
8. Unsupervised learning using PCA, t-SNE, UMAP, and K-Means.
9. Cluster interpretation using deciles of `Price Var`.

## Models Used

* Logistic Regression
* Random Forest
* SVM with RBF Kernel
* XGBoost
* K-Means Clustering
* PCA
* t-SNE
* UMAP

## Key Findings

Random Forest achieved the strongest global discrimination performance, with an AUC close to 0.62. However, it showed signs of moderate overfitting when comparing validation and test performance.

XGBoost provided a better balance for the positive class, with a test F1-score close to 0.22 and more stable generalization between validation and test data.

For clustering, PCA achieved the highest Silhouette Score, while t-SNE and UMAP provided useful visual representations of company groups. The clusters revealed patterns associated with moderate price variations, extreme positive or negative changes, and companies more exposed to price declines.

## Business Value

This project can be used as an initial financial screening tool. Instead of predicting exact stock prices, the model classifies companies based on financial signals that may be associated with positive or negative price movements.

This type of analysis can support investment research, company prioritization, sector comparison, and portfolio exploration.

## Tools and Technologies

* Python
* Pandas
* NumPy
* Scikit-learn
* XGBoost
* Matplotlib
* PCA
* t-SNE
* UMAP
* K-Means
* Machine Learning
* Feature Engineering

## Repository Structure

```text
us-stocks-ml-classification/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   └── 01_us_stocks_indicators_ml_analysis.ipynb
│
├── src/
│   ├── data_preparation.py
│   ├── modeling.py
│   └── clustering.py
│
├── reports/
│   ├── figures/
│   └── project_summary.md
│
└── presentation/
    └── gamma_prompt.md
```

## How to Run the Project

Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/us-stocks-ml-classification.git
cd us-stocks-ml-classification
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Open the notebook:

```bash
jupyter notebook notebooks/01_us_stocks_indicators_ml_analysis.ipynb
```

## Next Steps

* Add confusion matrix for the best model.
* Add ROC Curve and Precision-Recall Curve.
* Include feature importance or SHAP values.
* Replace numeric sector codes with real sector names.
* Create a Tableau or Power BI dashboard.
* Publish the cleaned notebook and README on GitHub.
