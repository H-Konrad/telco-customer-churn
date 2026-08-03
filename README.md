# Telco Customer Churn

## Project Summary

This project develops machine learning models to predict customer churn using the IBM Telco Customer Churn dataset. The workflow covers the data science pipeline, including data cleaning, exploratory data analysis, feature engineering, model development, model evaluation, and business recommendations.  

## Dataset 

The project uses the IBM Telco Customer Churn dataset, which contains 7,043 customer records with demographic information, account details, subscribed services, and whether the customer has churned.     

The dataset can be downloaded from: 

Kaggle: https://www.kaggle.com/datasets/blastchar/telco-customer-churn/data

## Methodology

The project follows a standard machine learning workflow: 
- Data cleaning and preprocessing 
- Exploratory data analysis 
- Baseline model development 
- Feature engineering
- Model evaluation and comparison  
- Model explainability  
- Business recommendations 

Two feature sets were developed to evaluate the impact of feature engineering. Some new features included a new customer indicator, monthly charge ratio, and total subscribed services.

The final models compared were:

- Logistic Regression Feature Set 1 (FS1)
- XGBoost Feature Set 2 (FS2)

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|-------|---------:|----------:|-------:|---:|--------:|
| Logistic Regression FS1 | 0.759 | 0.531 | 0.799 | 0.638 | 0.85 |
| XGBoost FS2 | 0.745 | 0.513 | 0.810 | 0.628 | 0.84 |

![Confusion Matrices](https://github.com/user-attachments/assets/93aa5496-2aca-43ae-80a7-f7504995aaff)

![Shap Analysis](https://github.com/user-attachments/assets/31de1e7b-3ba9-4683-b948-5e64e0903278)

### Key Findings

## Repository Structure 

- data/              # Original and processed datasets (not included)
- models/            # Saved trained models (not included)
- notebooks/         # Project notebooks covering the ML workflow
- src/               # Reusable modelling and evaluation code
- requirements.txt
- README.md

