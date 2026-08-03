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

#### Metrics

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|-------|---------:|----------:|-------:|---:|--------:|
| Logistic Regression FS1 | 0.759 | 0.531 | 0.799 | 0.638 | 0.85 |
| XGBoost FS2 | 0.745 | 0.513 | 0.810 | 0.628 | 0.84 |

#### Confusion Matrices

![Confusion Matrices](https://github.com/user-attachments/assets/93aa5496-2aca-43ae-80a7-f7504995aaff)

#### SHAP Analysis

![Shap Analysis](https://github.com/user-attachments/assets/31de1e7b-3ba9-4683-b948-5e64e0903278)

### Key Findings

- Logistic Regression with FS1 achieved the strongest overall performance of any model, while XGBoost obtained a slightly higher churn recall.
- Contract type, customer tenure, and fibre optic internet service were identified as the strongest predictors of customer churn.  
- SHAP analysis showed that customers on Month-to-month contracts were substantially more likely to churn compared with two-year contracts, which are strongly associated with customer retention. 
- Most of the most influential variables describe customer history rather than factors a business can directly control, highlighting a common challenge in churn prediction.  
- Customers with only phone services showed a retention rate of approximately 93%, demonstrating that different customer groups behave very differently. This suggests that customer segmentation using clustering would be a necessary next step to tailor retention strategies to specific customer segments.   

## Technologies

- Python
- Pandas
- NumPy
- scikit-learn
- XGBoost
- SHAP
- Matplotlib
- Seaborn

- Jupyter Notebook
- Git

## Repository Structure 

- data/              # Original and processed datasets (not included)
- models/            # Saved trained models (not included)
- notebooks/         # Project notebooks covering the ML workflow
- src/               # Reusable modelling and evaluation code
- requirements.txt
- README.md

## How to Run

1. Clone the repository.
2. Install the required dependencies.
3. Download the [Kaggle dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn/data).
4. Run the notebooks in numerical order.

## Future Work

 - Perform customer segmentation using clustering to develop targeted retention strategies. 
- Investigate retention optimisation by using the models to simulate how changes to controllable business variables affect customers' probability of churning.  
- Explore additional features and machine learning techniques to improve model performance.
- Validate retention strategies using business experiments followed by A/B testing.