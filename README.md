# Customer Churn Prediction

This project develops an end-to-end machine learning solution for predicting customer churn and investigating the customer patterns associated with churn risk.

The analysis covers data preparation, class-imbalance handling, model comparison, feature selection, model interpretation, business recommendations, and deployment through an interactive Flask application.

## Project Objective

The project aims to answer three main questions:

1. Can customer churn be predicted reliably?
2. Which customer characteristics and interactions are associated with higher churn?
3. How can these findings support retention decisions?

## Methodology

The preprocessing and modeling steps were combined into a single pipeline to reduce the risk of data leakage.

The workflow includes:

- Median imputation for missing numerical values
- Standard scaling
- Categorical-variable encoding
- SMOTENC for class imbalance
- 5-fold cross-validation
- Comparison of eight classification models
- XGBoost model selection
- Gain-based feature importance
- Feature selection
- SHAP interaction analysis
- Evaluation on a held-out test set
- Flask deployment

SMOTENC was included inside the modeling pipeline so that resampling was applied only to the training portion of each cross-validation fold.

## Model Selection

Eight classification models were compared using accuracy, precision, recall, and F1-score.

XGBoost provided the strongest overall balance between precision and recall and was selected based primarily on F1-score.

Feature selection reduced the model from 18 to 16 input variables, with the cross-validation F1-score modestly dropping from 86.1% to 84.7%.

## Final Model Performance

The final XGBoost model was evaluated on the held-out test set.

| Metric | Score |
|---|---:|
| Accuracy | 97.9% |
| Precision | 96.1% |
| Recall | 91.1% |
| F1-score | 93.5% |

The model correctly identified 173 of 190 churners, corresponding to a recall of 91.1%, while only 7 retained customers were incorrectly classified as churners.

## Main Findings

The analysis highlighted several patterns associated with churn:

- Churn is concentrated among customers in the earliest observed tenure segment
- Complaints are associated with substantially higher churn
- Customers with multiple registered addresses and customers with many registered devices show elevated churn in some segments
- Preferred order category helps distinguish some customer groups with different churn rates
- Coupon usage does not show a clear standalone relationship with churn
- The relationship between cashback and churn varies depending on purchase recency
- Satisfaction score shows an unexpected relationship with churn and requires further investigation.

SHAP interaction analysis complemented the single-feature analysis by examining how important features interact and how their relationships with churn change across customer contexts.
## Interactive Prediction Application

The final preprocessing and XGBoost pipeline was integrated into a Flask application.

Users can enter customer information and receive:

- A churn classification
- A predicted churn probability

Missing values for supported fields are handled automatically by the preprocessing pipeline.

[Launch Application](https://customer-churn-prediction-u5nq.onrender.com)
