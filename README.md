# Credit Default Risk Prediction System

## 📊 Project Overview

This project presents a comprehensive machine learning solution for predicting credit card payment defaults. By analyzing historical payment behavior, demographic information, and bill statements, the system identifies clients at risk of defaulting on their credit card payments in the next month. This predictive capability enables financial institutions to make informed decisions about credit risk management, customer retention strategies, and proactive intervention.

The project demonstrates end-to-end data science capabilities, from feature engineering and preprocessing to model development, hyperparameter tuning, and comprehensive evaluation using multiple machine learning algorithms.

## 🎯 Business Impact

**Problem Statement**: Financial institutions face significant losses from credit card defaults. Early identification of at-risk customers allows for:
- **Risk Mitigation**: Proactive measures to reduce default rates
- **Customer Retention**: Targeted interventions for customers showing early warning signs
- **Financial Planning**: Better reserve allocation and risk assessment
- **Regulatory Compliance**: Enhanced credit risk management practices

**Solution**: A robust machine learning system that predicts default probability with 78.1% ROC AUC score, enabling data-driven decision making in credit risk management.

## 📈 Key Results

- **Dataset**: 30,000 credit card clients with 52 engineered features
- **Default Rate**: 22.1% (class imbalance addressed through balanced class weights)
- **Best Model**: Random Forest Classifier
  - **ROC AUC**: 0.781
  - **Accuracy**: 81.6%
  - **Precision**: 66.0%
  - **Recall**: 35.0%

### Model Comparison

| Model | Accuracy | Precision | Recall | F1-Score | ROC AUC |
|-------|----------|-----------|--------|----------|---------|
| **Random Forest** | 0.816 | 0.660 | 0.350 | 0.457 | **0.781** |
| Decision Tree | 0.773 | 0.489 | 0.582 | 0.531 | 0.761 |
| Logistic Regression | 0.711 | 0.404 | 0.644 | 0.497 | 0.733 |

## 🛠️ Technical Stack

- **Language**: Python
- **Libraries**: 
  - `pandas`, `numpy` - Data manipulation
  - `scikit-learn` - Machine learning models and preprocessing
  - `matplotlib` - Data visualization
- **Models**: Logistic Regression, Random Forest, Decision Tree
- **Techniques**: Feature Engineering, Grid Search, Cross-Validation, ROC Analysis

## 📁 Project Structure

```
ANALYTICS PROJECTS/
├── Models_and_Evaluation.ipynb    # Main analysis notebook
├── Models_and_Evaluation.html     # Exported HTML report
├── Data understanding.pdf         # Data documentation
└── README.md                      # This file
```

## 🚀 Getting Started

### Prerequisites

```bash
pip install pandas numpy scikit-learn matplotlib
```

### Data Requirements

The notebook expects a cleaned dataset file: `default_of_credit_card_clients_prepared.csv`

### Running the Analysis

1. Open `Models_and_Evaluation.ipynb` in Jupyter Notebook
2. Ensure the dataset file is in the same directory
3. Run all cells sequentially

## 📊 Dataset Description

The dataset contains information about 30,000 credit card clients with the following feature categories:

### Original Features
- **Demographics**: Age, Sex, Education, Marriage status
- **Credit Information**: Credit limit (LIMIT_BAL)
- **Payment History**: Payment status for 6 months (PAY_0 to PAY_6)
- **Bill Statements**: Bill amounts for 6 months (BILL_AMT1 to BILL_AMT6)
- **Payment Amounts**: Payment amounts for 6 months (PAY_AMT1 to PAY_AMT6)

### Engineered Features
The project includes sophisticated feature engineering:
- **Payment Delay Metrics**: Average, maximum, minimum, and standard deviation of payment delays
- **Bill Amount Statistics**: Aggregated statistics and trends over time
- **Payment Amount Analysis**: Total payments, trends, and ratios
- **Utilization Ratios**: Credit utilization metrics across multiple time periods
- **Payment Ratios**: Payment-to-bill ratios for risk assessment
- **Categorical Groupings**: Age groups and credit limit groups for better model performance

## 🔍 Code and Functionality Explanation

### 1. Data Loading and Preparation

```python
df = pd.read_csv('default_of_credit_card_clients_prepared.csv')
X = df.drop(columns=[target_column, 'ID'])
y = df[target_column]
```

**Purpose**: Loads the preprocessed dataset and separates features (X) from the target variable (y). The ID column is removed as it's not a predictive feature.

**Key Decision**: Using a prepared dataset that already includes engineered features demonstrates understanding of feature engineering importance in machine learning pipelines.

### 2. Train-Test Split with Stratification

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y
)
```

**Purpose**: 
- Splits data into 70% training and 30% testing sets
- **Stratification** ensures the default rate (22.1%) is preserved in both sets, preventing data leakage and ensuring representative evaluation

**Why It Matters**: Stratified splitting is crucial for imbalanced datasets to maintain class distribution across splits.

### 3. Feature Preprocessing

The project implements different preprocessing strategies for different model types:

#### For Logistic Regression:
```python
log_reg_preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features)
    ]
)
```

**Purpose**: 
- **StandardScaler**: Normalizes numerical features (mean=0, std=1) - essential for linear models
- **OneHotEncoder**: Converts categorical variables into binary columns
- **drop='first'**: Prevents multicollinearity by dropping one category per feature

#### For Random Forest & Decision Tree:
```python
rf_preprocessor = ColumnTransformer(
    transformers=[
        ('num', 'passthrough', numeric_features),
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features)
    ]
)
```

**Purpose**: 
- **passthrough**: Tree-based models don't require feature scaling, so numerical features are kept as-is
- Categorical features are still one-hot encoded for consistency

**Why Different Approaches**: Demonstrates understanding that different algorithms have different preprocessing requirements - a key skill in machine learning.

### 4. Model Training with Hyperparameter Tuning

#### Logistic Regression Pipeline

```python
log_reg_pipeline = Pipeline(steps=[
    ('preprocessor', log_reg_preprocessor),
    ('classifier', LogisticRegression(
        class_weight='balanced', 
        solver='liblinear', 
        random_state=RANDOM_STATE, 
        max_iter=1000
    ))
])

log_reg_param_grid = {'classifier__C': [0.01, 0.1, 1.0, 10.0]}
log_reg_grid_search = GridSearchCV(
    estimator=log_reg_pipeline,
    param_grid=log_reg_param_grid,
    scoring='roc_auc',
    cv=5,
    n_jobs=-1
)
```

**Key Features**:
- **Pipeline**: Ensures preprocessing is applied consistently to training and test data
- **class_weight='balanced'**: Automatically adjusts for class imbalance (22.1% default rate)
- **GridSearchCV**: Systematically searches for optimal regularization parameter (C)
- **scoring='roc_auc'**: Uses ROC AUC for model selection (appropriate for imbalanced classification)
- **cv=5**: 5-fold cross-validation ensures robust hyperparameter selection

#### Random Forest Pipeline

```python
rf_param_grid = {
    'classifier__n_estimators': [200, 500],
    'classifier__max_depth': [None, 10, 20],
    'classifier__min_samples_leaf': [1, 5]
}
```

**Hyperparameters Explained**:
- **n_estimators**: Number of trees (200 vs 500) - more trees reduce variance but increase computation
- **max_depth**: Tree depth limits (None=unlimited, 10, 20) - controls overfitting
- **min_samples_leaf**: Minimum samples in leaf nodes - prevents overfitting on small samples

**Best Parameters Found**: `{'max_depth': 10, 'min_samples_leaf': 5, 'n_estimators': 500}`
- Shows the model benefits from regularization (limited depth, higher min_samples_leaf)

### 5. Model Evaluation Function

```python
def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate multiple metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
```

**Purpose**: Comprehensive evaluation using multiple metrics:
- **Accuracy**: Overall correctness (can be misleading with imbalanced data)
- **Precision**: Of predicted defaults, how many actually defaulted? (Reduces false alarms)
- **Recall**: Of actual defaults, how many were caught? (Reduces missed defaults)
- **F1-Score**: Harmonic mean of precision and recall (balanced metric)
- **ROC AUC**: Area under ROC curve (best for imbalanced classification, threshold-independent)
- **Confusion Matrix**: Shows true positives, false positives, true negatives, false negatives

**Why Multiple Metrics**: Different business contexts require different metrics. High precision = fewer false alarms, high recall = catch more defaults.

### 6. ROC Curve Visualization

```python
def plot_roc_curves(models, X_test, y_test):
    for name, model in models:
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc_score = roc_auc_score(y_test, y_proba)
        plt.plot(fpr, tpr, label=f'{name} (AUC = {auc_score:.3f})')
```

**Purpose**: 
- Visualizes model performance across all possible classification thresholds
- **ROC Curve**: Plots True Positive Rate vs False Positive Rate
- **AUC Score**: Higher area = better model at distinguishing defaults from non-defaults
- Helps compare models and select optimal threshold based on business needs

**Interpretation**: Random Forest (AUC=0.781) performs best, followed by Decision Tree (0.761) and Logistic Regression (0.733).

### 7. Feature Importance Analysis

```python
importances = dt_clf.feature_importances_
feat_importance_dt = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
}).sort_values("importance", ascending=False)
```

**Purpose**: Identifies which features drive predictions:
- **Top Feature**: `MAX_PAY_DELAY` (61.36% importance) - maximum payment delay is the strongest predictor
- **Other Key Features**: `PAY_0` (9.13%), `MAX_PAY_AMT` (7.54%), `AVG_PAY_DELAY` (3.10%)

**Business Insight**: Payment behavior (delays, amounts) is more predictive than demographics, which aligns with credit risk intuition.

### 8. Model Comparison and Selection

The project compares three models with different characteristics:

| Model | Strengths | Trade-offs |
|-------|-----------|------------|
| **Random Forest** | Highest accuracy & precision, best ROC AUC | Lower recall (misses some defaults) |
| Decision Tree | Balanced precision/recall, interpretable | Moderate performance across metrics |
| Logistic Regression | Highest recall (catches more defaults) | Lower precision (more false alarms) |

**Selection Criteria**: Random Forest selected for best overall performance (ROC AUC=0.781), though choice depends on business priorities:
- **High Precision Needed**: Random Forest (fewer false alarms)
- **High Recall Needed**: Logistic Regression (catch more defaults)
- **Interpretability Needed**: Decision Tree (easier to explain)

## 🎓 Key Learnings and Best Practices Demonstrated

1. **Feature Engineering**: Created meaningful aggregated features (averages, trends, ratios) that improve model performance
2. **Class Imbalance Handling**: Used balanced class weights and appropriate metrics (ROC AUC)
3. **Model-Specific Preprocessing**: Different preprocessing for linear vs tree-based models
4. **Hyperparameter Tuning**: Systematic grid search with cross-validation
5. **Comprehensive Evaluation**: Multiple metrics provide complete picture of model performance
6. **Reproducibility**: Fixed random seeds ensure consistent results
7. **Pipeline Design**: Clean, maintainable code using sklearn pipelines

## 🔮 Future Enhancements

- **Advanced Models**: Explore XGBoost, LightGBM, or Neural Networks
- **Feature Selection**: Implement recursive feature elimination or importance-based selection
- **Threshold Optimization**: Tune classification threshold based on cost-benefit analysis
- **Model Interpretability**: SHAP values or LIME for explaining individual predictions
- **Deployment**: Create API endpoint for real-time predictions
- **Monitoring**: Implement model performance tracking and drift detection

## 📝 Notes

- The dataset used is `default_of_credit_card_clients_prepared.csv` (not included in repository)
- All results are reproducible with `RANDOM_STATE = 42`
- The project assumes data has been preprocessed and feature-engineered in a previous step

---

**Author**: Data Science Project  
**Date**: 2024  
**License**: Educational/Portfolio Project
