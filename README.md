# Machine Learning Fundamentals - Customer Churn Prediction
A comprehensive machine learning project for predicting customer churn in the telecommunications industry. This project demonstrates the complete ML pipeline from exploratory data analysis and feature engineering to model training, evaluation, and deployment.

## Team : AAI-510 Group 3

### Members

- Manu Malla 
- Anugrah Rastogi
- Bharath TS

### Instructor

- Ankur Singh Bist, M.S.

## 📋 Project Overview

This repository contains a group project focused on building and deploying a machine learning model to predict customer churn. The project follows best practices for ML development including:

- **Exploratory Data Analysis (EDA)**: Comprehensive data exploration and visualization
- **Feature Engineering**: Creating meaningful features to improve model performance
- **Model Development**: Training and comparing multiple ML algorithms
- **Model Evaluation**: Rigorous evaluation using cross-validation and multiple metrics
- **Deployment**: Flask API for real-time predictions

## 🏗️ Project Structure

```
.
├── Deployment/
│   └── app.py                          # Flask API for churn prediction
├── EDA_and_Feature_engineering/
│   └── eda_feature_engineering.ipynb   # Jupyter notebook for EDA and feature engineering
├── Modelling/
│   ├── best_churn_model.pkl            # Trained machine learning model
│   ├── model_comparison_results.csv    # Comparison of all evaluated models
│   ├── model_metrics.json              # Performance metrics of best model
│   ├── model_training_fixed.ipynb      # Model training and evaluation notebook
│   └── preprocessor.pkl                # Data preprocessing pipeline
└── README.md                           # Project documentation
```

##  Features

- **Comprehensive EDA**: Detailed exploratory data analysis with visualizations
- **Advanced Feature Engineering**: 10+ engineered features for improved prediction
- **Multiple Model Evaluation**: Comparison of 8 different ML algorithms
- **Cross-Validation**: Robust model evaluation using k-fold cross-validation
- **REST API**: Flask-based API for single and batch predictions
- **Model Persistence**: Saved model artifacts for easy deployment

##  Model Performance

The best performing model achieves the following metrics:

| Metric | Value |
|--------|-------|
| **Accuracy** | 75.73% |
| **Precision** | 53.03% |
| **Recall** | 74.87% |
| **F1-Score** | 62.08% |
| **ROC-AUC** | 82.47% |
| **Best Model** | SVM (Support Vector Machine) |

### Model Comparison Results

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | CV-F1-Mean | CV-F1-Std |
|-------|----------|-----------|--------|----------|---------|------------|-----------|
| SVM | 75.73% | 53.03% | 74.87% | 62.08% | 82.47% | 79.87% | 1.41% |
| Logistic Regression | 74.02% | 50.69% | 78.88% | 61.72% | 84.43% | 78.10% | 1.12% |
| Gradient Boosting | 78.14% | 57.82% | 65.24% | 61.31% | 84.00% | 83.48% | 7.87% |
| LightGBM | 78.42% | 59.51% | 58.56% | 59.03% | 83.26% | 83.27% | 10.32% |
| XGBoost | 78.50% | 60.00% | 56.95% | 58.44% | 82.85% | 82.62% | 11.23% |
| Random Forest | 77.36% | 57.22% | 58.29% | 57.75% | 82.35% | 85.55% | 7.04% |
| KNN | 68.20% | 44.01% | 72.73% | 54.84% | 76.88% | 82.11% | 1.46% |
| Decision Tree | 72.96% | 49.16% | 54.81% | 51.83% | 67.14% | 78.13% | 6.67% |

##  Technologies Used

- **Python**: Primary programming language
- **scikit-learn**: Machine learning algorithms and preprocessing
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **Flask**: Web framework for API deployment
- **Jupyter Notebook**: Interactive development environment
- **joblib**: Model serialization

##  Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Clone the repository:
```bash
git clone https://github.com/ManukumarMS/Machine-Learning-Fundamentals.git
cd Machine-Learning-Fundamentals
```

2. Install required dependencies:
```bash
pip install pandas numpy scikit-learn flask flask-cors joblib jupyter matplotlib seaborn
```

##  Usage

### 1. Exploratory Data Analysis

Open the EDA notebook to explore the dataset:
```bash
jupyter notebook EDA_and_Feature_engineering/eda_feature_engineering.ipynb
```

This notebook includes:
- Data loading and inspection
- Statistical analysis
- Data visualization
- Feature engineering
- Data preprocessing

### 2. Model Training

Run the model training notebook:
```bash
jupyter notebook Modelling/model_training_fixed.ipynb
```

This notebook covers:
- Data preprocessing and splitting
- Training 8 different ML models
- Model comparison and evaluation
- Hyperparameter tuning
- Saving the best model and artifacts

### 3. Deployment

Start the Flask API server:
```bash
cd Deployment
python app.py
```

The API will be available at `http://localhost:5000`

## 🔌 API Endpoints

### Health Check
```bash
GET /health
```

### Single Prediction
```bash
POST /predict
Content-Type: application/json

{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 12,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "Yes",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 70.35,
  "TotalCharges": 844.2
}
```

### Batch Prediction
```bash
POST /batch_predict
Content-Type: application/json

{
  "customers": [
    {customer_data_1},
    {customer_data_2},
    ...
  ]
}
```

### Model Information
```bash
GET /model_info
```

### Required Features
```bash
GET /features
```

##  Sample API Responses

### Health Check Response
```bash
curl http://localhost:5000/health
```
```json
{
  "model_loaded": true,
  "preprocessor_loaded": true,
  "status": "healthy",
  "timestamp": "2026-06-20T09:21:18.371294"
}
```

### Single Prediction Response
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":12,"PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic","OnlineSecurity":"No","OnlineBackup":"Yes","DeviceProtection":"No","TechSupport":"No","StreamingTV":"Yes","StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":70.35,"TotalCharges":844.2}'
```
```json
{
  "churn_prediction": "Yes",
  "prediction": 1,
  "probability": 0.7881833096564637,
  "risk_level": "High",
  "timestamp": "2026-06-20T09:21:10.009069"
}
```

### Batch Prediction Response
```bash
curl -X POST http://localhost:5000/batch_predict \
  -H "Content-Type: application/json" \
  -d '{"customers":[{"gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":12,"PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic","OnlineSecurity":"No","OnlineBackup":"Yes","DeviceProtection":"No","TechSupport":"No","StreamingTV":"Yes","StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":70.35,"TotalCharges":844.2},{"gender":"Male","SeniorCitizen":1,"Partner":"No","Dependents":"No","tenure":60,"PhoneService":"Yes","MultipleLines":"Yes","InternetService":"DSL","OnlineSecurity":"Yes","OnlineBackup":"Yes","DeviceProtection":"Yes","TechSupport":"Yes","StreamingTV":"No","StreamingMovies":"No","Contract":"Two year","PaperlessBilling":"No","PaymentMethod":"Bank transfer (automatic)","MonthlyCharges":90.5,"TotalCharges":5430.0}]}'
```
```json
{
  "results": [
    {
      "churn_prediction": "Yes",
      "customer_id": "customer_0",
      "prediction": 1,
      "probability": 0.7881833096564637,
      "risk_level": "High"
    },
    {
      "churn_prediction": "No",
      "customer_id": "customer_1",
      "prediction": 0,
      "probability": 0.01224695063087632,
      "risk_level": "Low"
    }
  ],
  "summary": {
    "churn_rate": 0.5,
    "high_risk_customers": 1,
    "predicted_churn": 1,
    "total_customers": 2
  },
  "timestamp": "2026-06-20T09:21:39.113316"
}
```

### Model Information Response
```bash
curl http://localhost:5000/model_info
```
```json
{
  "feature_info": {
    "categorical_features": [
      "gender",
      "Partner",
      "Dependents",
      "PhoneService",
      "MultipleLines",
      "InternetService",
      "OnlineSecurity",
      "OnlineBackup",
      "DeviceProtection",
      "TechSupport",
      "StreamingTV",
      "StreamingMovies",
      "Contract",
      "PaperlessBilling",
      "PaymentMethod",
      "TenureGroup"
    ],
    "feature_names_after_encoding": [
      "SeniorCitizen",
      "tenure",
      "MonthlyCharges",
      "TotalCharges",
      "AvgMonthlyCharges",
      "TotalChargesRatio",
      "HasInternet",
      "HasPhone",
      "StreamingCount",
      "SecurityCount",
      "SeniorWithDependents",
      "PaperlessElectronic",
      "ServiceCount",
      "ChargesPerService",
      "gender_Female",
      "gender_Male",
      "Partner_No",
      "Partner_Yes",
      "Dependents_No",
      "Dependents_Yes",
      "PhoneService_No",
      "PhoneService_Yes",
      "MultipleLines_No",
      "MultipleLines_No phone service",
      "MultipleLines_Yes",
      "InternetService_DSL",
      "InternetService_Fiber optic",
      "InternetService_No",
      "OnlineSecurity_No",
      "OnlineSecurity_No internet service",
      "OnlineSecurity_Yes",
      "OnlineBackup_No",
      "OnlineBackup_No internet service",
      "OnlineBackup_Yes",
      "DeviceProtection_No",
      "DeviceProtection_No internet service",
      "DeviceProtection_Yes",
      "TechSupport_No",
      "TechSupport_No internet service",
      "TechSupport_Yes",
      "StreamingTV_No",
      "StreamingTV_No internet service",
      "StreamingTV_Yes",
      "StreamingMovies_No",
      "StreamingMovies_No internet service",
      "StreamingMovies_Yes",
      "Contract_Month-to-month",
      "Contract_One year",
      "Contract_Two year",
      "PaperlessBilling_No",
      "PaperlessBilling_Yes",
      "PaymentMethod_Bank transfer (automatic)",
      "PaymentMethod_Credit card (automatic)",
      "PaymentMethod_Electronic check",
      "PaymentMethod_Mailed check",
      "TenureGroup_0-1yr",
      "TenureGroup_1-2yr",
      "TenureGroup_2-4yr",
      "TenureGroup_4-5yr",
      "TenureGroup_5+yr",
      "TenureGroup_nan"
    ],
    "numerical_features": [
      "SeniorCitizen",
      "tenure",
      "MonthlyCharges",
      "TotalCharges",
      "AvgMonthlyCharges",
      "TotalChargesRatio",
      "HasInternet",
      "HasPhone",
      "StreamingCount",
      "SecurityCount",
      "SeniorWithDependents",
      "PaperlessElectronic",
      "ServiceCount",
      "ChargesPerService"
    ],
    "target_column": "Churn"
  },
  "model_metrics": {
    "accuracy": 0.7572746628814763,
    "f1_score": 0.6208425720620843,
    "model_name": "SVC",
    "precision": 0.5303030303030303,
    "recall": 0.7486631016042781,
    "roc_auc": 0.8246544731199462,
    "timestamp": "2026-06-20 09:11:25"
  },
  "timestamp": "2026-06-20T09:21:12.292422"
}
```

### Features Response
```bash
curl http://localhost:5000/features
```
```json
{
  "categorical_features": [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "TenureGroup"
  ],
  "numerical_features": [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "AvgMonthlyCharges",
    "TotalChargesRatio",
    "HasInternet",
    "HasPhone",
    "StreamingCount",
    "SecurityCount",
    "SeniorWithDependents",
    "PaperlessElectronic",
    "ServiceCount",
    "ChargesPerService"
  ],
  "optional_fields": [
    "customerID"
  ],
  "required_fields": [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges"
  ]
}
```

##  Command Line Usage

### Using predict.py Script

**Single Prediction:**
```bash
python3 predict.py --mode single --input '{"gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":12,"PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic","OnlineSecurity":"No","OnlineBackup":"Yes","DeviceProtection":"No","TechSupport":"No","StreamingTV":"Yes","StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":70.35,"TotalCharges":844.2}'
```
```
Loading model artifacts...
Model and preprocessor loaded successfully

============================================================
PREDICTION RESULT
============================================================
Churn Prediction: Yes
Probability: 0.7882
Risk Level: High
============================================================
```

**CSV Prediction:**
```bash
python3 predict.py --mode csv --input customers.csv --output predictions.csv
```

##  Models Evaluated

The project evaluates the following machine learning algorithms:

1. **Support Vector Machine (SVM)** - Best performing model
2. **Logistic Regression** - Baseline linear model
3. **Gradient Boosting** - Ensemble boosting method
4. **LightGBM** - Gradient boosting framework
5. **XGBoost** - Extreme gradient boosting
6. **Random Forest** - Ensemble of decision trees
7. **K-Nearest Neighbors (KNN)** - Instance-based learning
8. **Decision Tree** - Simple tree-based classifier

##  Key Insights

- **SVM** achieved the best balance of precision and recall
- **Random Forest** showed the highest cross-validation F1-score (85.55%)
- **Gradient Boosting** achieved the highest accuracy (78.14%)
- All models show good discriminative ability (ROC-AUC > 0.67)
- Cross-validation results indicate stable model performance

##  Contributing

This is a group project for machine learning fundamentals. Contributions should follow these guidelines:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

##  Project Team

This project was developed as part of a machine learning fundamentals group assignment.

##  License

This project is part of an educational assignment. Please contact the repository maintainers for usage permissions.

##  Acknowledgments

- Telco Customer Churn dataset for providing the data
- scikit-learn documentation and community
- Machine learning fundamentals course instructor : Ankur Singh Bist, M.S 

##  Contact

For questions or suggestions about this project, please open an issue in the repository or contact the project maintainers.

---

**Note**: This project demonstrates the complete machine learning pipeline from data analysis to deployment. It serves as an educational resource for understanding ML fundamentals and best practices.
