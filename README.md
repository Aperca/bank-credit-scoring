## Credit Scoring Business Understanding

### 1. Basel II Accord & Model Interpretability
**Summary**: The Basel II Accord requires banks to maintain capital reserves proportional to their risk exposure. This influences our model development in two key ways:
- **Regulatory Scrutiny**: Our model must be transparent enough for regulators to audit and validate
- **Capital Calculation**: Model predictions directly impact how much capital Bati Bank must hold
- **Documentation Requirements**: Every modeling decision must be thoroughly documented for compliance


### 2. Proxy Variable Necessity and Risks
**What is a Proxy Variable?**
A proxy is a substitute measurement when we can't directly observe what we really want to measure.


**Why We Need a Proxy**: Our e-commerce dataset lacks direct "loan default" labels because these are shopping transactions, not loan payments. We must infer credit risk from shopping behavior patterns.

**Business Risks of Using a Proxy**:
1. **False Positives**: Labeling safe customers as risky → lost revenue
2. **False Negatives**: Labeling risky customers as safe → financial losses
3. **Regulatory Risk**: Using unvalidated proxies could violate fair lending laws
4. **Reputation Risk**: Poor predictions damage customer trust

### 3. Model Trade-offs: Simple vs. Complex
**Comparison for Bati Bank's Context**:

| Factor | Logistic Regression (Simple) | Gradient Boosting (Complex) |
|--------|------------------------------|-----------------------------|
| **Interpretability** | High - Clear coefficients show feature importance | Low - "Black box" requires additional explanation tools |
| **Regulatory Approval** | Easier - Regulators understand linear models | Harder - Requires extensive validation and SHAP explanations |
| **Predictive Power** | Moderate - May miss complex patterns | High - Can capture non-linear relationships |
| **Implementation Speed** | Fast - Quick to train and deploy | Slower - Requires more computational resources |
| **Our Recommendation** | **Start with Logistic Regression** for initial compliance, then test if added complexity from Gradient Boosting justifies regulatory hurdles |

## EDA Key Findings

1. **Financial Transaction Nature**: 39.92% negative amounts reveal this is payment/refund data, not retail shopping data
2. **Fraud Concentration**: Large transactions (>$10,000) have 3.03% fraud rate vs 0.01% for small transactions
3. **Customer Segmentation**: Created RFM profiles showing average customer has 26 transactions over $171K total spend
4. **Risk Proxy Developed**: Multi-factor risk score using fraud history, transaction size, balance patterns, and inactivity
5. **Data Quality**: No missing values, but discovered Amount/Value discrepancy requiring investigation

## Business Implications

- Large transactions require extra fraud scrutiny in credit decisions
- Negative balances may indicate financial stress worthy of credit risk consideration
- The 40% negative transaction rate suggests deeper financial behavior analysis is needed

### Task 3: Feature Engineering Pipeline
**Objective**: Transform raw transaction data into model-ready features using RFM analysis

**Implementation**:
- Created `RFMAggregator` class to calculate Recency, Frequency, Monetary features
- Engineered additional features based on EDA discoveries:
  - `negative_ratio`: Percentage of negative transactions (from 39.92% discovery)
  - `large_txn_count`: Count of transactions > $10,000 (from 3.03% fraud discovery)
  - `amount_std`: Transaction consistency metric
- Built sklearn Pipeline for reproducible data processing
- Output: 12 engineered features per customer

### Task 4: Proxy Target Creation  
**Objective**: Create high-risk labels using unsupervised learning on RFM features

**Implementation**:
- Applied K-means clustering (`n_clusters=3`) on scaled RFM features
- Identified high-risk cluster as customers with:
  - High recency (inactive for long periods)
  - Low frequency (infrequent transactions)
  - Low monetary value (low spending)
- Created binary target variable `is_high_risk`
- Visualized clusters with segmentation analysis

### Task 5: Model Training & Experiment Tracking
**Objective**: Train, compare, and track multiple credit risk models

**Models Trained**:
1. Logistic Regression – Baseline interpretable model (Basel II compliant)
2. Random Forest – Balanced performance with feature importance
3. XGBoost – High-performance gradient boosting

**Evaluation Metrics**:
- ROC-AUC (primary metric for credit risk)
- F1-score
- Precision
- Recall

**MLflow Integration**:
- Tracked experiments with parameters and metrics
- Logged feature importance and model artifacts
- Enabled model comparison and reproducibility

### Task 6: Model Deployment & CI/CD
**Objective**: Package the model as an API with automated testing

**API Development**:
- Built FastAPI with endpoints:
  - `POST /predict`
  - `GET /health`
  - `GET /model-info`
- Implemented Pydantic models for validation
- Added comprehensive error handling

**Containerization**:
- Dockerfile for environment consistency
- docker-compose for local development

**CI/CD Pipeline**:
- GitHub Actions for automated testing
- Linting with flake8
- Docker build validation

## Project Structure

```text
credit-risk-alternative-data/
├── .github/workflows/ci.yml
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   └── eda.ipynb
├── src/
│   ├── data_processing.py
│   ├── feature_engineering.py
│   ├── target_engineering.py
│   ├── train.py
│   └── api/
│       ├── main.py
│       └── pydantic_models.py
├── tests/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## How to Run the Project

### 1. Setup Environment
```bash
pip install -r requirements.txt
```

### 2. Run the Full Pipeline
```bash
python run_feature_engineering.py
python run_target_engineering.py
python run_model_training.py
mlflow ui
```

### 3. Run the API
```bash
uvicorn src.api.main:app --reload
# or
docker-compose up
```

### 4. API Documentation
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## Key Findings & Results

### Data Insights
- Customers: 3,742
- Average transactions per customer: 26
- High-risk customers: ~25%
- Large transactions (> $10,000) show higher fraud rates

### Model Performance
- Best Model: TBD
- ROC-AUC: TBD
- Key Predictive Features: TBD

## Business Impact
- Enables data-driven credit decisions
- Improves early risk identification
- Supports regulatory transparency
- Automates credit risk evaluation

## Future Improvements
- Validate proxy target with real loan outcomes
- Add more alternative data sources
- Implement data drift monitoring
- Conduct fairness and bias audits

## Lessons Learned
- Proxy variables are essential when labels are unavailable
- RFM analysis is effective for behavioral segmentation
- MLOps is critical for production-ready ML
- Explainability is mandatory in financial ML systems
