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