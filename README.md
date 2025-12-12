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