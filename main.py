# %% [markdown]
# Data Analytics Portfolio — Space Launch Success Analysis (Example Project)
# 
# This is an example end-to-end data analytics project suitable for a portfolio notebook.
# All explanations, project goals, and reasoning are provided as comments and markdown cells.
# You can run this file as a Jupyter Notebook (it contains cell markers) or convert it to a .ipynb.
# 
# Project summary (short):
# Investigate what factors are associated with the success of space launch missions
# using a synthetic (example) dataset. The goal is to demonstrate data acquisition,
# cleaning, exploratory data analysis (EDA), hypothesis testing, a simple predictive
# model, and clear conclusions — all with explanatory comments for each step.
# 
# Git / Notebook instructions (brief):
# 1. Create a new repository on GitHub, e.g. `space-launch-portfolio`.
# 2. Add this notebook file (or an exported .ipynb) and a README explaining the project.
# 3. Commit changes locally and push: `git add .`, `git commit -m "Initial project"`,
#    `git push origin main`.
# 4. In the README include: project goals, brief methods, summary of findings, and a link to the notebook.
# 
# Note: This notebook uses *example / synthetic* data so you can run it without external downloads.

# %% [markdown]
# 1. Project goals and questions
# 
# Project Goals (explicit):
# - Build a reproducible data analysis pipeline demonstrating common data analytics skills.
# - Answer targeted questions about factors associated with launch success.
# - Produce clear, reproducible visualizations and a short model to predict success.
# 
# Specific questions we will try to answer:
# 1. What are the descriptive statistics of payload mass, cost, and success rates?
# 2. Do launches that fail carry significantly larger payloads than successful launches?
# 3. Which rocket types or countries have higher observed success rates in the sample?
# 4. Can a simple logistic regression predict success reasonably well using available features?

# %% [markdown]
# 2. Data acquisition (example data generation)
# 
# Explanation in comments:
# - For this portfolio project we will generate a synthetic dataset to emulate launch records.
# - Generating data allows us to ensure the notebook is self-contained. For a real project,
#   this step would be replaced by reading CSVs or querying APIs and saving to a local file.

# %%
# imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import ticker
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
)
from scipy import stats

# Set random seed for reproducibility
np.random.seed(42)

# %%
# Generate synthetic dataset
n = 1200  # number of simulated launches

years = np.random.randint(2000, 2025, size=n)
countries = np.random.choice(['USA', 'Russia', 'China', 'India', 'Europe', 'Japan', 'Private'], size=n,
                             p=[0.30, 0.18, 0.18, 0.08, 0.10, 0.06, 0.10])
rocket_types = np.random.choice(['Light', 'Medium', 'Heavy', 'Super-Heavy'], size=n, p=[0.35,0.35,0.25,0.05])
weather = np.random.choice(['Clear', 'Cloudy', 'Rain', 'High Winds'], size=n, p=[0.55,0.25,0.12,0.08])

# Payload mass depends on rocket type: Light small, Heavy large, etc.
payload_mass = []
for r in rocket_types:
    if r == 'Light':
        payload_mass.append(np.random.normal(500, 150))  # kg
    elif r == 'Medium':
        payload_mass.append(np.random.normal(3000, 700))
    elif r == 'Heavy':
        payload_mass.append(np.random.normal(15000, 3000))
    else:  # Super-Heavy
        payload_mass.append(np.random.normal(60000, 10000))

payload_mass = np.clip(payload_mass, a_min=20, a_max=None)  # no negative masses

# Base reliability by rocket type (these are example numbers for simulation only)
reliability_by_type = {'Light': 0.95, 'Medium': 0.92, 'Heavy': 0.90, 'Super-Heavy': 0.85}

# Weather penalty (reduces success probability)
weather_penalty = {'Clear': 0.0, 'Cloudy': -0.02, 'Rain': -0.06, 'High Winds': -0.10}

# Country-level reliability modifier (example)
country_modifier = {'USA': 0.01, 'Russia': -0.01, 'China': 0.00, 'India': -0.02, 'Europe': 0.00, 'Japan': 0.005, 'Private': 0.02}

# Create probabilities and simulate success. We'll simulate that extremely large payloads slightly increase failure risk
success_prob = []
for i in range(n):
    base = reliability_by_type[rocket_types[i]]
    mod = country_modifier[countries[i]]
    w = weather_penalty[weather[i]]
    # payload effect: heavier payloads (> 20k kg) slightly reduce success prob
    payload_effect = -0.000005 * max(payload_mass[i] - 20000, 0)
    prob = base + mod + w + payload_effect
    prob = np.clip(prob, 0.01, 0.99)
    success_prob.append(prob)

success = np.random.binomial(1, success_prob)

# Cost roughly scales with payload and rocket class
cost_musd = (payload_mass * np.random.normal(0.02, 0.003, size=n)) + \
            np.array([500 if r=='Super-Heavy' else 120 if r=='Heavy' else 40 if r=='Medium' else 10 for r in rocket_types])

# Build DataFrame
df = pd.DataFrame({
    'year': years,
    'country': countries,
    'rocket_type': rocket_types,
    'weather': weather,
    'payload_kg': payload_mass,
    'cost_musd': np.round(cost_musd, 2),
    'success': success
})

# Introduce some missing values to practice data wrangling
# Randomly set ~3% payloads to NaN
mask = np.random.rand(n) < 0.03
df.loc[mask, 'payload_kg'] = np.nan
# Randomly set some rocket types to missing (~1%)
mask2 = np.random.rand(n) < 0.01
df.loc[mask2, 'rocket_type'] = np.nan

# Quick peek
print("Dataset generated: rows=", df.shape[0])
print(df.head())

# %% [markdown]
# 3. Data Wrangling and Tidying
# Steps (explained in comments):
# - Inspect the dataset structure and missingness
# - Decide how to handle missing values: for payload we will impute median by rocket_type;
#   for missing rocket_type we will set to 'Unknown' and treat as a category
# - Make sure all variable types are correct

# %%
# Inspect
print('\nInfo:')
print(df.info())
print('\nMissing values by column:')
print(df.isnull().sum())

# Impute rocket_type missing -> 'Unknown'
df['rocket_type'] = df['rocket_type'].fillna('Unknown')

# For payload_kg, impute using median payload per rocket_type where available
# If rocket_type is Unknown for those rows, we'll impute using global median
median_by_type = df.groupby('rocket_type')['payload_kg'].median()

def impute_payload(row):
    if pd.isna(row['payload_kg']):
        t = row['rocket_type']
        if pd.notna(median_by_type.get(t)):
            return median_by_type.get(t)
        else:
            return df['payload_kg'].median()
    else:
        return row['payload_kg']

# Apply imputation
df['payload_kg'] = df.apply(impute_payload, axis=1)

# Confirm no more missing payload values
print('\nMissing after imputation:')
print(df.isnull().sum())

# Convert categorical columns to category dtype for memory & clarity
for c in ['country','rocket_type','weather']:
    df[c] = df[c].astype('category')

# Basic cleaning complete. Save a copy if desired
# df.to_csv('space_launch_synthetic.csv', index=False)

# %% [markdown]
# 4. Explore and describe the data (EDA)
# We'll compute summary statistics and produce a few visualizations.
# Comments explain why each visualization is useful.

# %%
# Summary statistics
print('\nSummary statistics for numerical fields:')
print(df[['payload_kg','cost_musd']].describe())

# Success rate overall
success_rate = df['success'].mean()
print(f"\nOverall success rate (sample): {success_rate:.3f}")

# Success rate by rocket_type
print('\nSuccess rate by rocket type:')
print(df.groupby('rocket_type')['success'].mean().sort_values(ascending=False))

# %%
# Visualizations: histogram of payload mass (gives distribution shape)
plt.figure(figsize=(8,4))
plt.hist(df['payload_kg'], bins=40)
plt.xlabel('Payload mass (kg)')
plt.ylabel('Count')
plt.title('Distribution of Payload Mass')
plt.grid(False)
plt.tight_layout()
plt.show()

# Boxplot of payload mass by rocket type (shows medians, IQRs, outliers)
plt.figure(figsize=(8,4))
sns.boxplot(x='rocket_type', y='payload_kg', data=df)
plt.yscale('symlog')  # use symmetric log to better display heavy tails
plt.ylabel('Payload mass (kg) [symlog]')
plt.title('Payload mass by Rocket Type')
plt.tight_layout()
plt.show()

# Bar chart: success rate by country
succ_by_country = df.groupby('country')['success'].mean().sort_values(ascending=False)
plt.figure(figsize=(8,4))
succ_by_country.plot(kind='bar')
plt.ylabel('Success rate')
plt.title('Success Rate by Country (sample)')
plt.ylim(0,1)
plt.tight_layout()
plt.show()

# Scatter payload vs cost colored by success (use small alpha for overlapping points)
plt.figure(figsize=(7,5))
plt.scatter(df['payload_kg'], df['cost_musd'], c=df['success'], alpha=0.6)
plt.xscale('log')
plt.xlabel('Payload mass (kg) [log scale]')
plt.ylabel('Cost (million USD)')
plt.title('Payload vs Cost (color=success)')
plt.colorbar(label='success (1=success,0=failure)')
plt.tight_layout()
plt.show()

# %% [markdown]
# 5. Hypothesis Testing (example)
# Question: Do failing launches have significantly different (higher) payloads than successful launches?
# - We'll use an independent two-sample t-test (unequal variances) to compare means.
# - Null hypothesis H0: mean(payload_success) == mean(payload_failure)
# - Alternative H1: they are different (two-sided), but we'll interpret directionally.

# %%
payload_success = df.loc[df['success']==1, 'payload_kg']
payload_failure = df.loc[df['success']==0, 'payload_kg']

# Use Welch's t-test (doesn't assume equal variances)
t_stat, p_val = stats.ttest_ind(payload_success, payload_failure, equal_var=False)

print(f"t-statistic = {t_stat:.3f}, p-value = {p_val:.3f}")

# Compute group means to interpret
mean_succ = payload_success.mean()
mean_fail = payload_failure.mean()
print(f"Mean payload - success: {mean_succ:.1f} kg, failure: {mean_fail:.1f} kg")

# Interpretation (in comments):
# - If p_val < 0.05 we reject the null and conclude there is statistical evidence of a difference.
# - Also look at means to see direction: in our simulated sample, failures might have slightly higher means.

# %% [markdown]
# 6. Modeling: Simple Logistic Regression to predict Success
# Steps (comments):
# - Choose features: payload_kg (log transform helps), cost_musd, rocket_type, weather, country
# - Split into train/test sets
# - Use a pipeline with preprocessing (scaling numeric, one-hot encode categorical)
# - Train LogisticRegression and evaluate with accuracy, classification report, ROC AUC

# %%
# Feature engineering: add a log-payload column to reduce skew
# (we add a tiny constant before log to avoid log(0) issues)
df['log_payload'] = np.log1p(df['payload_kg'])

features = ['log_payload','cost_musd','rocket_type','weather','country']
X = df[features]
y = df['success']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)

# Preprocessing pipeline: numeric scaler, categorical one-hot
numeric_features = ['log_payload','cost_musd']
cat_features = ['rocket_type','weather','country']

numeric_transformer = Pipeline(steps=[('scaler', StandardScaler())])
cat_transformer = Pipeline(steps=[('onehot', OneHotEncoder(handle_unknown='ignore'))])

preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_features),
    ('cat', cat_transformer, cat_features)
])

clf = Pipeline(steps=[('preprocessor', preprocessor),
                      ('classifier', LogisticRegression(max_iter=1000))])

# Fit the model
clf.fit(X_train, y_train)

# Predictions
y_pred = clf.predict(X_test)
probs = clf.predict_proba(X_test)[:,1]

# Evaluation metrics
acc = accuracy_score(y_test, y_pred)
print(f"\nLogistic Regression accuracy on test set: {acc:.3f}")
print('\nClassification report:')
print(classification_report(y_test, y_pred))

# Confusion matrix (simple)
cm = confusion_matrix(y_test, y_pred)
print('\nConfusion matrix:')
print(cm)

# ROC AUC
auc = roc_auc_score(y_test, probs)
print(f"\nROC AUC: {auc:.3f}")

# Plot ROC curve
fpr, tpr, thresholds = roc_curve(y_test, probs)
plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, label=f'ROC curve (AUC = {auc:.3f})')
plt.plot([0,1],[0,1],'--', label='Random')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - Logistic Regression')
plt.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# 7. Model interpretation & feature importance (comments)
# - For logistic regression with one-hot encoding, coefficients correspond to log-odds changes.
# - We can extract and display the top positive/negative coefficients to get a sense of important features.

# %%
# Extract feature names after preprocessing
# For ColumnTransformer + OneHotEncoder it's a bit involved to reconstruct names
onehot_cols = clf.named_steps['preprocessor'].named_transformers_['cat'] \
    .named_steps['onehot'].get_feature_names_out(cat_features)
feature_names = numeric_features + list(onehot_cols)
coefs = clf.named_steps['classifier'].coef_[0]
feat_imp = pd.DataFrame({'feature': feature_names, 'coef': coefs})
feat_imp = feat_imp.sort_values(by='coef', ascending=False)

print('\nTop positive coefficients (increase success probability):')
print(feat_imp.head(8))
print('\nTop negative coefficients (decrease success probability):')
print(feat_imp.tail(8))

# %% [markdown]
# 8. Evaluation (what we learned and limitations)
# Comments / reflections:
# - The model is a simple baseline. Accuracy and AUC will depend on the synthetic relationships we injected.
# - In real-world analysis, more careful feature engineering, cross-validation, and calibration are needed.
# - Limitations of this synthetic example:
#   * The data generating process was simulated with chosen parameters — results do not reflect any real agency.
#   * Important features in real life (engine telemetry, launch pad details, pre-launch checks) are not included.
# - For a portfolio, note these limitations explicitly and state how you'd obtain/clean more realistic data.

# %% [markdown]
# 9. Conclusion (short)
# - We demonstrated an end-to-end analysis: data generation (acquisition), cleaning, EDA, hypothesis testing,
#   simple predictive modeling, and interpretation.
# - Example findings (from this synthetic sample):
#   * Overall success rate is shown above (printout). Some rocket types and countries show higher rates.
#   * Hypothesis test compared mean payload by success status; p-value tells whether the difference is statistically significant.
#   * Logistic regression produced a baseline predictive model with ROC AUC printed above.
# - Next steps for a real portfolio submission:
#   1. Replace synthetic data with a real dataset (e.g., open launch logs, NASA/CNES/Catalogs) and cite sources.
#   2. Add more advanced models and cross-validation, feature selection, and interpretability (SHAP, LIME).
#   3. Create a README and a short write-up (1 page) summarizing findings and business/technical implications.

# %% [markdown]
# 10. Appendix: Quick tips for packaging this as a portfolio item
# - Keep the notebook organized: a short summary at the top, followed by clear section headers (as present here).
# - Include only necessary visualizations (3-6) that tell a consistent story.
# - In the GitHub repo, add a README with: project overview, dataset description, key findings, and how to run.
# - Consider exporting key visualizations as PNGs and including them in README for quick preview.

# End of notebook
print('\nNotebook script complete. If you run this in Jupyter you will see the figures and outputs inline.')
