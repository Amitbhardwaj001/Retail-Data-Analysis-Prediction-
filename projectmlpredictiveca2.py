# ============================================================
# FULL RETAIL ML PROJECT – ONE PAGE COMPLETE VERSION
# Covers Regression, Classification, Clustering, PCA, Apriori,
# Hierarchical, Learning Curves, Neural Net, Ensembles, CV, OLS, Polynomial
# Dataset: Online Retail II (UCI)
# ============================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, KFold, LeaveOneOut, learning_curve
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import *
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, BaggingClassifier
from mlxtend.frequent_patterns import apriori, association_rules
from scipy.cluster.hierarchy import dendrogram, linkage
import statsmodels.api as sm
import matplotlib.pyplot as plt

# ================================
# 1. LOAD + CLEAN DATA
# ================================
df = pd.read_excel(r"C:\Users\acer\OneDrive\Desktop\online_retail_II.xlsx")
df = df.rename(columns={
    "Invoice": "InvoiceNo",
    "Price": "UnitPrice",
    "Customer ID": "CustomerID"
})

df = df[~df['InvoiceNo'].astype(str).str.startswith("C")]
df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]
df = df.dropna(subset=['CustomerID'])
df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
df["CustomerID"] = df["CustomerID"].astype(int)

# ================================
# 2. RFM FEATURE ENGINEERING
# ================================
ref_date = df["InvoiceDate"].max()
rfm = df.groupby("CustomerID").agg({
    "InvoiceDate": lambda x: (ref_date - x.max()).days,
    "InvoiceNo": "nunique",
    "TotalPrice": "sum"
}).reset_index()
rfm.columns = ["CustomerID", "Recency", "Frequency", "Monetary"]

rfm_log = rfm.copy()
for col in ["Recency", "Frequency", "Monetary"]:
    rfm_log[col+"_log"] = np.log1p(rfm[col])

# ================================
# 3. REGRESSION MODELS
# ================================
X = rfm[["Recency", "Frequency"]]
y = rfm["Monetary"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# (A) Multiple Linear Regression
reg = LinearRegression()
reg.fit(X_train, y_train)
pred_reg = reg.predict(X_test)

# (B) Polynomial Regression (degree 2)
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)
Xp_train, Xp_test, yp_train, yp_test = train_test_split(X_poly, y, test_size=0.2, random_state=42)

poly_model = LinearRegression()
poly_model.fit(Xp_train, yp_train)
pred_poly = poly_model.predict(Xp_test)

# (C) OLS Regression (StatsModels)
X_ols = sm.add_constant(X)
ols_model = sm.OLS(y, X_ols).fit()

print("\n--- REGRESSION RESULTS ---")
print("Linear Reg R²:", r2_score(y_test, pred_reg))
print("Polynomial Reg R²:", r2_score(yp_test, pred_poly))
print("\nOLS Summary:")
print(ols_model.summary())

# ================================
# 4. CLASSIFICATION MODELS
# ================================
threshold = rfm["Monetary"].quantile(0.75)
rfm["HighValue"] = (rfm["Monetary"] >= threshold).astype(int)

Xc = rfm_log[["Recency_log", "Frequency_log", "Monetary_log"]]
yc = rfm["HighValue"]

scaler = StandardScaler()
Xc_scaled = scaler.fit_transform(Xc)

Xc_train, Xc_test, yc_train, yc_test = train_test_split(Xc_scaled, yc, test_size=0.2, random_state=42)

def evaluate(name, model):
    pred = model.predict(Xc_test)
    proba = model.predict_proba(Xc_test)[:,1] if hasattr(model, "predict_proba") else None
    print(f"\n--- {name} ---")
    print("Accuracy:", accuracy_score(yc_test, pred))
    print("Precision:", precision_score(yc_test, pred))
    print("Recall:", recall_score(yc_test, pred))
    print("F1:", f1_score(yc_test, pred))
    if proba is not None:
        print("AUC:", roc_auc_score(yc_test, proba))

models = {
    "Logistic Regression": LogisticRegression(),
    "KNN": KNeighborsClassifier(),
    "Naive Bayes": GaussianNB(),
    "Decision Tree": DecisionTreeClassifier(max_depth=5),
    "SVM": SVC(probability=True),
    "MLP Neural Net": MLPClassifier(hidden_layer_sizes=(32,16), max_iter=300)
}

for name, model in models.items():
    model.fit(Xc_train, yc_train)
    evaluate(name, model)

# ================================
# 5. CLUSTERING (K-MEANS)
# ================================
Xk = scaler.fit_transform(rfm_log[["Recency_log","Frequency_log","Monetary_log"]])

# (A) Elbow Method
inertias = []
for k in range(1, 10):
    km = KMeans(n_clusters=k, n_init="auto", random_state=42)
    km.fit(Xk)
    inertias.append(km.inertia_)

plt.plot(range(1,10), inertias, marker="o")
plt.title("Elbow Method")
plt.show()

# (B) Silhouette Score
for k in range(2, 7):
    km = KMeans(n_clusters=k, n_init="auto", random_state=42)
    labels = km.fit_predict(Xk)
    print(f"k={k}, silhouette={silhouette_score(Xk, labels)}")

# Final KMeans
kmeans = KMeans(n_clusters=4, n_init="auto", random_state=42)
rfm["Cluster"] = kmeans.fit_predict(Xk)

print("\n--- K-MEANS SEGMENTS ---")
print(rfm.groupby("Cluster")[["Recency","Frequency","Monetary"]].mean())

# ================================
# 6. HIERARCHICAL CLUSTERING
# ================================
sample = Xk[:300]   # dendrogram on sample to avoid memory issues
Z = linkage(sample, method="ward")
plt.figure(figsize=(10,5))
dendrogram(Z, truncate_mode="lastp", p=30)
plt.title("Hierarchical Dendrogram")
plt.show()

# ================================
# 7. PCA DIMENSIONALITY REDUCTION
# ================================
pca = PCA(n_components=2)
pca_values = pca.fit_transform(Xk)
print("\nPCA explained variance:", pca.explained_variance_ratio_)

# ================================
# 8. ASSOCIATION RULES (APRIORI)
# ================================
# ================================
# 8. ASSOCIATION RULES (APRIORI)
# ================================

# Create InvoiceNo × StockCode matrix
basket = df.groupby(["InvoiceNo", "StockCode"])["Quantity"].sum().unstack().fillna(0)

# Convert to boolean (fast, no warnings)
basket = basket.astype(bool)

# Reduce dataset: remove rare products
item_counts = basket.sum(axis=0)
basket = basket.loc[:, item_counts >= 50]  # keep items purchased >= 50 times

print("Basket shape after filtering:", basket.shape)

# Run Apriori safely
from mlxtend.frequent_patterns import apriori, association_rules

freq_items = apriori(basket,
                     min_support=0.01,
                     use_colnames=True)

rules = association_rules(freq_items,
                           metric="lift",
                           min_threshold=1.0)

print("\n--- TOP 5 ASSOCIATION RULES ---")
print(rules.sort_values("lift", ascending=False).head(5))


# ================================
# 9. ENSEMBLE LEARNING
# ================================
ensembles = {
    "Random Forest": RandomForestClassifier(n_estimators=200),
    "Gradient Boosting": GradientBoostingClassifier(),
    "Bagging": BaggingClassifier(DecisionTreeClassifier())
}
for name, model in ensembles.items():
    model.fit(Xc_train, yc_train)
    evaluate(name, model)

# ================================
# 10. CROSS VALIDATION
# ================================
cv = KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(LogisticRegression(), Xc_scaled, yc, cv=cv, scoring="accuracy")

loo = LeaveOneOut()
loo_scores = cross_val_score(LogisticRegression(), Xc_scaled[:300], yc[:300], cv=loo)  # subset for speed

print("\nK-Fold CV Mean Accuracy:", cv_scores.mean())
print("LOO Accuracy (sampled):", loo_scores.mean())

# ================================
# 11. LEARNING CURVE (BIAS–VARIANCE)
# ================================
train_sizes, train_scores, val_scores = learning_curve(
    LogisticRegression(), Xc_scaled, yc,
    train_sizes=np.linspace(0.1, 1.0, 5),
    cv=5, scoring='accuracy'
)

plt.plot(train_sizes, train_scores.mean(axis=1), label="Train")
plt.plot(train_sizes, val_scores.mean(axis=1), label="Validation")
plt.title("Learning Curve (Bias–Variance)")
plt.legend()
plt.show()
