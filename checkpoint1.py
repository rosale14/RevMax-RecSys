# Checkpoint 1: Content-Based Recommendation Systems

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# Reproducibility
RANDOM_STATE = 42

# Recommendation settings
TOP_K = 5




# -----------------------------------------
# 1. Generate Synthetic Users and Items
# -----------------------------------------

def generate_data(n_users=1000, n_items=200, n_features=20, seed=42):

    np.random.seed(seed)

    # Generate users
    users = pd.DataFrame(
        np.random.normal(0, 1, (n_users, n_features)),
        columns=[f"user_attr_{i}" for i in range(n_features)]
    )

    users["user_idx"] = range(n_users)

    # Assign user segments
    users["segment"] = np.random.choice(
        ["budget", "mainstream", "premium"],
        size=n_users,
        p=[0.3, 0.5, 0.2]
    )

    # Generate items
    items = pd.DataFrame(
        np.random.normal(0, 1, (n_items, n_features)),
        columns=[f"item_attr_{i}" for i in range(n_features)]
    )

    items["item_idx"] = range(n_items)

    items["category"] = np.random.choice(
        ["electronics", "books", "clothing", "home"],
        size=n_items,
        p=[0.2, 0.3, 0.3, 0.2]
    )

    items["price"] = np.random.gamma(
        shape=2,
        scale=50,
        size=n_items
    )

    return users, items


# Generate the data
users, items = generate_data()

print("Users:", users.shape)
print("Items:", items.shape)
print("\nUser preview:")
print(users.head())

print("\nItem preview:")
print(items.head())


# -----------------------------------------
# 2. Generate Interaction History
# -----------------------------------------

def generate_interactions(users, items, density=0.01, seed=42):

    np.random.seed(seed)

    # Generate random user-item pairs
    n_interactions = int(len(users) * len(items) * density)

    interactions = pd.DataFrame({
        "user_idx": np.random.randint(0, len(users), n_interactions),
        "item_idx": np.random.randint(0, len(items), n_interactions)
    })

    # Remove duplicate user-item pairs
    interactions = interactions.drop_duplicates()

    # Match interactions with user and item features
    interactions = interactions.merge(users, on="user_idx")
    interactions = interactions.merge(items, on="item_idx")

    # Calculate relevance using user-item feature similarity
    user_features = interactions[
        [f"user_attr_{i}" for i in range(20)]
    ].values

    item_features = interactions[
        [f"item_attr_{i}" for i in range(20)]
    ].values

    similarity = np.sum(user_features * item_features, axis=1)

    interactions["relevance"] = (similarity > 0).astype(int)

    return interactions


# Generate interaction history
history = generate_interactions(users, items)

print("\nInteraction history:", history.shape)
print("\nRelevance distribution:")
print(history["relevance"].value_counts())

print("\nInteraction preview:")
print(history[["user_idx", "item_idx", "price", "relevance"]].head())



# -----------------------------------------
# 3. Prepare Data for Machine Learning
# -----------------------------------------

# Identify numerical and categorical features
user_features = [f"user_attr_{i}" for i in range(20)]
item_features = [f"item_attr_{i}" for i in range(20)]

numeric_features = user_features + item_features + ["price"]
categorical_features = ["segment", "category"]


# Create user-item interaction features
interaction_features = []

for i in range(20):
    feature_name = f"interaction_{i}"

    history[feature_name] = (
        history[f"user_attr_{i}"] *
        history[f"item_attr_{i}"]
    )

    interaction_features.append(feature_name)

# Include interaction features in our predictors
numeric_features = (
    user_features +
    item_features +
    ["price"] +
    interaction_features
)

# Predictors and target
X = history[numeric_features + categorical_features]
y = history["relevance"]



# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y
)

# Preprocess numerical and categorical features
preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", StandardScaler(), numeric_features),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# Fit preprocessing on training data only
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print("\nTraining observations:", X_train_processed.shape[0])
print("Testing observations:", X_test_processed.shape[0])
print("Number of processed features:", X_train_processed.shape[1])


# -----------------------------------------
# 4. Model 1: K-Nearest Neighbors
# -----------------------------------------

knn_model = KNeighborsClassifier(n_neighbors=5)

# Train the model
knn_model.fit(X_train_processed, y_train)

# Predict purchase probabilities
knn_predictions = knn_model.predict(X_test_processed)
knn_probabilities = knn_model.predict_proba(X_test_processed)[:, 1]

# Evaluate predictions
print("\nKNN MODEL RESULTS")
print("-----------------")
print("Accuracy:", accuracy_score(y_test, knn_predictions))
print("Precision:", precision_score(y_test, knn_predictions))
print("Recall:", recall_score(y_test, knn_predictions))
print("F1 Score:", f1_score(y_test, knn_predictions))
print("ROC-AUC:", roc_auc_score(y_test, knn_probabilities))


# -----------------------------------------
# 5. Model 2: Logistic Regression
# -----------------------------------------

# L2 Regularization
logistic_l2 = LogisticRegression(
    penalty="l2",
    C=1.0,
    max_iter=1000,
    random_state=RANDOM_STATE
)

logistic_l2.fit(X_train_processed, y_train)

l2_predictions = logistic_l2.predict(X_test_processed)
l2_probabilities = logistic_l2.predict_proba(X_test_processed)[:, 1]


# L1 Regularization
logistic_l1 = LogisticRegression(
    penalty="l1",
    solver="liblinear",
    C=1.0,
    max_iter=1000,
    random_state=RANDOM_STATE
)

logistic_l1.fit(X_train_processed, y_train)

l1_predictions = logistic_l1.predict(X_test_processed)
l1_probabilities = logistic_l1.predict_proba(X_test_processed)[:, 1]


# Display results
print("\nLOGISTIC REGRESSION RESULTS")
print("---------------------------")

for name, predictions, probabilities in [
    ("L2 Regularization", l2_predictions, l2_probabilities),
    ("L1 Regularization", l1_predictions, l1_probabilities)
]:
    print(f"\n{name}")
    print("Accuracy:", accuracy_score(y_test, predictions))
    print("Precision:", precision_score(y_test, predictions))
    print("Recall:", recall_score(y_test, predictions))
    print("F1 Score:", f1_score(y_test, predictions))
    print("ROC-AUC:", roc_auc_score(y_test, probabilities))



# -----------------------------------------
# 6. Model 3: Random Forest
# -----------------------------------------

random_forest = RandomForestClassifier(
    n_estimators=100,
    max_depth=8,
    min_samples_leaf=5,
    random_state=RANDOM_STATE,
    class_weight="balanced"
)

# Train the model
random_forest.fit(X_train_processed, y_train)

# Predict
rf_predictions = random_forest.predict(X_test_processed)
rf_probabilities = random_forest.predict_proba(X_test_processed)[:, 1]

# Evaluate
print("\nRANDOM FOREST RESULTS")
print("---------------------")
print("Accuracy:", accuracy_score(y_test, rf_predictions))
print("Precision:", precision_score(y_test, rf_predictions))
print("Recall:", recall_score(y_test, rf_predictions))
print("F1 Score:", f1_score(y_test, rf_predictions))
print("ROC-AUC:", roc_auc_score(y_test, rf_probabilities))



# ==========================================
# STEP 8: RANK ITEMS BY EXPECTED REVENUE
# ==========================================

# Create every possible user-item combination
candidate_pairs = users.merge(items, how="cross")

# Remove items users have already interacted with
seen_items = history[["user_idx", "item_idx"]].drop_duplicates()

candidate_pairs = candidate_pairs.merge(
    seen_items,
    on=["user_idx", "item_idx"],
    how="left",
    indicator=True
)

candidate_pairs = candidate_pairs[
    candidate_pairs["_merge"] == "left_only"
].drop(columns=["_merge"])

# Create the same interaction features used during training
for i in range(20):
    candidate_pairs[f"interaction_{i}"] = (
        candidate_pairs[f"user_attr_{i}"] *
        candidate_pairs[f"item_attr_{i}"]
    )

# Prepare candidate features using our existing preprocessor
candidate_X = candidate_pairs[numeric_features + categorical_features]
candidate_processed = preprocessor.transform(candidate_X)


# ==========================================
# STEP 11: COMPARE EXPECTED REVENUE BY MODEL
# ==========================================

models = {
    "KNN": knn_model,
    "Logistic L2": logistic_l2,
    "Logistic L1": logistic_l1,
    "Random Forest": random_forest
}

revenue_results = []

for model_name, model in models.items():

    # Predict purchase probabilities
    probabilities = model.predict_proba(candidate_processed)[:, 1]

    # Calculate expected revenue
    expected_revenue = probabilities * candidate_pairs["price"].to_numpy()

    # Store predictions
    candidate_pairs[f"{model_name}_expected_revenue"] = expected_revenue

    # Find top 5 items per user
    recommendations = (
        candidate_pairs
        .assign(expected_revenue=expected_revenue)
        .sort_values(
            ["user_idx", "expected_revenue"],
            ascending=[True, False]
        )
        .groupby("user_idx")
        .head(TOP_K)
    )

    # Calculate average expected revenue
    average_revenue = recommendations["expected_revenue"].mean()

    revenue_results.append({
        "Model": model_name,
        "Average Expected Revenue": average_revenue,
        "Total Expected Revenue": recommendations["expected_revenue"].sum()
    })

# Display comparison
revenue_comparison = pd.DataFrame(revenue_results)

print("\nEXPECTED REVENUE COMPARISON")
print(revenue_comparison.round(2).to_string(index=False))



# Rebuild top-5 recommendations using Logistic L1
candidate_pairs["purchase_probability"] = (
    logistic_l1.predict_proba(candidate_processed)[:, 1]
)

candidate_pairs["expected_revenue"] = (
    candidate_pairs["purchase_probability"] *
    candidate_pairs["price"]
)

top_recommendations = (
    candidate_pairs
    .sort_values(
        ["user_idx", "expected_revenue"],
        ascending=[True, False]
    )
    .groupby("user_idx")
    .head(TOP_K)
)


# ==========================================
# STEP 9: EVALUATE TOP-5 RECOMMENDATIONS
# ==========================================

# Calculate synthetic ground-truth relevance
feature_products = np.column_stack([
    candidate_pairs[f"user_attr_{i}"].to_numpy() *
    candidate_pairs[f"item_attr_{i}"].to_numpy()
    for i in range(20)
])

candidate_pairs["true_relevance"] = (
    feature_products.sum(axis=1) > 0
).astype(int)

# Add relevance labels to our recommendations
top_recommendations = top_recommendations.merge(
    candidate_pairs[["user_idx", "item_idx", "true_relevance"]],
    on=["user_idx", "item_idx"],
    how="left"
)

# Calculate metrics for each user
precision_scores = []
hit_scores = []
mrr_scores = []
ndcg_scores = []

for user_id, group in top_recommendations.groupby("user_idx"):

    relevance = group.sort_values(
        "expected_revenue", ascending=False
    )["true_relevance"].to_numpy()

    # Precision@5
    precision_scores.append(relevance.mean())

    # Hit Rate
    hit_scores.append(int(relevance.sum() > 0))

    # Mean Reciprocal Rank
    relevant_positions = np.where(relevance == 1)[0]
    if len(relevant_positions) > 0:
        mrr_scores.append(1 / (relevant_positions[0] + 1))
    else:
        mrr_scores.append(0)

    
    # NDCG@5
    discounts = 1 / np.log2(np.arange(2, TOP_K + 2))
    dcg = np.sum(relevance[:TOP_K] * discounts)

    all_relevant = int(
        candidate_pairs[
            candidate_pairs["user_idx"] == user_id
        ]["true_relevance"].sum()
    )

    ideal_relevance = np.ones(min(all_relevant, TOP_K))
    idcg = np.sum(discounts[:len(ideal_relevance)])

    ndcg_scores.append(dcg / idcg if idcg > 0 else 0)


# Display evaluation results
print("\nTOP-5 RECOMMENDATION METRICS")
print("Precision@5:", round(np.mean(precision_scores), 4))
print("Hit Rate:", round(np.mean(hit_scores), 4))
print("MRR:", round(np.mean(mrr_scores), 4))
print("NDCG@5:", round(np.mean(ndcg_scores), 4))



