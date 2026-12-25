# 1. Import required libraries

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    classification_report
)


# 2. Load dataset using Pandas

df = pd.read_csv("data.csv")

print("\nDataset:")
print(df.head())

print("\nDataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDataset Information:")
print(df.info())


# 3. Data preprocessing

# Remove missing values if present
df = df.dropna()

# Encode species into numerical values
encoder = LabelEncoder()

df["species_encoded"] = encoder.fit_transform(df["species"])

print("\nSpecies Encoding:")
for i, name in enumerate(encoder.classes_):
    print(name, "=", i)


# 4. Exploratory Data Analysis (EDA)

# Pairplot
sns.pairplot(
    df,
    vars=[
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width"
    ],
    hue="species",
    diag_kind="hist"
)

plt.suptitle("Iris Dataset - Pairplot", y=1.02)
plt.show()


# 5. Separate features and target

X = df[
    [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width"
    ]
]

y = df["species_encoded"]


# 6. Split dataset into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 7. Feature scaling

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# 8. Train Logistic Regression model

lr_model = LogisticRegression(max_iter=1000)

lr_model.fit(X_train_scaled, y_train)

lr_predictions = lr_model.predict(X_test_scaled)


# 9. Train Decision Tree model

dt_model = DecisionTreeClassifier(
    max_depth=4,
    random_state=42
)

dt_model.fit(X_train, y_train)

dt_predictions = dt_model.predict(X_test)


# 10. Model evaluation

print("\n========== MODEL ACCURACY ==========")

lr_accuracy = accuracy_score(y_test, lr_predictions)
dt_accuracy = accuracy_score(y_test, dt_predictions)

print("\nLogistic Regression Accuracy:",
      round(lr_accuracy * 100, 2), "%")

print("\nDecision Tree Accuracy:",
      round(dt_accuracy * 100, 2), "%")


# Classification reports

print("\n========== LOGISTIC REGRESSION REPORT ==========")

print(classification_report(
    y_test,
    lr_predictions,
    target_names=encoder.classes_
))


print("\n========== DECISION TREE REPORT ==========")

print(classification_report(
    y_test,
    dt_predictions,
    target_names=encoder.classes_
))


# 11. Confusion Matrix Visualization

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

models = [
    (lr_predictions, "Logistic Regression"),
    (dt_predictions, "Decision Tree")
]

for ax, (predictions, title) in zip(axes, models):

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1, 2]
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=encoder.classes_,
        yticklabels=encoder.classes_,
        ax=ax
    )

    ax.set_title(title)
    ax.set_xlabel("Predicted Species")
    ax.set_ylabel("Actual Species")

plt.suptitle("Confusion Matrix Comparison")
plt.tight_layout()
plt.show()


# 12. Decision Boundary Visualization

# Select two features for 2D visualization

X_2d = df[["petal_length", "petal_width"]]
y_2d = df["species_encoded"]


# Split dataset

X_train_2d, X_test_2d, y_train_2d, y_test_2d = train_test_split(
    X_2d,
    y_2d,
    test_size=0.2,
    random_state=42,
    stratify=y_2d
)


# Scale features

scaler_2d = StandardScaler()

X_train_2d_scaled = scaler_2d.fit_transform(X_train_2d)


# Train models using two features

lr_2d = LogisticRegression(max_iter=1000)

dt_2d = DecisionTreeClassifier(
    max_depth=4,
    random_state=42
)

lr_2d.fit(X_train_2d_scaled, y_train_2d)

dt_2d.fit(X_train_2d_scaled, y_train_2d)


# Create mesh grid

x_min = X_train_2d_scaled[:, 0].min() - 1
x_max = X_train_2d_scaled[:, 0].max() + 1

y_min = X_train_2d_scaled[:, 1].min() - 1
y_max = X_train_2d_scaled[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.arange(x_min, x_max, 0.02),
    np.arange(y_min, y_max, 0.02)
)

grid = np.c_[xx.ravel(), yy.ravel()]


# Plot decision boundaries

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

models = [
    (lr_2d, "Logistic Regression Boundary"),
    (dt_2d, "Decision Tree Boundary")
]

for ax, (model, title) in zip(axes, models):

    Z = model.predict(grid)
    Z = Z.reshape(xx.shape)

    ax.contourf(
        xx,
        yy,
        Z,
        alpha=0.3,
        cmap="viridis"
    )

    scatter = ax.scatter(
        X_train_2d_scaled[:, 0],
        X_train_2d_scaled[:, 1],
        c=y_train_2d,
        cmap="viridis",
        edgecolors="black",
        s=35
    )

    ax.set_title(title)
    ax.set_xlabel("Petal Length (Scaled)")
    ax.set_ylabel("Petal Width (Scaled)")

plt.suptitle("Decision Boundary Comparison")
plt.tight_layout()
plt.show()


# 13. Final Model Comparison

print("\n========== FINAL MODEL COMPARISON ==========")

results = pd.DataFrame({
    "Model": ["Logistic Regression", "Decision Tree"],
    "Accuracy": [
        lr_accuracy * 100,
        dt_accuracy * 100
    ]
})

print(results.to_string(index=False))