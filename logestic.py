import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

# Load the data
train = pd.read_csv('blood-train.csv')

# Prepare the data
X_train = train.iloc[:, 1:5].copy()  # Create a copy of the DataFrame
Y_train = train.iloc[:, -1]

# Feature engineering
X_train["Donating for"] = (X_train["Months since First Donation"] - X_train["Months since Last Donation"])
X_train.drop(['Total Volume Donated (c.c.)'], axis=1, inplace=True)

# Standardize the data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Number of iterations
iterations = 15

# Initialize accuracy scores for SVM
svm_accuracy_scores = []

# Build and train the SVM model
svm_model = SVC()

for _ in range(iterations):
    # Split the data into train and test sets for each iteration
    xtrain, xtest, ytrain, ytest = train_test_split(X_train_scaled, Y_train, test_size=0.2)

    # Fit the SVM model
    svm_model.fit(xtrain, ytrain)

    # Predict on the test data
    pred = svm_model.predict(xtest)

    # Calculate accuracy and store in the list
    acc = accuracy_score(pred, ytest)
    svm_accuracy_scores.append(acc)

# Compare SVM accuracy with Logistic Regression
log_reg_accuracy_scores = []
log_reg_model = LogisticRegression()

for _ in range(iterations):
    xtrain, xtest, ytrain, ytest = train_test_split(X_train_scaled, Y_train, test_size=0.2)
    log_reg_model.fit(xtrain, ytrain)
    pred = log_reg_model.predict(xtest)
    acc = accuracy_score(pred, ytest)
    log_reg_accuracy_scores.append(acc)

# Compare SVM accuracy with Decision Tree
decision_tree_accuracy_scores = []
decision_tree_model = DecisionTreeClassifier()

for _ in range(iterations):
    xtrain, xtest, ytrain, ytest = train_test_split(X_train_scaled, Y_train, test_size=0.2)
    decision_tree_model.fit(xtrain, ytrain)
    pred = decision_tree_model.predict(xtest)
    acc = accuracy_score(pred, ytest)
    decision_tree_accuracy_scores.append(acc)

# Compare SVM accuracy with K-NN
knn_accuracy_scores = []
knn_model = KNeighborsClassifier()

for _ in range(iterations):
    xtrain, xtest, ytrain, ytest = train_test_split(X_train_scaled, Y_train, test_size=0.2)
    knn_model.fit(xtrain, ytrain)
    pred = knn_model.predict(xtest)
    acc = accuracy_score(pred, ytest)
    knn_accuracy_scores.append(acc)

# Compare SVM accuracy with Random Forest
random_forest_accuracy_scores = []
random_forest_model = RandomForestClassifier(n_estimators=10)

for _ in range(iterations):
    xtrain, xtest, ytrain, ytest = train_test_split(X_train_scaled, Y_train, test_size=0.2)
    random_forest_model.fit(xtrain, ytrain)
    pred = random_forest_model.predict(xtest)
    acc = accuracy_score(pred, ytest)
    random_forest_accuracy_scores.append(acc)

# Plot comparison between SVM and Logistic Regression
plt.figure(figsize=(8, 6))
plt.plot(range(1, iterations + 1), svm_accuracy_scores, label='SVM', marker='o')
plt.plot(range(1, iterations + 1), log_reg_accuracy_scores, label='Logistic Regression', marker='o')
plt.title('Accuracy Comparison: SVM vs Logistic Regression')
plt.xlabel('Iteration')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.show()

# Plot comparison between SVM and Decision Tree
plt.figure(figsize=(8, 6))
plt.plot(range(1, iterations + 1), svm_accuracy_scores, label='SVM', marker='o')
plt.plot(range(1, iterations + 1), decision_tree_accuracy_scores, label='Decision Tree', marker='o')
plt.title('Accuracy Comparison: SVM vs Decision Tree')
plt.xlabel('Iteration')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.show()

# Plot comparison between SVM and K-NN
plt.figure(figsize=(8, 6))
plt.plot(range(1, iterations + 1), svm_accuracy_scores, label='SVM', marker='o')
plt.plot(range(1, iterations + 1), knn_accuracy_scores, label='K-NN', marker='o')
plt.title('Accuracy Comparison: SVM vs K-NN')
plt.xlabel('Iteration')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.show()

# Plot comparison between SVM and Random Forest
plt.figure(figsize=(8, 6))
plt.plot(range(1, iterations + 1), svm_accuracy_scores, label='SVM', marker='o')
plt.plot(range(1, iterations + 1), random_forest_accuracy_scores, label='Random Forest', marker='o')
plt.title('Accuracy Comparison: SVM vs Random Forest')
plt.xlabel('Iteration')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.show()
# Print accuracy values for each model
print("SVM Accuracy Scores:")
for i, acc in enumerate(svm_accuracy_scores, start=1):
    print(f"Iteration {i}: {acc:.4f}")
print("\n")

print("Logistic Regression Accuracy Scores:")
for i, acc in enumerate(log_reg_accuracy_scores, start=1):
    print(f"Iteration {i}: {acc:.4f}")
print("\n")

print("Decision Tree Accuracy Scores:")
for i, acc in enumerate(decision_tree_accuracy_scores, start=1):
    print(f"Iteration {i}: {acc:.4f}")
print("\n")

print("K-NN Accuracy Scores:")
for i, acc in enumerate(knn_accuracy_scores, start=1):
    print(f"Iteration {i}: {acc:.4f}")
print("\n")

print("Random Forest Accuracy Scores:")
for i, acc in enumerate(random_forest_accuracy_scores, start=1):
    print(f"Iteration {i}: {acc:.4f}")
print("\n")
