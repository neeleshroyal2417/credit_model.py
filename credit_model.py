import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, accuracy_score

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
data = {
    "income": [50000, 60000, 25000, 40000, 80000, 30000, 70000, 20000, 90000, 35000],
    "debts": [10000, 5000, 15000, 12000, 2000, 18000, 4000, 16000, 1000, 14000],
    "payment_history": [1, 1, 0, 1, 1, 0, 1, 0, 1, 0],
    "age": [25, 35, 22, 40, 45, 30, 50, 28, 38, 26],
    "creditworthy": [1, 1, 0, 1, 1, 0, 1, 0, 1, 0]
}

df = pd.DataFrame(data)

print("\nDataset:\n", df)
X = df.drop("creditworthy", axis=1)
y = df["creditworthy"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
lr = LogisticRegression()
dt = DecisionTreeClassifier()
rf = RandomForestClassifier()

lr.fit(X_train, y_train)
dt.fit(X_train, y_train)
rf.fit(X_train, y_train)
lr_pred = lr.predict(X_test)
dt_pred = dt.predict(X_test)
rf_pred = rf.predict(X_test)
def evaluate_model(name, y_test, y_pred, model, X_test):
    print(f"\n{name} Results")
    print("-" * 30)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))
    print("ROC-AUC:", roc_auc_score(y_test, model.predict_proba(X_test)[:,1]))

evaluate_model("Logistic Regression", y_test, lr_pred, lr, X_test)
evaluate_model("Decision Tree", y_test, dt_pred, dt, X_test)
evaluate_model("Random Forest", y_test, rf_pred, rf, X_test)
print("\n--- Check Your Credit Score ---")

income = float(input("Enter your income: "))
debts = float(input("Enter your debts: "))
payment_history = int(input("Payment history (1 = good, 0 = bad): "))
age = int(input("Enter your age: "))

user_data = np.array([[income, debts, payment_history, age]])
user_data = scaler.transform(user_data)

prediction = rf.predict(user_data)

if prediction[0] == 1:
    print("✅ You are CREDITWORTHY")
else:
    print("❌ You are NOT CREDITWORTHY")