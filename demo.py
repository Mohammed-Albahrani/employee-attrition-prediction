"""
Live demo - Predicting Employee Attrition
Run from the project folder:   python demo.py

It trains the SAME final model as the notebook (Logistic Regression, C=10,
threshold 0.36, same split with random_state=42) and predicts if an employee will leave.
"""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

THRESHOLD = 0.36     # decision threshold chosen in the notebook (section 8)

# 1. Load the data and make the same train/test split as the notebook
employees = pd.read_csv(os.path.join("data", "WA_Fn-UseC_-HR-Employee-Attrition.csv"))
train_set, test_set = train_test_split(employees, test_size=0.2,
                                       stratify=employees["Attrition"], random_state=42)


# Same feature engineering as the notebook (section 4.1)
def add_features(data):
    data = data.copy()
    data["IncomePerLevel"] = data["MonthlyIncome"] / data["JobLevel"]
    data["YearsPerCompany"] = data["TotalWorkingYears"] / (data["NumCompaniesWorked"] + 1)
    data["CompanyTimeRatio"] = data["YearsAtCompany"] / (data["TotalWorkingYears"] + 1)
    data["SatisfactionTotal"] = (data["EnvironmentSatisfaction"] + data["JobSatisfaction"]
                                 + data["RelationshipSatisfaction"] + data["WorkLifeBalance"])
    return data


drop_cols = ["EmployeeCount", "StandardHours", "Over18", "EmployeeNumber", "Attrition"]
cat_attribs = ["BusinessTravel", "Department", "EducationField", "Gender",
               "JobRole", "MaritalStatus", "OverTime"]

X_train = add_features(train_set).drop(drop_cols, axis=1)
y_train = (train_set["Attrition"] == "Yes").astype(int)
num_attribs = list(X_train.drop(cat_attribs, axis=1).columns)

# 2. Prepare the data and train the final model (same as the notebook)
full_pipeline = ColumnTransformer([
        ("num", StandardScaler(), num_attribs),
        ("cat", OneHotEncoder(), cat_attribs),
    ])
model = LogisticRegression(C=10, max_iter=1000, random_state=42)
model.fit(full_pipeline.fit_transform(X_train), y_train)


def predict(employee):
    # employee = a DataFrame with ONE row of employee data
    X = add_features(employee).drop([c for c in drop_cols if c in employee.columns], axis=1)
    proba = model.predict_proba(full_pipeline.transform(X))[0, 1]
    print("\n  Probability of leaving: {:.1%}".format(proba))
    if proba >= THRESHOLD:
        print("  PREDICTION: LIKELY TO LEAVE")
    else:
        print("  PREDICTION: LIKELY TO STAY")
    return proba


def show(employee):
    cols = ["Age", "MonthlyIncome", "JobLevel", "JobRole", "OverTime", "MaritalStatus", "YearsAtCompany"]
    print(employee[cols].T.to_string(header=False))


def ask_number(question, default):
    answer = input("  {} [{}]: ".format(question, default)).strip()
    return int(answer) if answer != "" else default


def ask_choice(question, options, default):
    print("  {}:".format(question))
    for i, option in enumerate(options, start=1):
        print("     {}. {}".format(i, option))
    answer = input("  Choose a number [{}]: ".format(options.index(default) + 1)).strip()
    return options[int(answer) - 1] if answer != "" else default


# Option 1: an employee from the test set (the model has never seen them)
def test_employee():
    i = int(input("\n  Test employee number (1-{}): ".format(len(test_set)))) - 1
    employee = test_set.iloc[[i]]
    show(employee)
    predict(employee)
    print("  REAL ANSWER:", "LEFT" if employee["Attrition"].iloc[0] == "Yes" else "STAYED")


# Option 2: a new employee. We ask the 6 most important questions; everything
# else gets a typical value (median for numbers, most common value for categories).
def new_employee():
    employee = dict(train_set.median(numeric_only=True).astype(int))
    for col in cat_attribs:
        employee[col] = train_set[col].mode()[0]
    # fixed example values for a young employee (not asked, to keep the demo short)
    employee.update({"BusinessTravel": "Travel_Rarely", "YearsAtCompany": 1, "TotalWorkingYears": 2,
                     "NumCompaniesWorked": 1, "JobSatisfaction": 2, "EnvironmentSatisfaction": 2,
                     "WorkLifeBalance": 3, "DistanceFromHome": 10})

    print("\n  Press Enter to keep the value in brackets.\n")
    employee["Age"] = ask_number("Age", 30)
    employee["MonthlyIncome"] = ask_number("Monthly income", 3000)
    employee["JobLevel"] = ask_number("Job level (1 = junior ... 5 = top)", 1)
    employee["JobRole"] = ask_choice("Job role", sorted(train_set["JobRole"].unique()), "Sales Representative")
    employee["OverTime"] = ask_choice("Works overtime?", ["Yes", "No"], "Yes")
    employee["MaritalStatus"] = ask_choice("Marital status", ["Single", "Married", "Divorced"], "Single")

    # the department must match the job role
    if employee["JobRole"] in ("Sales Executive", "Sales Representative"):
        employee["Department"] = "Sales"
    elif employee["JobRole"] == "Human Resources":
        employee["Department"] = "Human Resources"
    else:
        employee["Department"] = "Research & Development"
    predict(pd.DataFrame([employee]))


# Option 3: a failure case - the leaver with the LOWEST predicted probability
def failure_case():
    X_test = add_features(test_set).drop(drop_cols, axis=1)
    proba = model.predict_proba(full_pipeline.transform(X_test))[:, 1]
    left = (test_set["Attrition"] == "Yes").values
    missed = np.where(left & (proba < THRESHOLD))[0]
    i = missed[np.argmin(proba[missed])]
    employee = test_set.iloc[[i]]
    print("\n  FAILURE CASE: test employee number", i + 1)
    show(employee)
    predict(employee)
    print("  REAL ANSWER: LEFT")
    print("  This person looks like a typical 'stayer'. The data has no column for the real")
    print("  reason they left (for example retirement), so the model cannot see it.")
    print("  The model missed {} of the {} leavers in the test set.".format(len(missed), left.sum()))


print("EMPLOYEE ATTRITION PREDICTOR (Logistic Regression, threshold 0.36)")
while True:
    print("\n  1 - Employee from the test set")
    print("  2 - Enter a NEW employee")
    print("  3 - Show a failure case")
    print("  q - Quit")
    choice = input("  Your choice: ").strip().lower()
    if choice == "1":
        test_employee()
    elif choice == "2":
        new_employee()
    elif choice == "3":
        failure_case()
    elif choice == "q":
        break
