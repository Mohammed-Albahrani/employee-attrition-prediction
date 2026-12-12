"""
Live demo - Predicting Employee Attrition
Run from the project folder:   python demo.py

The demo trains the SAME final model as the notebook
(Logistic Regression, C=10, threshold 0.36, same train/test split with random_state=42)
and then predicts whether an employee will leave the company.
"""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

THRESHOLD = 0.36     # decision threshold chosen in the notebook (section 8)

# ------------------------------------------------------------------
# 1. Load the data and make the same train/test split as the notebook
# ------------------------------------------------------------------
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
X_train = add_features(train_set).drop(drop_cols, axis=1)
y_train = (train_set["Attrition"] == "Yes").astype(int)

cat_attribs = ["BusinessTravel", "Department", "EducationField", "Gender",
               "JobRole", "MaritalStatus", "OverTime"]
num_attribs = list(X_train.drop(cat_attribs, axis=1).columns)

# ------------------------------------------------------------------
# 2. Prepare the data and train the final model (same as the notebook)
# ------------------------------------------------------------------
full_pipeline = ColumnTransformer([
        ("num", StandardScaler(), num_attribs),
        ("cat", OneHotEncoder(), cat_attribs),
    ])
X_train_prepared = full_pipeline.fit_transform(X_train)

model = LogisticRegression(C=10, max_iter=1000, random_state=42)
model.fit(X_train_prepared, y_train)

# Predictions for the whole test set (used for options 1 and 3)
X_test = add_features(test_set).drop(drop_cols, axis=1)
test_proba = model.predict_proba(full_pipeline.transform(X_test))[:, 1]
test_pred = np.where(test_proba >= THRESHOLD, "Yes", "No")


def predict_and_explain(employee):
    """employee: a DataFrame with ONE row of raw employee data."""
    X = add_features(employee).drop([c for c in drop_cols if c in employee.columns], axis=1)
    x_prepared = full_pipeline.transform(X)
    proba = model.predict_proba(x_prepared)[0, 1]

    print()
    print("  Probability of leaving: {:.1%}".format(proba))
    if proba >= THRESHOLD:
        print("  PREDICTION: LIKELY TO LEAVE  (probability >= {:.0%})".format(THRESHOLD))
    else:
        print("  PREDICTION: LIKELY TO STAY   (probability < {:.0%})".format(THRESHOLD))
    return proba


def show_employee(employee):
    cols = ["Age", "MonthlyIncome", "JobLevel", "JobRole", "OverTime", "MaritalStatus",
            "BusinessTravel", "YearsAtCompany", "TotalWorkingYears", "JobSatisfaction"]
    print(employee[cols].T.to_string(header=False))


def ask_number(question, default):
    answer = input("  {} [{}]: ".format(question, default)).strip()
    return int(answer) if answer != "" else int(default)


def ask_choice(question, options, default):
    print("  {}:".format(question))
    for i, option in enumerate(options, start=1):
        print("     {}. {}".format(i, option))
    answer = input("  Choose a number [{}]: ".format(options.index(default) + 1)).strip()
    return options[int(answer) - 1] if answer != "" else default


# ------------------------------------------------------------------
# Option 1: an employee from the test set (the model has never seen them)
# ------------------------------------------------------------------
def option_test_employee():
    answer = input("\n  Test employee number (1-{}): ".format(len(test_set))).strip()
    i = int(answer) - 1
    employee = test_set.iloc[[i]]
    print()
    show_employee(employee)
    predict_and_explain(employee)
    print("  REAL ANSWER: this employee {}.".format(
          "LEFT the company" if employee["Attrition"].iloc[0] == "Yes" else "STAYED"))


# ------------------------------------------------------------------
# Option 2: type in a new employee. Fields we do not ask about get a
# "typical" value (median for numbers, most common value for categories).
# ------------------------------------------------------------------
def option_new_employee():
    employee = {}
    for col in train_set.columns:
        if train_set[col].dtype == object or str(train_set[col].dtype) in ("str", "string"):
            employee[col] = train_set[col].mode()[0]
        else:
            employee[col] = int(train_set[col].median())

    print("\n  Enter the employee details (press Enter to keep the value in brackets).\n")
    employee["Age"] = ask_number("Age", 30)
    employee["MonthlyIncome"] = ask_number("Monthly income", 3000)
    employee["JobLevel"] = ask_number("Job level (1 = junior ... 5 = top)", 1)
    roles = sorted(train_set["JobRole"].unique())
    employee["JobRole"] = ask_choice("Job role", roles, "Sales Representative")
    employee["OverTime"] = ask_choice("Works overtime?", ["Yes", "No"], "Yes")
    employee["MaritalStatus"] = ask_choice("Marital status", ["Single", "Married", "Divorced"], "Single")
    employee["BusinessTravel"] = ask_choice("Business travel",
                                            ["Non-Travel", "Travel_Rarely", "Travel_Frequently"],
                                            "Travel_Rarely")
    employee["YearsAtCompany"] = ask_number("Years at this company", 1)
    employee["TotalWorkingYears"] = ask_number("Total working years", 2)
    employee["NumCompaniesWorked"] = ask_number("Number of previous companies", 1)
    employee["JobSatisfaction"] = ask_number("Job satisfaction (1 = low ... 4 = very high)", 2)
    employee["EnvironmentSatisfaction"] = ask_number("Environment satisfaction (1-4)", 2)
    employee["WorkLifeBalance"] = ask_number("Work-life balance (1 = bad ... 4 = best)", 3)
    employee["DistanceFromHome"] = ask_number("Distance from home (km)", 10)

    # Department must match the job role (Sales roles -> Sales, HR -> Human Resources)
    if employee["JobRole"] in ("Sales Executive", "Sales Representative"):
        employee["Department"] = "Sales"
    elif employee["JobRole"] == "Human Resources":
        employee["Department"] = "Human Resources"
    else:
        employee["Department"] = "Research & Development"

    predict_and_explain(pd.DataFrame([employee]))


# ------------------------------------------------------------------
# Option 3: a failure case (an employee who LEFT but the model said STAY)
# ------------------------------------------------------------------
def option_failure_case():
    left = (test_set["Attrition"] == "Yes").values
    missed = np.where(left & (test_pred == "No"))[0]
    i = missed[np.argmin(test_proba[missed])]      # the most "confident" mistake
    employee = test_set.iloc[[i]]
    print("\n  FAILURE CASE: test employee number {}".format(i + 1))
    show_employee(employee)
    predict_and_explain(employee)
    print("  REAL ANSWER: this employee LEFT the company.")
    print("  Why the model fails: this person looks like a typical 'stayer' (long time at the")
    print("  company, good income, no overtime, satisfied). The data has no column for the real")
    print("  reason they left (for example retirement or a personal reason), so the model cannot see it.")
    print("  In total the model missed {} of the {} leavers in the test set.".format(len(missed), left.sum()))


print("=" * 66)
print(" EMPLOYEE ATTRITION PREDICTOR  (Logistic Regression, threshold 0.36)")
print(" Trained on {} employees. Test set: {} employees the model never saw.".format(
      len(train_set), len(test_set)))
print("=" * 66)

while True:
    print("\n  1 - Predict for an employee from the test set")
    print("  2 - Enter a NEW employee")
    print("  3 - Show a failure case (a leaver the model missed)")
    print("  q - Quit")
    choice = input("  Your choice: ").strip().lower()
    if choice == "1":
        option_test_employee()
    elif choice == "2":
        option_new_employee()
    elif choice == "3":
        option_failure_case()
    elif choice == "q":
        print("  Goodbye!")
        break
    else:
        print("  Please type 1, 2, 3 or q.")
