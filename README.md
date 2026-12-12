# Predicting Employee Attrition

**Introduction to Machine Learning – Final Project (Project 5)**

| Group member | Student ID |
|---|---|
| Bassam M Alkahtani | 202400959 |
| Ahmed M Bo Hulaigah | 202300962 |
| Mohammed H Albahrani | 202300795 |

We predict whether an employee will leave the company (**Attrition = Yes/No**) using the IBM HR Analytics
Employee Attrition dataset. We compare **Logistic Regression, Random Forest and Gradient Boosting**, tune them with
grid search and 5-fold cross-validation, and choose a decision threshold for the imbalanced classes.

**Final model:** Logistic Regression (C = 10), decision threshold 0.36.
**Test set results (294 unseen employees, 47 leavers):**

| Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|
| 0.857 | 0.564 | 0.468 | 0.512 | 0.812 |

---

## Repository structure

```
Employee_Attrition_Project/
├── README.md                              <- this file
├── requirements.txt                       <- Python packages needed (exact versions)
├── .devcontainer/devcontainer.json        <- setup for running online in GitHub Codespaces
├── .gitignore
├── Employee_Attrition_Project.ipynb       <- MAIN NOTEBOOK (all steps, explanations and results)
├── demo.py                                <- live demo (interactive prediction in the terminal)
├── data/
│   └── WA_Fn-UseC_-HR-Employee-Attrition.csv   <- the dataset
└── images/                                <- all figures (created by the notebook)
```

The project report and presentation slides are submitted separately.

## Run online in GitHub (no installation)

The easiest way: run everything in your browser with **GitHub Codespaces** (free for personal GitHub accounts, you only need to be signed in).

1. On this repository page, click the green **Code** button → **Codespaces** tab → **Create codespace on main**.
2. Wait 2–3 minutes. An online VS Code opens and installs Python and all packages automatically.
3. **Notebook:** open `Employee_Attrition_Project.ipynb` → click **Run All** (if asked for a kernel, choose **Python 3.12**). All results and figures appear in about 1–2 minutes.
4. **Live demo:** in the terminal at the bottom, type `python demo.py` and press Enter.
5. When you are done, stop the codespace (github.com/codespaces → **⋯** → **Stop codespace**) so it does not use your free hours.

## 1. Setup (run on your own computer)

You need **Python 3.11 or newer** (we used Python 3.14 with Scikit-Learn 1.8, pandas 3.0, NumPy 2.4, Matplotlib 3.10;
the exact versions are in `requirements.txt`).

Open a terminal in this folder and install the packages:

```
pip install -r requirements.txt
```

## 2. Dataset

The dataset is already included in `data/WA_Fn-UseC_-HR-Employee-Attrition.csv`.

If you need to download it again:
1. Go to https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset (a free Kaggle account is needed).
2. Download and unzip the archive.
3. Put `WA_Fn-UseC_-HR-Employee-Attrition.csv` into the `data/` folder.

The file has 1,470 rows (employees) and 35 columns. The target column is `Attrition`.

## 3. Reproduce all results (notebook)

```
jupyter notebook Employee_Attrition_Project.ipynb
```

Then choose **Kernel → Restart & Run All**. The whole notebook runs in about 1–2 minutes and
recreates every table and every figure in `images/`.

Or run it from the terminal without opening it:

```
jupyter nbconvert --to notebook --execute --inplace Employee_Attrition_Project.ipynb
```

All random steps use `random_state=42`, so you get exactly the same numbers as in the report and the slides.

**Notebook sections:** 1 problem definition · 2 get the data + test set · 3 exploration and visualization ·
4 data preparation and feature engineering · 5 model training · 6 hyperparameter tuning · 7 model comparison ·
8 final model and threshold · 9 test set evaluation · 10 feature interpretation · 11 error analysis (failure cases) ·
12 summary · 13 limitations · 14 conclusion.

## 4. Live demo

```
python demo.py
```

The demo trains the same final model (same split, features, settings and threshold as the notebook) and shows a menu:

| Option | What it does |
|---|---|
| `1` | Predict for an employee from the test set (type a number 1–294) and compare with the real answer |
| `2` | Enter a NEW employee (press Enter to keep the default value shown in brackets) |
| `3` | Show a failure case: a leaver the model missed |
| `q` | Quit |

Example: choose `2` and press Enter for every question → a 30-year-old Sales Representative with overtime gets
**80.2%** probability of leaving. Repeat, but answer `2` (No) for overtime → **36.5%**.

## 5. Methods used (and where they come from in our course)

| Step | Method | Course material |
|---|---|---|
| Test set | `train_test_split` with `stratify` | Chapter 2 |
| Exploration | histograms, correlations, attrition rates | Chapter 2 |
| Feature engineering | attribute combinations | Chapter 2 |
| Preprocessing | `StandardScaler`, `OneHotEncoder`, `ColumnTransformer` | Chapter 2 |
| Models | `LogisticRegression` | Chapter 4, Logistic Regression slides |
| | `RandomForestClassifier` | Chapters 2, 3, 6, 7 |
| | `GradientBoostingClassifier` | Chapter 7 |
| Evaluation | cross-validation, confusion matrix, precision, recall, F1, ROC AUC | Chapters 2, 3 |
| Tuning | `GridSearchCV` | Chapter 2 |
| Threshold | precision/recall trade-off, `precision_recall_curve` | Chapter 3 |
| Interpretation | weights / odds ratio, feature importances | Logistic Regression slides, Chapter 7 |

## References

- A. Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*, 2nd ed., O'Reilly, 2019.
- Course lecture slides and notebooks, Introduction to Machine Learning (Dr. Anwar M. Mirza).
- IBM HR Analytics Employee Attrition & Performance dataset, Kaggle.
- F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," JMLR 12, 2011.
