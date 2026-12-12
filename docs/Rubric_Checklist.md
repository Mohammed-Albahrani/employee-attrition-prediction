# Rubric Checklist – Predicting Employee Attrition

Status: ✅ done · ⚠️ group must complete/check

## Project instructions (Intro to ML Projects PDF)

| Requirement | Status | Where |
|---|---|---|
| One project from the list (Project 5, Employee Attrition) | ✅ | All files |
| Send member names/IDs + project number to instructor on Blackboard | ⚠️ | Group (if not done yet) |
| Dataset from the provided link | ✅ | `data/`, README §2 |
| Data exploration, visualization | ✅ | Notebook §2–3 |
| Feature engineering | ✅ | Notebook §4.1 (4 new features) |
| Model training, evaluation | ✅ | Notebook §5, §7, §9 |
| Hyperparameter tuning | ✅ | Notebook §6 (GridSearchCV) + §8 (threshold) |
| Listed algorithms: Logistic Regression, Random Forest, Gradient Boosting | ✅ | Notebook §5–6 |
| Clear explanations, visualizations and results in the notebook | ✅ | Markdown in every section, 12 figures |
| Upload completed notebook to the dropbox | ⚠️ | Group |
| PowerPoint slides submitted | ⚠️ | `presentation/` – group uploads before the session |

## Deliverable 1 – Presentation & Demo (40%)

| Criterion | Status | Where |
|---|---|---|
| 10–15 min incl. demo | ✅ | 16 slides, planned ~12–13 min (scripts doc §1) — ⚠️ practise with timer |
| Every member presents | ✅ | Speaker split: scripts doc §1 and slide notes |
| Suggested structure: problem, related work, method/pipeline, dataset, results incl. failures, demo, conclusion | ✅ | Slides 2, 3, 6–8, 4–5, 10–13, 14, 15 |
| 1. Content & technical depth: design choices justified, metrics, failure cases | ✅ | Slides 6, 9, 10, 11, 13 |
| 2. Live demo on new inputs + limitation shown | ✅ | `demo.py` options 2 (new input) and 3 (failure case); slide 14 |
| 3. Q&A – every member understands everything | ⚠️ | Scripts doc §2, §5–9 (≈40 Q&As) — each member must study |
| 4. Organization & time, smooth transitions | ✅ | Transitions written in scripts doc §3 |
| 5. Slide design: clean, visuals, tables, minimal text | ✅ | White background, charts, tables, diagrams |
| 6. Delivery & teamwork, balanced time | ✅/⚠️ | Balanced split proposed; practise |
| Submit slides (PDF or PPTX) before session | ⚠️ | `presentation/*.pptx` and `*.pdf` |

## Deliverable 2 – Report (35%) — single PDF/Word file

| Criterion | Status | Where (report) |
|---|---|---|
| 1. Title & abstract (one paragraph: problem, approach, results, conclusion) | ✅ | Title page, Abstract |
| 2. Introduction: context, motivation, precise problem statement, related work with critical analysis | ✅ | §1.1–1.3 (related work based on course materials) |
| 3. Theory & methodology with math + rationale + diagram | ✅ | §2 (sigmoid, log loss, Gini, boosting update, metrics formulas), Fig. 1 pipeline |
| 4. Dataset in detail, implementation justified, metrics defined | ✅ | §3, Tables 1–4, §2.5 |
| 5. Results: metrics, confusion matrix, curves, success/failure examples, analysis of *why* | ✅ | §4, Tables 5–9, Figs 5–9 |
| 6. Conclusion & specific future work | ✅ | §6 |
| 7. References & formatting | ✅/⚠️ | References [1]–[4]; the rubric asks for journal/conference sources — only the scikit-learn paper is one. Add more yourselves if wanted |
| GitHub link in the report | ✅ | Title page: https://github.com/Mohammed-Albahrani/employee-attrition-prediction |
| "Contributions of Team Members" section | ⚠️ | §7 — placeholders, group must fill in real responsibilities |

## Deliverable 3 – Code & Repository (25%)

| Criterion | Status | Where |
|---|---|---|
| README: title, setup, dataset download, steps to reproduce | ✅ | `README.md` |
| Code runs without errors | ✅ | Notebook executed top to bottom (44 code cells, 0 errors); `demo.py` tested on all options |
| Well commented, easy to follow | ✅ | Comments + markdown explanation for every section |
| Originality & contribution | ✅ | Own analysis, 4 engineered features, overfitting check, threshold selection, interpretation, failure analysis, interactive demo |
| Public GitHub repo (preferred) or zip | ✅/⚠️ | Public repo created; ⚠️ add Ahmed and Bassam as collaborators so each member commits (commit history is used to judge contribution) |

## Consistency (slides = demo = report = code)

All numbers come from the executed notebook: test accuracy 0.857, precision 0.564, recall 0.468, F1 0.512,
ROC AUC 0.812, threshold 0.36, C = 10, confusion matrix TN 230 / FP 17 / FN 25 / TP 22. `demo.py` reproduces the
same model (verified: same 22 TP and 17 FP on the test set).

## Course-material support for every technique

| Technique | Source |
|---|---|
| Stratified split, exploration, correlations, attribute combinations, ColumnTransformer, StandardScaler, OneHotEncoder, GridSearchCV, cross-validation | Chapter 2 slides (Parts I & II) |
| Confusion matrix, precision, recall, F1, precision/recall trade-off & thresholds, ROC/AUC, cross_val_predict, dumb baseline | Chapter 3 slides |
| Logistic Regression, sigmoid, log loss, regularization (C), weights as log-odds / odds ratio, multicollinearity assumption | Logistic Regression slides, Chapter 4 slides & notebook |
| Decision Trees, Gini impurity, overfitting & max_depth / min_samples_leaf | Chapter 6 slides, Decision Trees reading notes |
| Random Forest, bagging, feature importance, Gradient Boosting, learning rate | Chapter 7 slides & notebook, Ensemble Learning reading notes |
| Overfitting/underfitting, batch learning, ethics & bias | Chapter 1 slides |
| `classification_report` | Decision Trees reading notes |
