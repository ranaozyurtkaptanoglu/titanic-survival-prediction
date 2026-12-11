# Titanic Survival Prediction — CRISP-DM & 8-Model Comparison

Predicting which passengers survived the Titanic disaster with classical machine learning, following the CRISP-DM methodology.

**Kaggle notebook:** [Titanic Survival — CRISP-DM & 8-Model Comparison](https://www.kaggle.com/code/ranazyurt/titanic-survival-prediction-crisp-dm-8-model-c)
**Competition:** [Titanic - Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic)  
**Kaggle public score:** 0.76794

---

## Business Problem

On 15 April 1912 the RMS Titanic sank and more than 1,500 people died. Lifeboats were limited, so survival depended on factors such as sex, age and ticket class. The goal is to **predict whether a passenger survived (1) or not (0)** from passenger information — a binary classification problem.

## Dataset

| File | Rows | Description |
|---|---|---|
| `ttrain.csv` | 891 | Passengers with the `Survived` label |
| `ttest.csv` | 418 | Passengers without the label (to be predicted) |

Features: ticket class (`Pclass`), sex, age, number of siblings/spouses (`SibSp`), number of parents/children (`Parch`), fare and port of embarkation.

## Approach

1. **Combine** train and test data so that all cleaning steps are applied identically.
2. **Exploratory Data Analysis:** survival rates by sex, class, port and age.
3. **Data preparation:** drop identifier and mostly empty columns (`PassengerId`, `Name`, `Ticket`, `Cabin`), fill missing `Age`/`Fare` with the median and `Embarked` with the mode, encode `Sex` (0/1) and `Embarked` (dummy variables).
4. **Full / empty split:** labelled rows for training, unlabelled rows for prediction.
5. **Model comparison:** eight classifiers trained and evaluated in one step with an `algo_test` function (80/20 split).
6. **Evaluation:** confusion matrix and feature importance.
7. **Submission:** the best model retrained on all 891 passengers; predictions saved as `submission.csv`.

## Key Findings

- **Sex** was the strongest factor: 74% of women survived versus 19% of men.
- **Ticket class** mattered: survival was 63% in 1st class, 47% in 2nd and 24% in 3rd.
- Gradient Boosting feature importance: sex (46%), fare, ticket class and age.

## Results

| Model | Validation Accuracy |
|---|---|
| **Logistic Regression** | **0.810** |
| Gradient Boosting | 0.804 |
| AdaBoost | 0.799 |
| Random Forest | 0.799 |
| Decision Tree | 0.788 |
| Bernoulli Naive Bayes | 0.782 |
| Multinomial Naive Bayes | 0.726 |
| K-Nearest Neighbors | 0.698 |
| *Baseline (always "died")* | *0.616* |

Logistic Regression was selected and used for the Kaggle submission.

**Kaggle public score: 0.76794** (accuracy on the hidden test passengers)

## Repository Structure

```
├── Hack_Day_Titanic.ipynb   # Full analysis (English & Turkish explanations)
├── ttrain.csv               # Training data
├── ttest.csv                # Test data
├── submission.csv           # Kaggle submission file
└── README.md
```

## How to Run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
jupyter notebook Hack_Day_Titanic.ipynb
```

## Possible Improvements

- Extract passenger titles (Mr, Mrs, Miss, Master) from names
- Create a family-size feature (`SibSp + Parch + 1`)
- Scale features for distance-based models such as KNN
- Tune hyperparameters of the ensemble models

## Tools

Python · pandas · NumPy · Matplotlib · seaborn · scikit-learn

---

**Author:** Rana Özyurt Kaptanoğlu
