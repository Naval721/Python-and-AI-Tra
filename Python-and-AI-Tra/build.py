import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(t):
    cells.append(nbf.v4.new_markdown_cell(t))

def code(t):
    cells.append(nbf.v4.new_code_cell(t))

# ---------------- Title ----------------
md("""# Titanic Dataset — Exploratory Data Analysis (EDA)

**Author:** Your Name  
**Date:** 2026  

## Overview
Detailed EDA of the Kaggle Titanic dataset to uncover trends, patterns and insights
about passenger survival using gender, class, age, family size, fare and embarkation port.

## Dataset
- **Source:** Kaggle Titanic competition (`train.csv`)
- **Records:** 891 passengers
- **Target:** `Survived` (0 = No, 1 = Yes)""")

# ---------------- Imports + CSV ----------------
code("""import pandas as pd
import matplotlib.pyplot as plt

try:
    df = pd.read_csv("train.csv")
    print("Loaded local train.csv")
except FileNotFoundError:
    url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
    df = pd.read_csv(url)
    print("Loaded Titanic data from public mirror")

print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
df.head()""")

# ---------------- Simple plot ----------------
code("""survival_counts = df["Survived"].value_counts()

plt.figure(figsize=(6, 4))
survival_counts.plot(kind="bar", color=["indianred", "steelblue"])
plt.title("Titanic Survival Count")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Number of Passengers")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()""")

# ---------------- Missing values ----------------
md("## 1. Data overview and missing values")

code("""print("----- df.info() -----")
df.info()

print("\\n----- Missing values per column -----")
missing = df.isnull().sum().sort_values(ascending=False)
missing_pct = (missing / len(df) * 100).round(1)
missing_df = pd.DataFrame({"Missing": missing, "Percent": missing_pct})
print(missing_df)

print("\\n----- Descriptive statistics -----")
df.describe(include="all")""")

code("""plt.figure(figsize=(8, 4))
missing_df["Percent"].plot(kind="bar", color="coral")
plt.title("Percentage of Missing Values per Column")
plt.ylabel("Percent Missing (%)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()""")

md("""**Insight (missing values):**
- `Age` missing ~20%, `Cabin` missing ~77%, `Embarked` has 2 missing.
- Impute Age by class median; reduce Cabin to deck letter.""")

# ---------------- Gender ----------------
md("## 2. Survival by gender")

code("""gender_survival = df.groupby("Sex")["Survived"].mean()
print(gender_survival)

plt.figure(figsize=(6, 4))
gender_survival.plot(kind="bar", color=["steelblue", "salmon"])
plt.title("Survival Rate by Gender")
plt.ylabel("Survival Rate")
plt.xticks(rotation=0)
plt.ylim(0, 1)
plt.tight_layout()
plt.show()""")

md("**Insight:** Female ~74% survival vs male ~19% — gender is the strongest predictor.")

# ---------------- Class ----------------
md("## 3. Survival by passenger class")

code("""class_survival = df.groupby("Pclass")["Survived"].mean()
print(class_survival)

plt.figure(figsize=(6, 4))
class_survival.plot(kind="bar", color=["gold", "silver", "peru"])
plt.title("Survival Rate by Passenger Class")
plt.xlabel("Pclass (1 = 1st, 2 = 2nd, 3 = 3rd)")
plt.ylabel("Survival Rate")
plt.xticks(rotation=0)
plt.ylim(0, 1)
plt.tight_layout()
plt.show()""")

md("**Insight:** 1st ~63%, 2nd ~47%, 3rd ~24% — ~40pp advantage for 1st class.")

# ---------------- Gender x Class ----------------
md("## 4. Gender x Class interaction")

code("""cross = pd.crosstab(df["Pclass"], df["Sex"], values=df["Survived"], aggfunc="mean")
print(cross.round(3))

cross.plot(kind="bar", figsize=(8, 5), color=["steelblue", "salmon"])
plt.title("Survival Rate by Class and Gender")
plt.xlabel("Pclass")
plt.ylabel("Survival Rate")
plt.xticks(rotation=0)
plt.ylim(0, 1)
plt.tight_layout()
plt.show()""")

md("**Insight:** Gender gap holds in every class; 1st-class female highest, 3rd-class male lowest.")

# ---------------- Age ----------------
md("## 5. Age and survival")

code("""plt.figure(figsize=(8, 4))
df["Age"].plot(kind="hist", bins=30, edgecolor="black", color="teal")
plt.title("Age Distribution of Titanic Passengers")
plt.xlabel("Age")
plt.ylabel("Count")
plt.tight_layout()
plt.show()""")

code("""age_bins = [0, 12, 18, 30, 45, 60, 100]
age_labels = ["Child (0-12)", "Teen (13-18)", "Young Adult (19-30)",
              "Adult (31-45)", "Middle Age (46-60)", "Senior (60+)"]

df["AgeGroup"] = pd.cut(df["Age"], bins=age_bins, labels=age_labels)
age_survival = df.groupby("AgeGroup", observed=True)["Survived"].mean()
print(age_survival.round(3))

plt.figure(figsize=(8, 4))
age_survival.plot(kind="bar", color="mediumseagreen")
plt.title("Survival Rate by Age Group")
plt.ylabel("Survival Rate")
plt.xticks(rotation=45)
plt.ylim(0, 1)
plt.tight_layout()
plt.show()""")

md("**Insight:** Children under ~12 had higher survival; age effect weak for adults once gender/class controlled.")

# ---------------- Embarked ----------------
md("## 6. Embarkation port")

code("""embarked_survival = df.groupby("Embarked")["Survived"].mean()
print(embarked_survival.round(3))

plt.figure(figsize=(6, 4))
embarked_survival.plot(kind="bar", color="orchid")
plt.title("Survival Rate by Embarkation Port")
plt.xlabel("Embarked (C, Q, S)")
plt.ylabel("Survival Rate")
plt.xticks(rotation=0)
plt.ylim(0, 1)
plt.tight_layout()
plt.show()

print(pd.crosstab(df["Embarked"], df["Pclass"], normalize="index").round(3))""")

md("**Insight:** Cherbourg higher survival — confounded by class composition.")

# ---------------- Fare / Family / Deck ----------------
md("## 7. Fare, family size and cabin deck")

code("""plt.figure(figsize=(8, 4))
df["Fare"].plot(kind="hist", bins=40, edgecolor="black", color="goldenrod")
plt.title("Fare Distribution")
plt.xlabel("Fare")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

df["FareBand"] = pd.qcut(df["Fare"], q=4, labels=["Q1 (low)", "Q2", "Q3", "Q4 (high)"])
fare_survival = df.groupby("FareBand", observed=True)["Survived"].mean()
print(fare_survival.round(3))

plt.figure(figsize=(6, 4))
fare_survival.plot(kind="bar", color="goldenrod")
plt.title("Survival Rate by Fare Quartile")
plt.ylabel("Survival Rate")
plt.xticks(rotation=0)
plt.ylim(0, 1)
plt.tight_layout()
plt.show()""")

code("""df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

plt.figure(figsize=(8, 4))
df["FamilySize"].value_counts().sort_index().plot(kind="bar", color="slateblue")
plt.title("Family Size Distribution")
plt.xlabel("Family Size")
plt.ylabel("Count")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

family_survival = df.groupby("FamilySize")["Survived"].mean()
print(family_survival.round(3))

plt.figure(figsize=(8, 4))
family_survival.plot(kind="bar", color="slateblue")
plt.title("Survival Rate by Family Size")
plt.xlabel("Family Size")
plt.ylabel("Survival Rate")
plt.xticks(rotation=0)
plt.ylim(0, 1)
plt.tight_layout()
plt.show()""")

code("""df["Deck"] = df["Cabin"].astype(str).str[0].replace("n", "Unknown")

deck_survival = df.groupby("Deck")["Survived"].mean().sort_values(ascending=False)
print(deck_survival.round(3))

plt.figure(figsize=(8, 4))
deck_survival.plot(kind="bar", color="darksalmon")
plt.title("Survival Rate by Cabin Deck")
plt.ylabel("Survival Rate")
plt.xticks(rotation=0)
plt.ylim(0, 1)
plt.tight_layout()
plt.show()""")

# ---------------- Correlation ----------------
md("## 8. Correlation matrix")

code("""numeric_cols = ["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare", "FamilySize"]
corr = df[numeric_cols].corr()

plt.figure(figsize=(8, 6))
plt.imshow(corr, cmap="coolwarm", aspect="auto", vmin=-1, vmax=1)
plt.colorbar(label="Correlation")
plt.xticks(range(len(corr)), corr.columns, rotation=45)
plt.yticks(range(len(corr)), corr.columns)
plt.title("Correlation Matrix (Numeric Features)")
plt.tight_layout()
plt.show()

print(corr.round(2))""")

# ---------------- Summary ----------------
md("""## 9. Key EDA Insights

1. **Gender is the dominant factor** — female ~74% vs male ~19% survival.
2. **Class matters strongly** — 1st ~63% vs 3rd ~24%.
3. **Gender and class interact** — 1st-class females highest; 3rd-class males lowest.
4. **Children had a survival advantage**.
5. **Embarkation port is confounded by class**.
6. **High-fare passengers survived more often**.
7. **Small families (2-4) survived more often** than solo travellers or very large families.
8. **Known cabin decks (A-D) survived more often** than unknown-cabin passengers.
9. **Missing data** in `Age` (~20%) and `Cabin` (~77%) — impute Age by class median.

## Next steps
- Feature engineering (title, deck, family bins).
- Classification models (logistic regression, random forest).
- Evaluate with accuracy, precision/recall and ROC-AUC.""")

# ---------------- Save cleaned ----------------
code("""clean = df.copy()
clean["Age"] = clean.groupby("Pclass")["Age"].transform(lambda s: s.fillna(s.median()))
clean["Embarked"] = clean["Embarked"].fillna(clean["Embarked"].mode()[0])

clean.to_csv("titanic_cleaned.csv", index=False)
print("Saved titanic_cleaned.csv with shape:", clean.shape)""")

# ---------------- Write notebook ----------------
nb["cells"] = cells
with open("titanic_eda.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("Wrote titanic_eda.ipynb")

# ---------------- Write README ----------------
readme = """# Python and AI Tra

Practice notebooks for Python, data analysis, and AI.

## Notebooks
- `titanic_eda.ipynb` - Exploratory Data Analysis of the Kaggle Titanic dataset.
"""
with open("README.md", "w", encoding="utf-8") as f:
    f.write(readme)
print("Wrote README.md")