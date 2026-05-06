# =========================
# STEP 1: IMPORT LIBRARIES
# =========================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, OneHotEncoder

# =========================
# STEP 2: LOAD DATASET
# =========================
# Download Titanic dataset from Kaggle and save as 'titanic.csv'
df = pd.read_csv("titanic.csv")

# =========================
# STEP 3: BASIC INFO
# =========================
print("Dataset Info:\n")
print(df.info())

print("\nStatistical Summary:\n")
print(df.describe())

# =========================
# STEP 4: HANDLE MISSING DATA
# =========================

# Fill Age with median
df['Age'].fillna(df['Age'].median(), inplace=True)

# Fill Embarked with most frequent value
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# Drop Cabin column (too many missing values)
df.drop(columns=['Cabin'], inplace=True)

# =========================
# STEP 5: ENCODING
# =========================

# Label Encoding (Sex column)
le = LabelEncoder()
df['Sex'] = le.fit_transform(df['Sex'])  # male=1, female=0

# One-Hot Encoding (Embarked column)
df = pd.get_dummies(df, columns=['Embarked'])

# =========================
# STEP 6: VISUALIZATION
# =========================

plt.figure(figsize=(8,5))
sns.histplot(df['Age'], bins=30, kde=True)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")
plt.show()

# =========================
# STEP 7: SAVE CLEANED DATA
# =========================
df.to_csv("cleaned_titanic.csv", index=False)

print("\n✅ Data cleaning completed and saved as 'cleaned_titanic.csv'")