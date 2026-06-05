# Step 0: Libraries import
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif

# Step 1: Dataset banao - CoreTech Innovation clients
data = {
    'Client_ID': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Age': [25, 30, np.nan, 35, 28, 30, 42, 31, np.nan, 29],
    'City': ['Karachi', 'Lahore', 'Karachi', 'Islamabad', 'Lahore', 'Karachi', 'Islamabad', 'Lahore', 'Karachi', 'Lahore'],
    'Gender': ['Male', 'Female', 'Male', 'Female', 'Male', 'Male', 'Female', 'Female', 'Male', 'Female'],
    'Monthly_Spend': [5000, 8000, 4500, 12000, 7000, 5000, 15000, 9000, 4800, 7500],
    'Subscription_Type': ['Basic', 'Premium', 'Basic', 'Premium', 'Basic', 'Basic', 'Premium', 'Premium', 'Basic', 'Premium'],
    'Churn': [0, 0, 1, 0, 0, 1, 0, 0, 1, 0]
}
df = pd.DataFrame(data)

print("========== BEFORE CLEANING ==========")
print(df.info())
print("\nStatistical Summary:")
print(df.describe())
print("\n" + "="*50 + "\n")

# Step 2: Handle Missing Values + Remove Duplicates
df = df.drop_duplicates()  # duplicate rows hatao
df['Age'] = df['Age'].fillna(df['Age'].mean())  # Age ka mean se fill

# Step 3: Encode Categorical Columns
# LabelEncoder: sirf 2 categories wale - Gender
le = LabelEncoder()
df['Gender'] = le.fit_transform(df['Gender'])  # Male=1, Female=0

# OneHotEncoder: 3+ categories wale - City, Subscription_Type
df = pd.get_dummies(df, columns=['City', 'Subscription_Type'], drop_first=True)

# Step 4: Normalize/Standardize Numerical Columns
scaler = StandardScaler()
df[['Age', 'Monthly_Spend']] = scaler.fit_transform(df[['Age', 'Monthly_Spend']])

# Step 5: Feature Selection
X = df.drop(['Client_ID', 'Churn'], axis=1)  # ID aur target hatao
y = df['Churn']

selector = SelectKBest(score_func=f_classif, k=4)  # top 4 features
X_new = selector.fit_transform(X, y)

selected_features = X.columns[selector.get_support()]
df_final = pd.DataFrame(X_new, columns=selected_features)
df_final['Churn'] = y.values

print("========== AFTER CLEANING ==========")
print(df_final.info())
print("\nFirst 5 rows:")
print(df_final.head())

# Step 6: Save cleaned dataset
df_final.to_csv('cleaned_coreTech_data.csv', index=False)
print("\n✅ File saved: cleaned_coreTech_data.csv")
print("📁 Left side Files tab mein jao → 3 dots → Download")