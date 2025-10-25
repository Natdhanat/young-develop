"""
Customer Churn Prediction ด้วย Random Forest + EDA

ขั้นตอน:
1. โหลดและเตรียมข้อมูล
2. วิเคราะห์ข้อมูลเชิงสำรวจ (EDA)
3. จัดการค่าว่าง, duplicates, categorical features
4. Scale features และ split train/test
5. แก้ class imbalance ด้วย RandomOverSampler
6. Hyperparameter tuning
7. Train โมเดล Random Forest
8. ประเมินโมเดล
9. แสดง feature importance
10. ทำนายลูกค้าใหม่
"""

# 1. Import ไลบรารี
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from yellowbrick.classifier import ConfusionMatrix
from imblearn.over_sampling import RandomOverSampler

# 2. โหลด dataset
df = pd.read_csv("Customer-Churn-Records.csv")

# ----------------------------
# 3. วิเคราะห์ข้อมูลเชิงสำรวจ (EDA)
# ----------------------------
print("ข้อมูลเบื้องต้น:")
print(df.head())
print(df.info())
print(df.describe())
print("Missing values:\n", df.isnull().sum())
print("Duplicates:", df.duplicated().sum())

# Distribution ของ target
sns.countplot(x='Exited', data=df)
plt.title('Distribution of Exited')
plt.show()

# Histogram ของตัวแปรเชิงตัวเลข
num_cols = df.select_dtypes(include=['int64', 'float64']).columns
df[num_cols].hist(figsize=(12,10), bins=20)
plt.tight_layout()
plt.show()

# Boxplot ตรวจสอบ outliers ของตัวแปรตัวเลข
plt.figure(figsize=(12,8))
sns.boxplot(data=df[num_cols])
plt.title('Boxplot of Numerical Features')
plt.xticks(rotation=45)
plt.show()

# Correlation matrix
plt.figure(figsize=(12,10))
sns.heatmap(df[num_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix')
plt.show()

# ตัวแปร categorical
cat_cols = ['Geography', 'Gender', 'Card Type']
for col in cat_cols:
    plt.figure(figsize=(6,4))
    sns.countplot(x=col, data=df)
    plt.title(f'Distribution of {col}')
    plt.show()

# ----------------------------
# 3.1 วิเคราะห์ความสัมพันธ์เชิงเจาะจงกับ Exited และ Complain
# ----------------------------
# Complain vs Exited
if 'Complain' in df.columns:
    plt.figure(figsize=(6,4))
    sns.countplot(x='Complain', hue='Exited', data=df, palette='Set1')
    plt.title('Complain vs Exited')
    plt.xlabel('Complain')
    plt.ylabel('Count')
    plt.show()

    corr_complain_exited = df['Complain'].corr(df['Exited'])
    print(f"Correlation between Complain and Exited: {corr_complain_exited:.2f}")

# Age vs Exited
plt.figure(figsize=(6,4))
sns.histplot(data=df, x='Age', hue='Exited', multiple='stack', bins=20, palette='Set2')
plt.title('Age Distribution by Exited')
plt.xlabel('Age')
plt.ylabel('Count')
plt.show()

corr_age_exited = df['Age'].corr(df['Exited'])
print(f"Correlation between Age and Exited: {corr_age_exited:.2f}")

# Balance vs Exited
plt.figure(figsize=(6,4))
sns.histplot(data=df, x='Balance', hue='Exited', multiple='stack', bins=20, palette='Set3')
plt.title('Balance Distribution by Exited')
plt.xlabel('Balance')
plt.ylabel('Count')
plt.show()

corr_balance_exited = df['Balance'].corr(df['Exited'])
print(f"Correlation between Balance and Exited: {corr_balance_exited:.2f}")

# ----------------------------
# 4. ลบคอลัมน์ไม่จำเป็น
# ----------------------------
df = df.drop(['RowNumber', 'CustomerId', 'Surname'], axis=1)

# 5. จัดการค่าว่างและ duplicates
df = df.dropna().drop_duplicates()
if 'Complain' in df.columns:
    df = df.drop('Complain', axis=1)

# 6. Encode ตัวแปร categorical
df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

# 7. แยก features และ target
X = df.drop('Exited', axis=1).values
y = df['Exited'].values

# 8. Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 9. แบ่ง train/test
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=0, stratify=y
)

# 10. Balance class
ros = RandomOverSampler(random_state=0)
X_train, y_train = ros.fit_resample(X_train, y_train)

# ----------------------------
# 11. Hyperparameter tuning
# ----------------------------
parameters = {
    'max_depth': [3, 4, 5, 6, 7, 9, 11],
    'min_samples_split': [2, 3, 4, 5, 6, 7],
    'criterion': ['entropy', 'gini']
}
rf_model = RandomForestClassifier(n_estimators=100, random_state=0)
grid_rf = RandomizedSearchCV(rf_model, parameters, cv=5, n_jobs=-1)
grid_rf.fit(X_train, y_train)
print('Best Algorithm:', grid_rf.best_estimator_.criterion)
print('Best Max Depth:', grid_rf.best_estimator_.max_depth)
print('Best Min Samples Split:', grid_rf.best_estimator_.min_samples_split)
print('Best CV Score:', grid_rf.best_score_)

# ----------------------------
# 12. Train โมเดลด้วย hyperparameter ที่ดีที่สุด
# ----------------------------
rf_best = RandomForestClassifier(
    n_estimators=100,
    criterion=grid_rf.best_estimator_.criterion,
    max_depth=grid_rf.best_estimator_.max_depth,
    min_samples_split=grid_rf.best_estimator_.min_samples_split,
    random_state=0
)
rf_best.fit(X_train, y_train)

# ----------------------------
# 13. ประเมินโมเดล
# ----------------------------
cm = ConfusionMatrix(rf_best)
cm.fit(X_train, y_train)
cm.score(X_test, y_test)
preds = rf_best.predict(X_test)
print(classification_report(y_test, preds))
print('Test Accuracy:', accuracy_score(y_test, preds))

# ----------------------------
# 14. Feature importance
# ----------------------------
columns = df.drop('Exited', axis=1).columns
feature_imp = pd.Series(rf_best.feature_importances_, index=columns).sort_values(ascending=False)
print('Feature Importances:\n', feature_imp)

# Plot Feature importance
plt.figure(figsize=(10,6))
sns.barplot(x=feature_imp, y=feature_imp.index)
plt.title('Feature Importance')
plt.show()

# ----------------------------
# 15. ทำนายลูกค้าใหม่
# ----------------------------
data_new = {
    'CreditScore': [650, 720],
    'Age': [40, 30],
    'Tenure': [3, 5],
    'Balance': [50000, 0],
    'NumOfProducts': [2, 1],
    'HasCrCard': [1, 1],
    'IsActiveMember': [1, 0],
    'EstimatedSalary': [60000, 30000],
    'Satisfaction Score': [0, 0],
    'Point Earned': [0, 0],
    'Geography_Germany':[0,1],
    'Geography_Spain':[0,0],
    'Gender_Male':[1,0],
    'Card Type_GOLD':[0,0],
    'Card Type_PLATINUM':[0,0],
    'Card Type_SILVER':[0,0],
    'Card Type_DIAMOND':[0,0]
}
df_new = pd.DataFrame(data_new)
for col in df.drop('Exited', axis=1).columns:
    if col not in df_new.columns:
        df_new[col] = 0
df_new = df_new[df.drop('Exited', axis=1).columns]
X_new_scaled = scaler.transform(df_new)
df_new['Predicted_Exited'] = rf_best.predict(X_new_scaled)
print("\nPrediction for new customers:")
print(df_new)
