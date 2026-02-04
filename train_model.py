import pandas as pd
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from imblearn.over_sampling import SMOTE

df = pd.read_csv("data/customer_churn.csv")
print("Dataset Information:")
print(df.info())
print("\nDataset:\n ",df)

#Data-Preprocessing
df = df.drop("customerID",axis=1) 
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print("\nNull Values:",df.isnull().sum().sum())
df.dropna(inplace=True)
print("Duplicates:",df.duplicated().sum())

#Saving Same Mappings for app.py
encoders = {}
for column in df.columns:
    if df[column].dtype == object:
        le = LabelEncoder()
        df[column] = le.fit_transform(df[column])
        encoders[column] = le  

x = df.drop("Churn", axis=1)
y = df["Churn"]

scaler = StandardScaler()
x_scaled = scaler.fit_transform(x)

x_train,x_test,y_train,y_test = train_test_split(x_scaled,y,test_size=0.2,random_state=42)

model1 = RandomForestClassifier(n_estimators=200,random_state=42,class_weight="balanced")
model1.fit(x_train,y_train)

y_pred = model1.predict(x_test)
print("\nAccuracy of Model-1:",accuracy_score(y_test,y_pred))
print("F1 Score of Model-1:",f1_score(y_test,y_pred))
print("Classification Report of Model-1:\n",classification_report(y_test,y_pred))

#Comparing Features of Model-1
importance = model1.feature_importances_
features = x.columns

feature_importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance
}).sort_values(by="Importance",ascending=False)
print("\n",feature_importance_df)

#Heatmap: to See Relation Between Features of Dataset
plt.figure(figsize=(16,12))
sns.heatmap(df.corr(),annot=True,fmt=".2f",cmap="coolwarm")
plt.show()

#Improved Model(Model-2)
x1 = df[["TotalCharges","MonthlyCharges","tenure","Contract","PaymentMethod","OnlineSecurity","TechSupport"]] 
scaler = StandardScaler()
x1_scaled = scaler.fit_transform(x1)

x1_train,x1_test,y_train,y_test = train_test_split(x1_scaled,y,test_size=0.2,random_state=42,stratify=y)

smote = SMOTE(random_state=42)
x1_train,y_train = smote.fit_resample(x1_train,y_train)

model2 = RandomForestClassifier(n_estimators=200,random_state=42,class_weight="balanced",max_depth=10)
model2.fit(x1_train,y_train)

y_pred2 = model2.predict(x1_test)
print("\nAccuracy Score of Model-2:",accuracy_score(y_test,y_pred2))
print("F1 Score of Model-2:",f1_score(y_test,y_pred2))
print("Classification Report of Model-2:\n",classification_report(y_test,y_pred2))

#Comparing Features of Model-2
importance2 = model2.feature_importances_
features2 = x1.columns

plt.barh(features2, importance2)
plt.title("Feature Importance")
plt.show()

#Confusion Matrix for Model 2
cm = confusion_matrix(y_test,y_pred2)
sns.heatmap(cm, annot=True, fmt="d")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

#Saving Trained Models for app.py
if not os.path.exists("models"):
    os.makedirs("models")
    
pickle.dump(model2, open("models/model.pkl","wb"))
pickle.dump(scaler, open("models/scaler.pkl","wb"))
pickle.dump(encoders,open("models/encoders.pkl","wb"))
print("Models Saved Successfully")
