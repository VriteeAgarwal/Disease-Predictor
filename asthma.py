# ASTHMA MODEL - Low Accuracy (25%)

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv('asthma.csv')

print(df.head())
print(df.describe())
print(df.info())
print(df.shape)

x = df.drop(["Severity_Mild", "Severity_Moderate", "Severity_None"],axis=1)
y = df[["Severity_Mild", "Severity_Moderate", "Severity_None"]]

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.3,random_state=42)

model = RandomForestClassifier(n_estimators=200,random_state=42,class_weight='balanced')

model.fit(x_train,y_train)

print('Model trained successfully.')

y_predict = model.predict(x_test)
print('Accuracy = ', accuracy_score(y_test, y_predict))

joblib.dump(model,"asthma_model.joblib")
