# CANCER MODEL

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

#df = pd.read_csv('heart.csv')
df = pd.read_csv('cancer.csv')
#df = pd.read_csv('obesity_data.csv')
#df = pd.read_csv('processed-data.csv')
#df = pd.read_csv('diabetes.csv')
#print(df.head())
#print(df.describe())
#print(df.info())
#print(df.shape)

x = df.drop("Diagnosis",axis=1)
y = df["Diagnosis"]

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.3,random_state=42)
model = RandomForestClassifier(n_estimators=100,random_state=42)

model.fit(x_train,y_train)

print('Model trained successfully.')

y_predict = model.predict(x_test)
print('Accuracy = ', accuracy_score(y_test, y_predict))

joblib.dump(model, "cancer_model.joblib")