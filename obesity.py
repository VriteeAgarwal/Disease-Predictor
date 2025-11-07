import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("obesity.csv")

print(df.head())
print(df.describe())
print(df.info())
print(df.shape)

le = LabelEncoder()
for col in ["Gender", "ObesityCategory"]:
  df[col] = le.fit_transform(df[col])
print(df.head())

x = df.drop("ObesityCategory",axis=1)
y = df["ObesityCategory"]
#Note: Dependent Variable is not float or int resulting in error; DV is string

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.3, random_state = 42) #train-test-split gave 30% of data from dataset to x_test and y_test

model = RandomForestClassifier(n_estimators = 100, random_state = 42) #ideal range for n_estimators is 100-300

model.fit(x_train, y_train) #x_train and y_train have 70% of the data
#using the model trained in 70% in the x_test to get y_predict which is the outcome

print("Model trained successfully.")

y_predict = model.predict(x_test) #predict values for x_test and store it inside y_predict
print("Accuracy = ", accuracy_score(y_test, y_predict))

joblib.dump(model, "obesity_model.joblib")