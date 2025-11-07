import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("heart.csv")

print(df.head())
print(df.describe())
print(df.info())
print(df.shape)

x = df.drop("target", axis = 1) #.drop func removes target from independent data, axis=1 separates based on columns, x has independent data
y = df["target"] #target has dependent data, y has dependent data

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.3, random_state = 42) #train-test-split gave 30% of data from dataset to x_test and y_test

model = RandomForestClassifier(n_estimators = 100, random_state = 42) #ideal range for n_estimators is 100-300

model.fit(x_train, y_train) #x_train and y_train have 70% of the data
#using the model trained in 70% in the x_test to get y_predict which is the outcome

print("Model trained successfully.")

y_predict = model.predict(x_test) #predict values for x_test and store it inside y_predict
print("Accuracy = ", accuracy_score(y_test, y_predict))

joblib.dump(model,"heart_model.joblib") 
#joblib file is a file containing byte code (interpreted piece of code that computer can understand)
#joblib prompt stores the trained model in the joblib file for computer to understand
#python runs on interpreter and c++ is compiler