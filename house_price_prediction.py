import pandas as pd 
import numpy as np 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,mean_absolute_error, r2_score
import matplotlib.pyplot as plt 

data = pd.read_csv('USA_Housing.csv')

print("first 5 rows :")
print(data.head())

print("\n no. of rows, columns,etc")
print(data.info())

print("\n missing values: ")
print(data.isnull().sum())

X = data[['Avg. Area Income', 'Avg. Area House Age', 
          'Avg. Area Number of Rooms', 'Avg. Area Number of Bedrooms', 
          'Area Population']]

y= data['Price']

print("\n independent variable with help of which we are going to predict the target ")
print(X.head())
print("\n dependent variable price ")
print(y.head())

X_train , X_test , y_train , y_test = train_test_split ( X , y , test_size=0.2 , random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

print(" \n Model's training is complete ")

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test,y_pred)

print("\n model's evaluation results :")
print(" mean absol error : " ,mae)
print("mean sq error : ", mse)
print("r2 score : " , r2)

print("\n sample house for pred : ")
new_house =[[70000,6,8,8,25000]]
pred_price = model.predict(new_house)
print("\n price of new house is : ",pred_price[0])

plt.figure(figsize=(5,6))
plt.scatter(y_test , y_pred , color='blue', alpha=0.5)
plt.title('avtual vs predicted house price ')
plt.xlabel('actual price')
plt.ylabel('predicted price')
plt.grid(True)
plt.show()



