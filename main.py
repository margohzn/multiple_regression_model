from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import numpy as np 
import pandas as pd 

data = {
    "area": [1200, 1500, 1800, 2100, 2500, 3000, 3500, 3750, 3900, 5000],
    "bedrooms": [2, 3, 3, 4, 4, 5, 5, 4, 4, 7],
    "age": [10, 8, 6, 2, 4, 5, 10, 9, 2, 3],
    "price": [100000, 120000, 120000, 200000, 220000, 250000, 200000, 200000, 500000, 700000]
}

df = pd.DataFrame(data)
print(df)

X = df[["area", "bedrooms", "age"]]
Y = df["price"]

x_train, x_test, y_train, y_test = train_test_split(X,Y, test_size = 0.2, random_state = 42)
lr_model = LinearRegression()
lr_model.fit(x_train, y_train)
prediction = lr_model.predict(x_test)
print(f"Preciction is: {prediction}")
print(f"Actual value is: {list(y_test)}")