import pandas as pd
import sklearn.neighbors as knn


mydata = pd.read_csv("salary.csv")
print(mydata)

x= mydata[["exp"]]
y= mydata[["salary"]]

model = knn.KNeighborsRegressor(n_neighbors=3)
model.fit(x,y)
print(model.predict([[4.5]]))
