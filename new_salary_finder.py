import pandas as pd 
import matplotlib.pyplot as pt
import sklearn.neighbors as lm
mydata = pd.read_csv("experience_salary_500k.csv")
x = mydata[["years_of_experience"]]
y = mydata[["salary"]]

pt.scatter(x,y)
pt.show()
model = lm.KNeighborsRegressor()
model.fit(x,y)
print(model.predict([[8.5]]))
