import pandas as pd 
import matplotlib.pyplot as pt
import sklearn.linearmodel as lm
mydata = pd.read_csv("study.csv")
x = mydata[["hours"]]
y = mydata[["score"]]

pt.scatter(x,y)
pt.show()
model = lm.LinearRegression()
model.fit(x,y)
print(model.predict([[8]]))


