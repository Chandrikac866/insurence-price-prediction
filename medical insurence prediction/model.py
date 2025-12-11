import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
data=pd.read_csv('insurance.csv')
data.info()
data.isnull().sum()
x=data.iloc[:,:-1]
y=data['charges']
x_train,x_test,y_train,y_test=train_test_split(x,y,random_state=1,test_size=0.2)
transformer=ColumnTransformer(transformers=[
    ('Ohe',OneHotEncoder(sparse_output=False,drop='first'),['sex','smoker','region'])
],remainder='passthrough')
model=Pipeline(steps=[
    ('transformer',transformer),
    ('dta',DecisionTreeRegressor())
])
model.fit(x_train,y_train)
print(model.score(x_train,y_train)*100,model.score(x_test,y_test)*100)
import pickle
pickle.dump(model,open('model.pkl','wb'))