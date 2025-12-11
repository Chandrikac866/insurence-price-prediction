import numpy as np
from flask import Flask,request,render_template
import pickle
import pandas as pd

app=Flask(__name__)
model=pickle.load(open("model.pkl","rb"))
 
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict",methods=["POST"])
def predict():
    
    age=request.form['age']
    sex=request.form['sex']
    bmi=request.form['bmi']
    children=request.form['children']
    smoker=request.form['smoker']
    region=request.form['region']
    
    data=pd.DataFrame({
        'age':[age],
        'sex':[sex],
        'bmi':[bmi],
        'children':[children]
        ,'smoker':[smoker],
        'region':[region],
       
    })
    
    prediction=model.predict(data)
    return render_template("index.html",Prediction_text="The insurence predicted price is{}".format(prediction))
 
if __name__=="__main__":
    app.run(debug=True)