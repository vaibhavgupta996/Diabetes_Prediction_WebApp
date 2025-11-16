import pickle
from flask import Flask, request, app, render_template
from flask import Response
import numpy as np      
import pandas as pd
from sklearn.preprocessing import StandardScaler

application = Flask(__name__)
app = application

## import the model and  standard scaler pickle files
scaler = pickle.load(open('Models/scaler.pkl', 'rb'))
model = pickle.load(open('Models/Prediction.pkl', 'rb'))

# route for home page
@app.route('/')
def home():
    return render_template('home.html')

@app.route('/predictdata', methods=['GET', 'POST'])
def predict_datapoint():
    result = ''
    
    if request.method == 'POST':
        Pregnancies = float(request.form['Pregnancies'])
        Glucose = float(request.form['Glucose'])
        BloodPressure = float(request.form['BloodPressure'])
        SkinThickness = float(request.form['SkinThickness'])
        Insulin = float(request.form['Insulin'])
        BMI = float(request.form['BMI'])
        DiabetesPedigreeFunction = float(request.form['DiabetesPedigreeFunction'])
        Age = float(request.form['Age'])
        
        input_data = np.array([[Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age]])
        
        # scale the input data
        scaled_data = scaler.transform(input_data)
        
        # predict using the ridge model
        predict = model.predict(scaled_data)
        
        if predict[0]==1:
            result = "Diabetic"
        else:
            result = "Not Diabetic"
        return render_template('single_prediction.html', result=result)
    else:
        return render_template('home.html')

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000)
    app.run(debug=True)
    