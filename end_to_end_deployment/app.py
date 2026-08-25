from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import pickle
import json

app = Flask(__name__)

# Load the trained pipeline
with open("model/churn_prediction_model.pkl", "rb") as file:
    model = pickle.load(file)

with open("model/columns.json", "r") as file:
    data_columns = json.load(file)["data_columns"]


# Convert optional numerical fields to NaN when left blank
def optional_float(value):
    return float(value) if value.strip() else np.nan


def churn_prediction(form_data):
    input_df = pd.DataFrame([form_data], columns=data_columns)
    churn_probability = model.predict_proba(input_df)[0][1]
    return round(churn_probability, 4)


@app.route("/", methods=["GET", "POST"])
def index_page():

    if request.method == "POST":

        form_data = {
            # Optional fields
            "tenure": optional_float(request.form["Tenure"]),
            "warehousetohome": optional_float(request.form["Warehousetohome"]),
            "hourspendonapp": optional_float(request.form["Hourspendonapp"]),
            "orderamounthikefromlastyear": optional_float(request.form["Orderamounthikefromlastyear"]),
            "couponused": optional_float(request.form["Couponused"]),
            "ordercount": optional_float(request.form["Ordercount"]),
            "daysincelastorder": optional_float(request.form["Daysincelastorder"]),

            # Required fields
            "citytier": int(request.form["Citytier"]),
            "gender": request.form["Gender"],
            "numberofdeviceregistered": int(request.form["Numberofdeviceregistered"]),
            "preferedordercat": request.form["Preferedordercat"],
            "satisfactionscore": int(request.form["Satisfactionscore"]),
            "maritalstatus": request.form["Maritalstatus"],
            "numberofaddress": int(request.form["Numberofaddress"]),
            "complain": int(request.form["Complain"]),
            "cashbackamount": float(request.form["Cashbackamount"])
        }

        output_probability = churn_prediction(form_data)

        prediction = "Churn" if output_probability >= 0.5 else "Not Churn"

        data = {
            "prediction": prediction,
            "prediction_probability": output_probability
        }

        return render_template("result.html", data=data)

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)


