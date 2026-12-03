import pandas as pd
import joblib

from flask import Flask, render_template, request


# Flask application
app = Flask(__name__)


# Load saved ML model
model_data = joblib.load("model_bundle.pkl")


# Extract model and preprocessing objects
model = model_data["model"]
enc = model_data["encoder"]
scaler = model_data["scaler"]

num = model_data["num"]
cat = model_data["cat"]
binary = model_data["binary"]


# Function to combine processed features
def glue(num_data, cat_data, binary_data):

    num_df = pd.DataFrame(num_data, columns=num)

    cat_df = pd.DataFrame(
        cat_data,
        columns=enc.get_feature_names_out(cat)
    )

    binary_df = binary_data.reset_index(drop=True)

    return pd.concat(
        [num_df, cat_df, binary_df],
        axis=1
    )


# Homepage route
@app.route("/")
def home():

    return render_template("index.html")


# Prediction route
@app.route("/predict", methods=["POST"])
def predict():

    # Receive mobile details from HTML form
    brand = request.form["brand"]
    age_months = float(request.form["age_months"])
    ram_gb = float(request.form["ram_gb"])
    storage_gb = float(request.form["storage_gb"])
    condition = request.form["condition"]
    has_box = int(request.form["has_box"])
    has_bill = int(request.form["has_bill"])


    # Create DataFrame
    new_mobile = pd.DataFrame({
        "brand": [brand],
        "age_months": [age_months],
        "ram_gb": [ram_gb],
        "storage_gb": [storage_gb],
        "condition": [condition],
        "has_box": [has_box],
        "has_bill": [has_bill]
    })


    # Encode categorical features
    new_mobile_cat = enc.transform(new_mobile[cat])


    # Scale numerical features
    new_mobile_num = scaler.transform(new_mobile[num])


    # Combine processed features
    new_mobile_processed = glue(
        new_mobile_num,
        new_mobile_cat,
        new_mobile[binary]
    )


    # Predict mobile price
    predicted_price = model.predict(new_mobile_processed)[0]


    # Display predicted price on webpage
    return render_template(
        "index.html",
        predicted_price=round(float(predicted_price), 2)
    )


# Run Flask application
if __name__ == "__main__":

    app.run(debug=True)