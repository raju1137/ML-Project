import pickle
from flask import Flask, request, jsonify, url_for, render_template
import numpy as np

app = Flask(__name__)

model = pickle.load(open(r"C:\Users\Raju Kevat\Desktop\Streamlit\ML end to end\ML-Project\model.pkl", 'rb'))
scalar = pickle.load(open(r"C:\Users\Raju Kevat\Desktop\Streamlit\ML end to end\ML-Project\scaling_new.pkl", "rb"))


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = [float(x) for x in request.form.values()]
    final_input_values = np.array(data).reshape(1, -1)
    transformed_input_values = scalar.transform(final_input_values)
    model_pred = model.predict(transformed_input_values)

    return jsonify(model_pred[0])

if __name__ == "__main__":
    app.run(debug=True)