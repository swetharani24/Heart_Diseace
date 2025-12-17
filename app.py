from flask import Flask, render_template, request
from prediction import HeartDiseasePrediction
from logger import get_logger

app = Flask(__name__)
logger = get_logger()

predictor = HeartDiseasePrediction()

@app.route("/", methods=["GET", "POST"])
def home():
    knn_result = None
    nb_result = None

    if request.method == "POST":
        try:
            # Collect inputs from form
            features = [
                float(request.form["age"]),
                float(request.form["sex"]),
                float(request.form["cp"]),
                float(request.form["trestbps"]),
                float(request.form["chol"]),
                float(request.form["fbs"]),
                float(request.form["restecg"]),
                float(request.form["thalach"]),
                float(request.form["exang"]),
                float(request.form["oldpeak"]),
                float(request.form["slope"]),
                float(request.form["ca"]),
                float(request.form["thal"])
            ]

            knn_result = predictor.predict_knn(features)
            nb_result = predictor.predict_nb(features)

            logger.info("Prediction successful")

        except Exception as e:
            logger.exception("Prediction error")

    return render_template(
        "index.html",
        knn_result=knn_result,
        nb_result=nb_result
    )

if __name__ == "__main__":
    app.run(debug=True)
