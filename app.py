from flask import Flask, render_template, request
import pandas as pd
from sklearn.linear_model import LinearRegression

app = Flask(__name__)

data = pd.read_csv("modern_teen_mental_health_main.csv")

X = data[["sleep_hours","screen_time_hours","social_interaction_rating","support_feeling"]]
y = data["stress_level"]

model = LinearRegression()
model.fit(X,y)

@app.route("/", methods=["GET","POST"])
def home():

    prediction = None
    status = None

    if request.method == "POST":

        sleep = float(request.form["sleep"])
        screen = float(request.form["screen"])
        social = float(request.form["social"])
        support = float(request.form["support"])

        pred = model.predict([[sleep,screen,social,support]])
        prediction = round(pred[0],2)

        if prediction < 4:
            status = "Low Stress"
        elif prediction < 7:
            status = "Medium Stress"
        else:
            status = "High Stress"

    return render_template("index.html",prediction=prediction,status=status)


@app.route("/dashboard")
def dashboard():

    avg_sleep = data["sleep_hours"].mean()
    avg_screen = data["screen_time_hours"].mean()
    avg_stress = data["stress_level"].mean()

    return render_template("dashboard.html",
                           sleep=round(avg_sleep,2),
                           screen=round(avg_screen,2),
                           stress=round(avg_stress,2))


if __name__ == "__main__":
    app.run(debug=True)