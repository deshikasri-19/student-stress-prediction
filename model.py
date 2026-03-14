import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# load dataset
data = pd.read_csv("modern_teen_mental_health_main.csv")

# select useful columns
data = data[['sleep_hours','screen_time_hours','social_interaction_rating','support_feeling','stress_level']]

# remove empty values
data = data.dropna()

# features and target
X = data[['sleep_hours','screen_time_hours','social_interaction_rating','support_feeling']]
y = data['stress_level']

# split dataset
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2)

# create model
model = LinearRegression()

# train model
model.fit(X_train,y_train)

print("Model trained successfully!")

prediction = model.predict([[7,3,6,8]])

print("Predicted Stress Level:", prediction)