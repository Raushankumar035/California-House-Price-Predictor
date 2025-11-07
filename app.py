# app.py - California house price predictor (train quickly on launch)
import gradio as gr
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
import pandas as pd

# Load and train (this is small, okay for demo; for production train offline)
data = fetch_california_housing(as_frame=True)
df = data.frame
X = df.drop(columns=["MedHouseVal"])
y = df["MedHouseVal"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = make_pipeline(StandardScaler(), RandomForestRegressor(n_estimators=50, random_state=42))
model.fit(X_train, y_train)

def predict_house_price(med_inc, house_age, ave_rooms, ave_bedrooms, population, ave_occup, latitude, longitude):
    cols = X.columns
    input_df = pd.DataFrame([[med_inc, house_age, ave_rooms, ave_bedrooms, population, ave_occup, latitude, longitude]], columns=cols)
    pred = model.predict(input_df)[0]
    return f"Predicted Median House Value: ${pred * 100000:.2f}"

iface = gr.Interface(
    fn=predict_house_price,
    inputs=[
        gr.Slider(0.0, 20.0, value=3.0, label="Median Income (10k$ units)"),
        gr.Slider(1, 50, value=20, label="House Age"),
        gr.Slider(1, 10, value=5, label="Average Rooms"),
        gr.Slider(1, 5, value=2, label="Average Bedrooms"),
        gr.Slider(100, 50000, value=1000, label="Population"),
        gr.Slider(1, 10, value=2.5, label="Average Occupancy"),
        gr.Slider(32, 42, value=34, label="Latitude"),
        gr.Slider(-125, -114, value=-118, label="Longitude"),
    ],
    outputs="text",
    title="California House Price Predictor",
    description="Estimate median house price from basic features (demo)."
)

if __name__ == "__main__":
    iface.launch()
