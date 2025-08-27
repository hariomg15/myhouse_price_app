import gradio as gr
import pickle
import numpy as np

# Load Model
with open("models/house_model.pkl", "rb") as f:
    model = pickle.load(f)

# Features used in training
features = ["GrLivArea", "BedroomAbvGr", "FullBath", "GarageCars", "YearBuilt"]

# Prediction Function
def predict_price(gr_liv_area, bedrooms, full_bath, garage_cars, year_built):
    X = np.array([[gr_liv_area, bedrooms, full_bath, garage_cars, year_built]])
    prediction = model.predict(X)[0]
    return f"🏡 Estimated Price: ${prediction:,.2f}"

# Gradio Interface
inputs = [
    gr.Number(label="Above Ground Living Area (sq ft)"),
    gr.Number(label="Number of Bedrooms"),
    gr.Number(label="Number of Full Bathrooms"),
    gr.Number(label="Garage Capacity (cars)"),
    gr.Number(label="Year Built")
]

outputs = gr.Textbox(label="Predicted Price")

demo = gr.Interface(fn=predict_price, inputs=inputs, outputs=outputs, title="House Price Prediction App")

if __name__ == "__main__":
    demo.launch()
