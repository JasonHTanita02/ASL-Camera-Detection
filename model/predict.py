import pickle
import pandas as pd


MODEL_PATH = "assets/asl_model.pkl"

# Load once at startup — not inside your frame loop
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

def predict_sign(detection_result):    
    if detection_result is None:
        return None
    
    columns = []
    for i in range(21):
        columns += [f"x{i}", f"y{i}", f"z{i}"]
    
    df = pd.DataFrame([detection_result], columns=columns)
    prediction = model.predict(df)
    return prediction[0]

