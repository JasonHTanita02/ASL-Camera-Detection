from email import header

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import numpy as np
import csv
import os
import pickle
import pandas as pd

MODEL_PATH = "asl_model.pkl"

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

# Hand connection pairs (which landmark indices connect to each other)
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),         # Thumb
    (0,5),(5,6),(6,7),(7,8),         # Index finger
    (0,9),(9,10),(10,11),(11,12),    # Middle finger
    (0,13),(13,14),(14,15),(15,16),  # Ring finger
    (0,17),(17,18),(18,19),(19,20),  # Pinky
    (5,9),(9,13),(13,17)             # Palm
]

def draw_landmarks_on_frame(frame, detection_result):
    """Draw hand landmarks manually without mp.solutions."""

    # If no hands detected, return original frame
    if not detection_result or not detection_result.hand_landmarks:
        return frame, None

    #Height/Width of the frame
    # print("frame shape: ", frame.shape)
    h, w, _ = frame.shape
    annotated = frame.copy()    

    #Grabs all the hand landmarks detected in the frame, loops through them and draws them on the frame.
    # print("detection results: ",detection_result.hand_landmarks)
    for hand_landmarks in detection_result.hand_landmarks:
        # Convert normalized coords (0.0–1.0) to pixel coords

        pixel_coords = []
        training_data = []
        wrist = hand_landmarks[0]  # Wrist is the first landmark

        # 21 points per hand
        for coordinates in hand_landmarks:
            x_px = int(coordinates.x * w)
            y_px = int(coordinates.y * h)
            pixel_coords.append((x_px, y_px))

            x = coordinates.x - wrist.x
            y = coordinates.y - wrist.y
            z = coordinates.z - wrist.z
            training_data.extend([x, y, z])

        
        # Draw connections (bones) #line thickness of 2 and green color (0, 200, 0)
        for start_idx, end_idx in HAND_CONNECTIONS:
            # print("Drawing line between points {} and {}".format(start_idx, end_idx))
            cv2.line(annotated, pixel_coords[start_idx], pixel_coords[end_idx],
                     (0, 200, 0), 2)
            
        # Draw landmark dots 
        #draws a red dot of radius 5 at each landmark point. -1 fills the circle.
        for point in pixel_coords:
            cv2.circle(annotated, point, 5, (0, 0, 255), -1)  # Red dots
        
        # Highlight fingertips (indices 4,8,12,16,20) in a different color
        for tip_idx in [4, 8, 12, 16, 20]:
            cv2.circle(annotated, pixel_coords[tip_idx], 7, (255, 0, 0), -1)  # Blue

    return annotated, training_data

CSV_PATH = 'ASL_data.csv'

def init_csv():
    if not os.path.exists(CSV_PATH):
        with open('ASL_data.csv', mode='w', newline='') as file:
            writer = csv.writer(file)
            header = ["Label"]
            for i in range(21):  # 21 landmarks
                header.extend([f"x{i}", f"y{i}", f"z{i}"])
            writer.writerow(header)

init_csv()


# --- Shared result store --- This is required because the callback runs in a separate thread from the main loop because of live streaming mode.
latest_result = None

def result_callback(result, output_image, timestamp_ms):
    global latest_result
    latest_result = result

# --- Build the HandLandmarker in LIVE_STREAM mode ---
base_options = python.BaseOptions(model_asset_path='hand_landmarker.task') # hand_landmarker.task is a trained model.
# print("base_options: {}".format(base_options))
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.LIVE_STREAM,
    num_hands=2,
    result_callback=result_callback
)

# Detector holds a HandlandMarker object that can be used to perform hand landmark detection on images.
detector = vision.HandLandmarker.create_from_options(options)

def save_training_data(label, data):
    if data is None:
        print("No hand detected, skipping save.")
        return
    
    with open(CSV_PATH, mode='a', newline='') as file:
        writer = csv.writer(file)
        row = [label] + data
        writer.writerow(row)






# --- Webcam loop ---
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open webcam")
    exit()

print("Running — press Q to quit")

while True:
    ret, frame = cap.read() #Frame is openCV image, stored as NumPy array in BGR format.
    if not ret:
        print("Can't read frame")
        break
    #single frame from webcam -> 480 rows, 640 columns, 3 color channels.
    #Ex -> frame[0,0] = [B, G, R] values of the top-left pixel in the webcam feed.
    
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) #Convert to RGB for MediaPipe

    data = []

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)  #Converts NumPy array to MediaPipe Image format, still holds same value.

    timestamp_ms = int(time.time() * 1000)


    # doesnt wait for this to come through, runs async and returns frame data back to callback function when ready.
    detector.detect_async(mp_image, timestamp_ms)
    # print("Latest detection result: ", latest_result)


    display_frame, data = draw_landmarks_on_frame(frame, latest_result)
    # print("Training data: ", data)


    predicted_label = predict_sign(data)

    if predicted_label:
        cv2.putText(display_frame, f"Sign: {predicted_label}", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
    cv2.imshow('ASL Hand Tracker', display_frame)

    #Check for key press and save data if a label key is pressed
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    if key != 255 and data is not None:  # If a key is pressed and hand is detected
        label = chr(key).upper()  # Convert key code to character and uppercase it
        print(f"Key pressed: {label}")
        save_training_data(label, data)



    # if cv2.waitKey(1) & 0xFF == ord('q'):
    #     break

cap.release()
cv2.destroyAllWindows()
detector.close()