import cv2
import mediapipe as mp
import time

from hand.detector import build_detector, latest_result
from hand.landmark import draw_landmarks_on_frame
from model.predict import predict_sign
from data.collection import init_csv, save_training_data
import hand.detector as detector_module


# --- Setup ---
init_csv()
detector = build_detector()

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open webcam")
    exit()

print("Running — press a letter key to save a training sample, Q to quit.")


# --- Webcam loop ---
while True:
    ret, frame = cap.read()
    if not ret:
        print("Can't read frame")
        break

    # Convert to RGB and send to MediaPipe (async — result arrives via callback)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    detector.detect_async(mp_image, int(time.time() * 1000))


     # Draw landmarks using the latest callback result
    display_frame, landmark_data = draw_landmarks_on_frame(
        frame, detector_module.latest_result
    )

    # Predict and display
    predicted_label = predict_sign(landmark_data)
    if predicted_label:
        cv2.putText(display_frame, f"Sign: {predicted_label}",
                    (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
 
    cv2.imshow("ASL Hand Tracker", display_frame)


    #Key handling
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key != 255 and landmark_data is not None:
        save_training_data(chr(key).upper(), landmark_data)
 
 
cap.release()
cv2.destroyAllWindows()
detector.close()