import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
 

ASSETS = "assets/hand_landmarker.task" # This is the trained model file that you need to download and place in the same directory as this script.

 # --- Shared result store --- This is required because the callback runs in a separate thread from the main loop because of live streaming mode.
latest_result = None

def result_callback(result, output_image, timestamp_ms):
    global latest_result
    latest_result = result

def build_detector():
    # --- Build the HandLandmarker in LIVE_STREAM mode ---
    base_options = python.BaseOptions(model_asset_path=ASSETS) # hand_landmarker.task is a trained model.
    # print("base_options: {}".format(base_options))
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.LIVE_STREAM,
        num_hands=2,
        result_callback=result_callback
    )

    # Detector holds a HandlandMarker object that can be used to perform hand landmark detection on images.
    detector = vision.HandLandmarker.create_from_options(options)
    return detector