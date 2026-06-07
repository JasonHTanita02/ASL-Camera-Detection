import cv2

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