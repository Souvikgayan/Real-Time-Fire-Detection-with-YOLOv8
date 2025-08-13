from ultralytics import YOLO
import cvzone
import cv2
import math
import numpy as np

# Load the YOLO model
model = YOLO('fire.pt')

# Reading the classes
classnames = ['fire']

# Option to choose between video, webcam, and image detection
use_webcam = True  # Set to True to use the webcam
use_image = False  # Set to True to use an image file

# Path to the video and image files (update these if needed)
video_path = 'fire2.mp4'
image_path = 'images/f1.jpg'

# Initialize video capture if not using an image
cap = None
if not use_image:
    cap = cv2.VideoCapture(0 if use_webcam else video_path)
    if not cap.isOpened():
        print(f"Error: Could not open {'webcam' if use_webcam else 'video file'}: {video_path}")
        exit()

def process_frame(frame):
    # Resize the frame (optional)
    frame = cv2.resize(frame, (640, 480))

    # Run the YOLO model on the frame
    result = model(frame, stream=True)

    # Getting bbox, confidence, and class names information
    for info in result:
        boxes = info.boxes
        for box in boxes:
            confidence = box.conf[0]
            confidence = math.ceil(confidence * 100) / 100  # Convert to 2 decimal places
            Class = int(box.cls[0])

            if confidence > 0.2:  # Confidence threshold for drawing rectangle
                x1, y1, x2, y2 = box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                # Draw a rectangle around the detected fire
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 5)

                # Draw a triangle on top of the rectangle
                triangle_pts = [(x1, y2), (x2, y2), ((x1 + x2) // 2, y1)]
                cv2.polylines(frame, [np.array(triangle_pts)], isClosed=True, color=(0, 255, 0), thickness=4)

                # Add label with confidence
                cvzone.putTextRect(frame, f'{classnames[Class]} {confidence}%', [x1 + 8, y1 + 30],
                                   scale=1.5, thickness=2, offset=10, colorR=(0, 0, 255))

    return frame

# Image Detection
if use_image:
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Error: Could not open image file: {image_path}")
    else:
        processed_frame = process_frame(frame)
        cv2.imshow('Fire Detection - Image', processed_frame)
        cv2.waitKey(0)  # Press any key to close the image window

# Video/Webcam Detection
else:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Reached the end of the video or failed to read frame.")
            break

        processed_frame = process_frame(frame)
        cv2.imshow('Fire Detection - Video/Webcam', processed_frame)

        # Wait for a key press, press 'q' to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# Release resources
if cap:
    cap.release()
cv2.destroyAllWindows()
