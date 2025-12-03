import torch
import cv2
import numpy as np
import os

# -------------------------------
# USER SETTINGS
# -------------------------------
WEIGHTS = "dataset_final_boxes_yolo/manual_results/A1_Unfrozen_best.pt"
IMAGE_PATH = "Adrian_20251107_094907.jpg"
CONF_THRES = 0.001
IOU_THRES = 0.45

# -------------------------------
# LOAD MODEL
# -------------------------------
print(f"Loading model from {WEIGHTS}...")

# 'source=local' tells torch to use your existing ./yolov5 folder
# This automatically handles the architecture config and weight loading
model = torch.hub.load('./yolov5', 'custom', path=WEIGHTS, source='local',force_reload=True)

# Apply settings
model.conf = CONF_THRES  # Confidence threshold
model.iou = IOU_THRES    # NMS IoU threshold

# Optional: set specific classes (e.g., model.classes = [0] to detect only class 0)
# model.classes = None 

print("✅ Model loaded successfully")

# -------------------------------
# RUN INFERENCE
# -------------------------------
# You can pass the path directly; the model handles loading and resizing
results = model(IMAGE_PATH)

# -------------------------------
# PROCESS RESULTS
# -------------------------------
# Print detections to console (class, coordinates, confidence)
print("\nDetections:")
print(results.pandas().xyxy[0])  # Print as a clean pandas dataframe

# Get the image with boxes drawn on it
# results.render() returns a list of standard numpy arrays (RGB)
rendered_images = results.render()

if len(rendered_images) > 0:
    # The model works in RGB, but OpenCV saves in BGR, so we convert it back
    output_img = cv2.cvtColor(rendered_images[0], cv2.COLOR_RGB2BGR)
    
    cv2.imwrite("result.jpg", output_img)
    print("\n✅ Saved result to result.jpg")
else:
    print("\n⚠️ No image returned from rendering.")