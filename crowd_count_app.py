import streamlit as st
import cv2
import tempfile
import numpy as np
from ultralytics import YOLO
import joblib

yolo_model = YOLO("yolov8s.pt")  

mlp_model = joblib.load("mlp_model.pkl")     
scaler = joblib.load("mlp_scaler.pkl")

def extract_features(img, size=(128,128)):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, size)
    return resized.flatten() / 255.0

# -------------------------
# Predict with MLP model
# -------------------------
def predict_mlp(image):
    feat = extract_features(image).reshape(1, -1)
    feat_scaled = scaler.transform(feat)
    count = int(round(mlp_model.predict(feat_scaled)[0]))
    return count, image

# -------------------------
# Predict with YOLO model
# -------------------------
def predict_yolo(image):
    results = yolo_model(image)
    person_count = 0
    annotated_frame = image.copy()

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            if cls == 0:  # person
                person_count += 1
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(annotated_frame, "Person", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return person_count, annotated_frame

# -------------------------
# Helper: density calculation
# -------------------------
def calculate_density(count, area_sqm):
    return count / area_sqm if area_sqm > 0 else 0

def get_density_level(density):
    if density < 1:
        return "Low", "🟢"
    elif density < 3:
        return "Medium", "🟡"
    elif density < 5:
        return "High", "🟠"
    else:
        return "Critical", "🔴"

# -------------------------
# Streamlit UI
# -------------------------
st.title("Crowd Counting & Density Monitoring System")

model_choice = st.radio("Choose model:", ["Basic (MLP)", "Advanced (YOLOv8)"])
mode_choice = st.radio("Choose mode:", ["Upload Image", "Webcam Detection"])

# Area input for density calculation
area_sqm = st.number_input("Area coverage (square meters):", min_value=1.0, value=10.0, step=0.5)

# -------------------------
# Upload Image
# -------------------------
if mode_choice == "Upload Image":
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_file.read())
        img = cv2.imread(tfile.name)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if model_choice == "Basic (MLP)":
            count, annotated = predict_mlp(img)
        else:  # YOLO
            count, annotated = predict_yolo(img_rgb)

        # Calculate density
        density = calculate_density(count, area_sqm)
        level, emoji = get_density_level(density)
        
        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                 caption=f"Count: {count} | Density: {density:.2f} people/m²",
                 use_container_width=True)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("People Count", count)
        with col2:
            st.metric("Density (people/m²)", f"{density:.2f}")
        with col3:
            st.metric("Density Level", f"{emoji} {level}")

# -------------------------
# Webcam Detection
# -------------------------
elif mode_choice == "Webcam Detection":
    run = st.checkbox("Start Webcam")

    if run:
        cap = cv2.VideoCapture(0)
        frame_placeholder = st.empty()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if model_choice == "Basic (MLP)":
                count, annotated = predict_mlp(frame)
            else:  # YOLO
                count, annotated = predict_yolo(frame)

            # Calculate density
            density = calculate_density(count, area_sqm)
            level, emoji = get_density_level(density)
            
            annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(annotated_rgb,
                                    caption=f"Count: {count} | Density: {density:.2f} people/m² | {emoji} {level}",
                                    channels="RGB",
                                    use_container_width=True)

        cap.release()