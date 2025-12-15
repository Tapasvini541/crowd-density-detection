
## 📊 Crowd Counting & Density Monitoring System

An interactive **Computer Vision and Machine Learning-based web application** that estimates **crowd count** and **density levels** from images or live webcam feeds.  
Built using **Streamlit**, classical **MLP models**, and **YOLOv8 object detection**.


## 🚀 Project Overview

This project allows real-time or image-based crowd monitoring using two approaches:

- **Basic MLP-based crowd counting** using grayscale image features  
- **Advanced YOLOv8 object detection** for accurate person detection  

The application calculates **people density per square meter**, categorizes it into **Low, Medium, High, or Critical**, and provides an **interactive web interface** for visualization and live monitoring.

## 📂 Project Structure

```
crowd-density-monitoring/
├── train.py                       
├── crowd_count_app.py
├── requirements.txt
└── README.md                   
```
## ✨ Key Features

- 📥 Crowd counting using **MLP-based basic model**  
- 🌐 Advanced **YOLOv8-based person detection**  
- 🖼️ Supports **image upload** and **live webcam detection**  
- 🧮 Calculates **people density per square meter**  
- 📊 Categorizes density into **Low, Medium, High, Critical**  
- 🎨 Annotated output with **bounding boxes** and **metrics display**  
- 🖥️ Interactive **Streamlit UI**

## 🛠️ Tech Stack

### Programming & Frameworks
- Python
- Streamlit
- OpenCV
- Pathlib

### Machine Learning & Computer Vision
- Scikit-learn (MLP Regressor)
- YOLOv8 (Ultralytics)
- NumPy
- Joblib (for model serialization)

### Visualization
- OpenCV (for annotated images and video frames)
- Streamlit components (for displaying metrics and images)

### Dataset
- **JHU Crowd Dataset** (images and person count labels)

## 🧠 Machine Learning Workflow

1. **Dataset Preparation**  
   - Load images from the **JHU Crowd dataset**  
   - Read corresponding **label files** for person counts  
   - Skip images with **zero labels**  

2. **Feature Extraction (for MLP model)**  
   - Convert images to **grayscale**  
   - Resize images to **128x128**  
   - Flatten and **normalize pixel values**  

3. **Data Preprocessing**  
   - Split into **training** and **validation sets**  
   - Apply **StandardScaler** for feature normalization  

4. **Model Training (MLP)**  
   - Train **MLP Regressor** with hidden layers `(512, 256, 128)`  
   - Activation: ReLU, Solver: Adam  
   - Tune learning rate and max iterations  

5. **Model Evaluation (MLP)**  
   - Predict on validation set  
   - Compute **MAE** and **RMSE**  

6. **YOLOv8 Detection**  
   - Use **YOLOv8 pretrained model** to detect people in images or webcam feed  
   - Draw **bounding boxes** for each detected person  

7. **Density Calculation**  
   - Compute **people density** = `count / area_sqm`  
   - Categorize density as **Low, Medium, High, Critical**

## 🧪 Application Modules

### 1️⃣ Upload Image
- Upload an image (`.jpg`, `.jpeg`, `.png`) from your device  
- Choose **MLP** or **YOLOv8** for crowd counting  
- View **annotated image** with detected people  
- See **people count**, **density (people/m²)**, and **density level**  

### 2️⃣ Webcam Detection
- Start **real-time webcam feed** for live monitoring  
- Select **MLP** or **YOLOv8** model  
- Annotated frames displayed live with **bounding boxes**  
- **Dynamic metrics** updated: count, density, density level  

### 3️⃣ Density Calculation
- Input **area coverage in square meters**  
- Compute **people density**: `density = count / area_sqm`  
- Categorize as:
  - Low 🟢
  - Medium 🟡
  - High 🟠
  - Critical 🔴

## 🖥️ How to Run the Project

### 🔧 Prerequisites
- Python 3.8 or higher
- YouTube Data API Key

### 📦 Install Dependencies
```bash
pip install -r requirements.txt
```

### ▶️ Run the Application
```bash
streamlit run crowd_count_app.py
```
Or manually install:

```bash
pip install numpy opencv-python scikit-learn joblib streamlit ultralytics
```

## 📌 Results & Insights

### MLP Model Outputs

**Training Convergence:**  
- The training loss steadily decreases in the early epochs and plateaus after ~30 iterations.  
- Indicates that the model reaches its learning capacity early and has limited ability to capture highly complex crowd patterns.

**Prediction Visualization:**  
- Predicted counts deviate from ground truth in dense scenes.  
- Performs reasonably well in sparse crowds but struggles in densely packed areas.

**Error Analysis:**  
- Error distribution shows high variance in predictions.  
- MLP cannot capture spatial dependencies, limiting its performance for dense crowds.

**Quantitative Evaluation:**  
- Mean Absolute Error (MAE): ≈ 340.93  
- Root Mean Square Error (RMSE): ≈ 706.81  

**Inference:**  
- MLP serves as a basic baseline for crowd counting.  
- Suitable for low-density scenes.  
- Underperforms in complex or highly populated environments, highlighting the need for deep detection-based approaches.

---

### YOLOv8 Model Outputs

**Detection Visualization:**  
- Accurately detects individuals in sparse scenes (10–20 people).  
- Bounding boxes align well with persons.  
- In dense crowds, partial detection occurs due to occlusions and small-scale individuals.

**Error Analysis:**  
- Predicted vs Ground Truth scatter plot shows general alignment.  
- Deviations increase in higher-density crowds.  
- Error histogram indicates reasonable accuracy in low- to medium-density scenes.

**Quantitative Evaluation:**  
- Mean Absolute Error (MAE): ≈ 736.00  
- Root Mean Square Error (RMSE): ≈ 1658.42  

**Inference:**  
- YOLOv8 effectively identifies people in low- to medium-density crowds.  
- Performance decreases slightly in very dense scenes due to occlusion and resolution limits.  
- Provides a strong framework for real-time crowd monitoring in practical scenarios.

---

### Streamlit UI (Visual Outputs)

**Traditional Model (MLP):**  
- Annotated images show predicted crowd count.  
- Webcam mode supports live counting in low-density environments.

**Advanced Model (YOLOv8s):**  
- Annotated images with bounding boxes for each detected person.  
- Webcam mode provides real-time monitoring with dynamic density metrics.

## 🌱 Future Enhancements

- Integrate **density map–based CNNs** such as **CSRNet** or **MCNN** for improved performance in high-density crowds.  
- Combine **YOLO detection with regression-based refinement** to reduce undercounting in dense scenes.  
- Implement **real-time alerts** for critical crowd density levels.  
- Optimize models for **edge devices** for deployment in smart classrooms, canteens, or exam halls.  
- Extend the system to handle **multi-camera feeds** for large-area monitoring.  
- Add **historical data analytics** and **crowd flow prediction** using time-series modeling.  
- Enhance **UI/UX** with interactive dashboards and heatmaps for density visualization.

## 👩‍💻 Author

**Tapasvini S**  
🎓 MSc Artificial Intelligence & Machine Learning(5 years Integrated course)  
📧 Email: tapasvini541@gmail.com  
🔗 GitHub: https://github.com/Tapasvini541  
## ⭐ Acknowledgements
- **JHU Crowd++ Dataset** for providing diverse crowd images  
- **Ultralytics YOLOv8** for object detection framework  
- **Scikit-learn & OpenCV community** for ML and computer vision tools  
- Streamlit for providing an interactive web interface  
