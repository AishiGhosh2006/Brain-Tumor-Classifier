# 🧠 Brain Tumor MRI Classification using EfficientNetB0

## 📌 Project Overview

This project uses Deep Learning to classify Brain MRI images into four categories using the EfficientNetB0 architecture.

The model can identify:

- Glioma
- Meningioma
- Pituitary Tumor
- No Tumor

A Streamlit web application is included for easy prediction from uploaded MRI images.

---

## 🚀 Features

- Brain MRI Classification
- EfficientNetB0 Transfer Learning
- Data Augmentation
- Early Stopping
- Model Checkpoint
- Confusion Matrix
- Classification Report
- Streamlit Web Interface

---

## 📂 Dataset

Dataset Source:

https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

Classes:

- Glioma
- Meningioma
- Pituitary
- No Tumor

---

## 🛠 Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Matplotlib
- Scikit-learn
- Streamlit

---

## 📈 Model Performance

Accuracy:

**94%**

Classification Report:

| Class | Precision | Recall | F1 Score |
|--------|----------|---------|---------|
| Glioma | 0.97 | 0.86 | 0.91 |
| Meningioma | 0.90 | 0.90 | 0.90 |
| No Tumor | 0.97 | 1.00 | 0.98 |
| Pituitary | 0.93 | 1.00 | 0.96 |

Overall Accuracy: **94%**

---

## 📊 Results

### Training History

![Training History](training_history.png)

### Confusion Matrix

![Confusion Matrix](confusion_matrix.png)

---

## ▶️ Run the Project

Clone the repository:

```bash
git clone https://github.com/AishiGhosh2006/Brain-Tumor-Classifier.git
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit app:

```bash
streamlit run app.py
```

---

## 👩‍💻 Author

**Aishi Ghosh**

B.Tech CSE Student

University of Engineering and Management (UEM)

---

## ⭐ Future Improvements

- Grad-CAM Visualization
- Explainable AI (XAI)
- Tumor Localization
- Deploy on Streamlit Cloud
- Mobile-Friendly Interface