# 😷 Face Mask Detection using Computer Vision

A machine learning based face mask detection system that classifies whether a person is wearing a face mask or not. Unlike typical deep learning approaches, this project uses a **handcrafted feature extraction pipeline** (Color + Texture + Shape features) combined with a **Random Forest Classifier (RFC)** — demonstrating strong understanding of classical Computer Vision techniques.

> Built by [Tanya Yadav](https://github.com/Tanya-yadav-bit) | B.Tech CSE (AI & ML) — KIET Group of Institutions

---

## 🎯 Project Highlights

- ✅ Classical CV approach — no deep learning black box
- ✅ Custom feature extraction: **Color + Texture + Shape**
- ✅ Data augmentation pipeline for improved generalization
- ✅ Random Forest Classifier for robust, interpretable classification
- ✅ Trained and evaluated on real-world Kaggle dataset

---

## 📁 Repository Structure

```
Face-Mask-Detection-using-Computer-Vision/
│
├── face_mask_detection.ipynb       # Main notebook — full pipeline
├── README.md
└── requirements.txt                # Dependencies
```

---

## 📊 Dataset

**Source:** [Face Mask Detection Dataset — Kaggle](https://www.kaggle.com/)

| Property | Details |
|---|---|
| Classes | With Mask, Without Mask |
| Type | Binary Classification |
| Format | Image files (JPG/PNG) |
| Augmentation | Applied (flip, rotation, zoom, brightness) |

---

## 🔧 Pipeline Overview

```
Raw Images
    │
    ▼
Data Augmentation
(flip, rotate, zoom, brightness)
    │
    ▼
Feature Extraction
    ├── Color Features      → extract_color()
    ├── Texture Features    → extract_texture()
    └── Shape Features      → extract_shape()
    │
    ▼
Feature Concatenation
combined = [color | texture | shape]
    │
    ▼
Random Forest Classifier (RFC)
    │
    ▼
Prediction: Mask / No Mask
```

---

## 🧠 Feature Extraction (Core of the Project)

Instead of relying on a neural network to learn features automatically, this project manually engineers three types of features from each image:

### 🎨 Color Features — `extract_color()`
Captures color distribution of the image (useful since masks often have distinct colors compared to skin tones).

### 🔲 Texture Features — `extract_texture()`
Captures surface patterns and local texture information (e.g. fabric texture of a mask vs. skin texture).

### 🔷 Shape Features — `extract_shape()`
Captures structural and edge information around the mouth/nose region.

### Feature Concatenation
```python
features = []
for img in augmented_data:
    c = extract_color(img)
    t = extract_texture(img)
    s = extract_shape(img)

    combined = np.concatenate([c, t, s])
    features.append(combined)

features = np.array(features)
print("Feature shape:", features.shape)
```

All three feature vectors are concatenated into a single feature array per image, which is then passed to the Random Forest Classifier.

---

## 🌲 Model — Random Forest Classifier

- **Algorithm:** Random Forest Classifier (Scikit-learn)
- **Why RFC?** Handles high-dimensional handcrafted features well, resistant to overfitting, and highly interpretable
- **Evaluation Metrics:** Accuracy, Precision, Recall, F1-Score, Confusion Matrix

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/Tanya-yadav-bit/Face-Mask-Detection-using-Computer-Vision.git
cd Face-Mask-Detection-using-Computer-Vision
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
- Go to [Kaggle Face Mask Detection Dataset](https://www.kaggle.com/)
- Download and place images in a `/data` folder inside the repo

### 4. Run the notebook
```bash
jupyter notebook face_mask_detection.ipynb
```

Or open directly in **Google Colab:**

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)

---

## 📦 Requirements

```
numpy
pandas
scikit-learn
opencv-python
matplotlib
seaborn
scikit-image
Pillow
jupyter
```

---

## 📈 Results

| Metric | Score |
|---|---|
| Accuracy | _update with your result_ |
| Precision | _update with your result_ |
| Recall | _update with your result_ |
| F1-Score | _update with your result_ |

> Replace the above with your actual results from the notebook output.

---

## 💡 What Makes This Project Unique

Most face mask detection projects use pre-trained CNNs (MobileNet, VGG, ResNet) as a shortcut. This project takes a **classical computer vision approach** — manually engineering meaningful features and feeding them into a traditional ML classifier. This demonstrates:

- Deep understanding of image feature types (color, texture, shape)
- Ability to work without deep learning frameworks
- Knowledge of the full ML pipeline from raw images to predictions

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?logo=scikit-learn)
![Kaggle](https://img.shields.io/badge/Kaggle-Dataset-blue?logo=kaggle)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)

---

## 👩‍💻 Author

**Tanya Yadav**
B.Tech CSE (AI & ML) | KIET Group of Institutions

[![GitHub](https://img.shields.io/badge/GitHub-Tanya--yadav--bit-black?logo=github)](https://github.com/Tanya-yadav-bit)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Tanya%20Yadav-blue?logo=linkedin)](https://www.linkedin.com/in/tanya-yadav-bb388b336/)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
