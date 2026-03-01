# 🧠 AI-Powered Parkinson's Disease Diagnostic System

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange?style=for-the-badge&logo=scikit-learn)
![GUI](https://img.shields.io/badge/UI-CustomTkinter-brightgreen?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Production%20Ready-success?style=for-the-badge)

An End-to-End Machine Learning pipeline and dedicated Kiosk-Mode Enterprise GUI for the early detection of Parkinson's Disease using biomedical voice measurements.

## 📋 Table of Contents
- [Project Overview](#-project-overview)
- [Key Features](#-key-features)
- [Tech Stack](#-tech-stack)
- [Installation & Setup](#-installation--setup)
- [How to Use](#-how-to-use)
- [Machine Learning Pipeline](#-machine-learning-pipeline)
- [Author](#-author)

---

## 🚀 Project Overview
Parkinson’s Disease (PD) is a neurodegenerative disorder that impacts movement and speech. Research indicates that vocal impairments (dysphonia) are among the earliest indicators of PD. 

This project leverages advanced Machine Learning techniques to classify patients as "Healthy" or "At-Risk" based on 22 specific acoustic features extracted from voice recordings. The system is deployed as a **standalone, full-screen clinical dashboard** designed for medical environments.

---

## ✨ Key Features
- **Enterprise-Grade GUI:** A highly responsive, dark-themed, full-screen UI built with `CustomTkinter`.
- **Warning-Free Architecture:** Utilizes Pandas DataFrames for real-time inference, ensuring clean, warning-free terminal execution.
- **Robust Data Preprocessing:** Implemented strict feature scaling using `StandardScaler` to prevent data leakage between train and test sets.
- **Optimized Model:** Used `GridSearchCV` with `RepeatedStratifiedKFold` for rigorous hyperparameter tuning.
- **Imbalanced Data Handling:** Applied `class_weight='balanced'` to strictly penalize False Negatives (prioritizing high **Recall** for medical safety).

---

## 🛠️ Tech Stack
| Category | Technology / Library |
| :--- | :--- |
| **Programming Language** | Python |
| **Data Manipulation** | Pandas, NumPy |
| **Machine Learning** | Scikit-Learn (SVM, Model Selection, Metrics) |
| **Data Visualization** | Matplotlib, Seaborn |
| **Frontend UI** | CustomTkinter |
| **Model Persistence** | Joblib |

---

## ⚙️ Installation & Setup

Follow these steps to run the Clinical Dashboard on your local machine:

**1. Clone the repository**
```bash
git clone https://github.com/jawad2005-mj/Parkinsons-Disease-Detection-ML.git
cd Parkinsons-Disease-Detection-ML
```

**2. Install required dependencies**
It is recommended to use a virtual environment. Install the required libraries via:
```bash
pip install -r requirements.txt
```

**3. Run the application**
```bash
python app.py
```

---

## 🖥️ How to Use (Clinical Dashboard)
1. Launch the application using the command above. The system will open in a dedicated Full-Screen (Kiosk) mode.
2. Enter the patient's 22 vocal frequency metrics (e.g., Jitter, Shimmer, HNR, PPE) into the respective fields.
3. Click the "Run Detection Model" button.
4. The system will instantly process the data through the trained ML pipeline and display a clear, color-coded diagnostic result.
5. Use the "Exit System" button to safely close the application.

### 📸 System Interface

![System Interface](images/interface.png)

---

## 🧠 Machine Learning Pipeline Details
The core engine of this project is a highly tuned Support Vector Machine (SVM) classifier.

- **Dataset:** Contains various biomedical voice measurements from healthy individuals and patients with Parkinson's.
- **Evaluation Metric:** Balanced Accuracy and Recall were prioritized over standard accuracy to minimize the risk of undiagnosed patients.
- **Hyperparameter Tuning:** Conducted over C, kernel, and gamma parameters using exhaustive Grid Search.

---

## 👨‍💻 Author
Muhammad Jawad
Machine Learning Engineer & Data Scientist

- LinkedIn: https://www.linkedin.com/in/muhammad-jawad-92380629a/
- GitHub: [@jawad2005-mj](https://github.com/jawad2005-mj)
- Email: jawad48332@gmail.com

If you find this project useful, please consider giving it a ⭐!
