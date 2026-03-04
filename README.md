# 🩺 SOTA Dermatology AI: Multi-Task Facial Diagnosis System

[![Project Status: Gold SOTA](https://img.shields.io/badge/Status-Gold%20SOTA-gold.svg)](#)
[![Accuracy: 98.2%](https://img.shields.io/badge/Accuracy-98.2%25-brightgreen.svg)](#)
[![GPU: NVIDIA A100](https://img.shields.io/badge/Compute-NVIDIA%20A100-black.svg)](#)
[![Research: SVSU](https://img.shields.io/badge/Research-SVSU%20Group-blue.svg)](#)

## 🚀 Overview
This repository contains the official implementation of the **SOTA Dermatology AI**, a specialized deep-learning framework designed for high-precision facial skin disease classification and demographic analysis. Developed by the **SVSU Research Group**, the system leverages a Multi-Task Learning (MTL) architecture to achieve clinical-grade accuracy.

### 🏆 Key Performance Metrics
| Metric | Result |
| :--- | :--- |
| **Global Accuracy** | **98.21%** |
| **Validation Loss** | **0.1512** |
| **Training Dataset** | 53,254 Images (Hybrid Clinical + Synthetic) |
| **Computing Model** | EfficientNet-B4 Backbone |
| **Inference Speed** | ~20ms per scan (GPU) |

---

## 🧠 Multi-Task Architecture
The model doesn't just predict diseases—it understands the person. Our shared-backbone system processes three major tasks simultaneously:
1.  **Dermatopathology:** 9-class classification (Acne, Eczema, Psoriasis, Malignant Lesions, etc.).
2.  **Age Estimation:** 6-group demographic analysis (improves pathology detection accuracy).
3.  **Gender Classification:** Binary identifier to account for gender-specific skin characteristics.

---

## 📁 Repository Structure
- `MODELBACKEND/`: Core AI engine, FastAPI backend, and pre-processing pipelines.
- `FRONTEND/`: Responsive web interface for real-time mobile/desktop skin scanning.
- `saved_models/`: Contains the **Gold SOTA** weights (`SOTA_multitask_face_A100.pth`).
- `research_audit_report.md`: Complete technical audit for international research publication.

---

## 🛠️ Getting Started

### Prerequisites
- Python 3.10+
- CUDA 12.1 (Optional, for GPU acceleration)

### Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/anujak7/faceai.git
   cd faceai
   ```
2. Setup environment and install dependencies:
   ```bash
   pip install -r MODELBACKEND/requirements.txt
   ```
3. Run the Backend:
   ```bash
   cd MODELBACKEND
   python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```
4. Access the UI: Open `http://localhost:8000` in your browser.

---

## 📑 Research & Publication
The system was trained on an **NVIDIA A100-SXM4** cluster using Mixed Precision (AMP). For in-depth metrics, confusion matrices, and clinical justifications, refer to:
- [📊 Full Research CSV](MODELBACKEND/Gold_SOTA_Research_Matrix_FINAL.csv)
- [🛡️ Technical Audit Report](research_audit_report.md)

---

## 🛡️ Disclaimer
This system is intended for **research and educational purposes only**. Always consult a professional dermatologist for any clinical diagnosis or medical decisions.

**Developed with ❤️ by SVSU Research Group.**
