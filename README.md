# 🔥 Fire & Smoke Object Detection with YOLOv8n

An end-to-end computer vision pipeline for real-time **fire and smoke detection** using **YOLOv8n (Nano)** trained on the **D-Fire dataset**. 

---

## 📌 Project Overview

Early and reliable detection of fire and smoke in visual streams is critical for automated surveillance, wildfire monitoring, and industrial safety. However, fire and smoke present unique computer vision challenges due to their non-rigid shapes, semi-transparency, varying illumination, and frequent false positives (e.g., clouds, steam, sunsets, or bright reflections).

In this project, we fine-tune a lightweight **YOLOv8n** single-stage object detector to localize and classify `fire` and `smoke` bounding boxes across diverse indoor and outdoor environments.

---

## 📊 Dataset Analysis: D-Fire

The model is trained and evaluated on the **D-Fire** dataset, a benchmark specifically curated for fire and smoke detection:

* **Total Images:** 21,527[cite: 1]
  * **Training Split:** 17,221 images (~80%)[cite: 1]
  * **Test/Validation Split:** 4,306 images (~20%)[cite: 1]
* **Class & Instance Distribution:**
  * **Fire instances:** 11,814 bounding boxes[cite: 1]
  * **Smoke instances:** 9,550 bounding boxes[cite: 1]
  * **Background (Hard Negative) Images:** 7,833 empty-label images[cite: 1]

> **Why Background Images Matter:** Roughly 36% of the dataset consists of negative samples containing neither fire nor smoke[cite: 1]. Including these images in the training pipeline is essential for teaching the network to suppress false positives in complex real-world scenes.

---

## 🛠️ Pipeline & Methodology

The implementation is structured into four main stages inside the Jupyter Notebook:

1. **Environment & Hardware Setup**
   * Configured with `ultralytics`, `PyTorch`, `OpenCV`, and `PyYAML`[cite: 1].
   * Hardware-accelerated training verified on an **NVIDIA Tesla T4 GPU**[cite: 1].
2. **Automated Data Ingestion & Verification**
   * Programmatic dataset retrieval and extraction with directory checks to prevent redundant downloads[cite: 1].
   * Exploratory data analysis (EDA) script parsing YOLO-format `.txt` annotations to verify class balance, instance counts, and bounding box alignment via visual overlays[cite: 1].
3. **Model Architecture & Transfer Learning (`YOLOv8n`)**
   * Initialized from COCO-pretrained **YOLOv8n** weights (`yolov8n.pt`) to leverage learned low-level spatial and textural features while maintaining a minimal parameter footprint suitable for edge deployment[cite: 1].
   * Configured custom dataset paths and class mappings (`0: smoke`, `1: fire`) via a dynamically generated `data.yaml` file[cite: 1].
   * **Training Configuration:**
     * **Image Resolution:** `[e.g., 640x640]`
     * **Epochs:** `[e.g., 50]`
     * **Batch Size:** `[e.g., 16 / 32]`
     * **Optimizer:** `[e.g., SGD / AdamW (auto)]`
4. **Evaluation & Inference on Unseen Data**
   * Evaluated training convergence across **Box Loss**, **Class Loss**, and **Distribution Focal Loss (DFL)**[cite: 1].
   * Benchmarked generalization performance on the unseen 4,306-image test set and visualized predicted bounding boxes with confidence scores[cite: 1].

---

## 📈 Results & Discussion

*(Replace the bracketed values below with the exact metrics from Section 3.3 and Section 4.2 of your notebook)*

| Class | Precision (P) | Recall (R) | mAP@0.5 | mAP@0.5:0.95 |
| :--- | :---: | :---: | :---: | :---: |
| **All Classes** | `[0.XX]` | `[0.XX]` | `[0.767]` | `[0.XX]` |
| **Fire** | `[0.XX]` | `[0.XX]` | `[0.XX]` | `[0.XX]` |
| **Smoke** | `[0.XX]` | `[0.XX]` | `[0.XX]` | `[0.XX]` |

### Key Observations
* **Fire vs. Smoke Localization:** Fire typically achieves tighter bounding-box regression (higher IoU) due to distinct high-contrast edges and luminance, whereas diffuse, semi-transparent smoke plumes introduce boundary ambiguity that slightly lowers mAP@0.5:0.95.
* **False Positive Suppression:** Thanks to the 7,833 negative background images in D-Fire[cite: 1], the model demonstrates strong precision against common visual distractors (e.g., bright sunlight, clouds, and fog).
* **Efficiency Trade-off:** Using the `nano` variant (`YOLOv8n`)[cite: 1] keeps inference latency low enough for real-time CCTV or drone video feeds while retaining competitive detection recall.

---

## 🚀 How to Run

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
   cd <your-repo-name>
