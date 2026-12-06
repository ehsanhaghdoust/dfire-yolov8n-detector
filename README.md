# 🔥 Fire & Smoke Object Detection with YOLOv8n

An end-to-end computer vision pipeline for real-time **fire and smoke detection** using **YOLOv8n (Nano)** trained on the **D-Fire dataset**.

Developed as part of the *Generative AI* coursework (Exercise 3) under the **Visual Computing and Artificial Intelligence (VCAI)** research group at Christian-Albrechts-Universität zu Kiel (CAU Kiel).

---

## 📌 Project Overview

Early and reliable detection of fire and smoke in visual streams is critical for automated surveillance, wildfire monitoring, and industrial safety. However, fire and smoke present unique computer vision challenges due to their non-rigid shapes, semi-transparency, varying illumination, and frequent visual distractors (e.g., clouds, steam, fog, or streetlights at night).

In this project, we fine-tune a lightweight **YOLOv8n** single-stage object detector (~3.01M fused parameters, 8.1 GFLOPs) to localize and classify `smoke` and `fire` bounding boxes across diverse indoor and outdoor environments.

---

## 📊 Dataset Analysis & Preprocessing: D-Fire

The model is trained and evaluated on the **D-Fire** benchmark dataset:

* **Total Images:** 21,527
  * **Training Split:** 17,221 images (~80%)
  * **Test / Validation Split:** 4,306 images (~20%; 4,302 valid images evaluated after Ultralytics automatically filtered 4 out-of-bounds/corrupt label annotations)
* **Class & Instance Distribution:**
  * **Fire instances:** 11,814 bounding boxes (`class 1`)
  * **Smoke instances:** 9,550 bounding boxes (`class 0`)
  * **Background (Hard Negative) Images:** 7,833 empty-label images in training (plus 2,005 in test)

### Preprocessing & Data Strategy
* **Minimal Pixel-Level Overhead:** Because D-Fire annotations are already formatted in normalized YOLO `.txt` coordinates and Ultralytics handles resizing, normalization, and online augmentations (mosaic, HSV color-space jitter, translation, scaling, horizontal flip, and Albumentations blur/CLAHE) natively during training, no destructive offline image preprocessing was required.
* **Directory & Config Setup:** Structured `train/` and `test/` splits into standard `images/` and `labels/` subdirectories and generated a `config.yaml` mapping class indices (`0: smoke`, `1: fire`).
* **Retaining Negative Samples:** Although the dataset has a mild class imbalance (11,814 fire vs. 9,550 smoke instances) and ~45% background images, all 7,833 empty-label images were intentionally retained in training to act as hard negatives—suppressing false positives on clouds, fog, and bright light sources.

---

## 🛠️ Model Architecture & Training Configuration

* **Base Model:** COCO-pretrained `yolov8n.pt` (transfer learning applied to 319/355 pretrained layers; detection head adapted to `nc=2`).
* **Hardware:** NVIDIA Tesla T4 GPU (15 GB VRAM) with Automatic Mixed Precision (AMP) enabled.
* **Hyperparameters:**
  * **Input Resolution:** `640 × 640`
  * **Epochs:** `50` (completed in ~6.53 hours; mosaic augmentation disabled during the final 10 epochs via `close_mosaic=10`)
  * **Batch Size:** `16`
  * **Early Stopping Patience:** `10` epochs
  * **Optimizer:** `MuSGD` (`lr0=0.01`, `momentum=0.9`, `weight_decay=0.0005` via `optimizer=auto`)

---

## 📈 Evaluation & Test Results

Evaluated on the unseen **4,302-image test split** (5,186 total ground-truth instances) using `best.pt`:

| Class | Test Images | Ground-Truth Instances | Precision (P) | Recall (R) | mAP@0.5 | mAP@0.5:0.95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **All Classes** | 4,302 | 5,186 | **0.764** | **0.698** | **0.767** | **0.445** |
| **Smoke (`0`)** | 2,077 | 2,311 | **0.809** | **0.775** | **0.831** | **0.519** |
| **Fire (`1`)** | 1,113 | 2,875 | **0.720** | **0.622** | **0.704** | **0.371** |

### Training Convergence & Performance Insights
* **Steady Loss Convergence:** Across 50 epochs, training losses decreased smoothly without overfitting—`box_loss` dropped from `1.623` to `1.211`, `cls_loss` from `2.747` to `0.822`, and `dfl_loss` from `1.506` to `1.215`—while validation mAP@0.5 climbed steadily from `0.335` (Epoch 1) to `0.767` (Epoch 49).
* **Smoke vs. Fire Detection:** Smoke outperformed fire across all metrics (**0.831 vs. 0.704 mAP@0.5** and **0.519 vs. 0.371 mAP@0.5:0.95**). Smoke plumes typically occupy larger, more contiguous spatial regions in the frame, whereas fire instances in D-Fire are often small, fragmented, or partially occluded by dense smoke, making high-IoU localization (`mAP@0.5:0.95`) more challenging.
* **Real-Time Inference Speed:** On a Tesla T4 GPU, validation inference averaged **2.8 ms per image** (`1.1 ms` preprocess, `2.8 ms` inference, `1.4 ms` NMS postprocess), easily exceeding real-time (>150 FPS) video processing requirements.

---

## 🚀 How to Run

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/yolov8-fire-smoke-detection.git
   cd yolov8-fire-smoke-detection
