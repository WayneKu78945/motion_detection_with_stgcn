[motion_detection_with_stgcn_README.md](https://github.com/user-attachments/files/37013103/motion_detection_with_stgcn_README.md)
# Skeleton-Based Exercise Quality Assessment with ST-GCN

A deep learning research project for assessing human movement quality from video using **YOLO26x-Pose**, **ST-GCN**, and **ST-GCN++**. The project focuses on skeleton-based exercise analysis, particularly squat quality assessment, and implements the data preparation, pose preprocessing, inference, visualization, and evaluation pipeline using Python and MMAction2.

Rather than classifying RGB frames directly, the system represents human movement as a sequence of 2D body-joint coordinates and confidence scores, enabling graph-based spatial and temporal feature learning.

## Features

- Human pose estimation with YOLO26x-Pose and COCO's 17 keypoints.
- Confidence-gated One Euro Filter for adaptive skeleton smoothing.
- Optional root-centering and body-scale normalization.
- Clinical score extraction from Excel annotations and conversion to quality classes.
- MMAction2-compatible skeleton dataset generation with stratified training and validation splits.
- ST-GCN joint-based and ST-GCN++ joint/joint-motion model checkpoints.
- Single-video and batch inference with estimated movement-quality scores.
- Skeleton visualization and annotated video export with OpenCV.
- CSV-based prediction reports and accuracy summaries.

## System Pipeline

```mermaid
flowchart TD
    A[RGB exercise video] --> B[YOLO26x-Pose]
    B --> C[COCO 17-joint coordinates and confidence]
    C --> D[Confidence masking and One Euro Filter]
    D --> E[Skeleton preprocessing and temporal sampling]
    E --> F[MMAction2 graph-based recognizer]
    F --> G[Low / Mid / High probabilities]
    G --> H[Estimated clinical TS score]
    G --> I[Quality classification]
    H --> J[Evaluation and CSV reports]
    I --> J
```

## Dataset and Labels

The preprocessing scripts are designed for the **KIMORE** exercise-assessment dataset structure, including its RGB exercise videos and Excel-based clinical assessment labels.

The clinical Total Score (TS) is discretized into three quality classes according to the current source code:

| Class | Label | Clinical TS |
| --- | --- | --- |
| 0 | Low | TS ≤ 30 |
| 1 | Mid | 30 < TS < 42 |
| 2 | High | TS ≥ 42 |

`output_pkl.py` generates an MMAction2-compatible annotation file containing the original score, quality label, image dimensions, frame count, joint coordinates, and confidence scores. The default dataset-generation configuration uses an 80% training and 20% validation split, stratified by class with random seed 42. This is a video-level split, not an explicitly subject-disjoint split.

## Methods

### Pose Estimation and Preprocessing

YOLO26x-Pose detects 17 COCO body keypoints in each frame. If multiple people are detected, the system selects the person whose hip center is closest to the center of the frame.

| Parameter | Default in the dataset exporter |
| --- | --- |
| Pose detection confidence | 0.5 |
| Keypoint confidence gate | 0.3 |
| One Euro Filter minimum cutoff | 1.4 |
| One Euro Filter beta | 0.04 |
| Derivative cutoff | 1.0 |
| Masked keypoints | Face landmarks 0–4 |
| Root-center normalization | Optional; disabled by default |

The One Euro Filter adapts its cutoff to motion speed to reduce jitter while preserving faster movements. Low-confidence joints do not update the filter. Facial keypoints are confidence-masked for squat-focused analysis.

Each video is represented as a single-person skeleton tensor of shape `(1, T, 17, 2)`, accompanied by joint confidence scores of shape `(1, T, 17)`.

### Graph-Based Movement Quality Modeling

| Checkpoint | Role |
| --- | --- |
| `stgcn_joint.pth` | ST-GCN joint-feature model |
| `stgcnpp_joint_joint_motion.pth` | ST-GCN++ joint and joint-motion feature model used by the main inference scripts |
| `gcn_model/2s-agcn/` | Additional joint and bone-motion checkpoints from 2s-AGCN experiments |

ST-GCN models learn both the spatial relationships between connected joints and the temporal evolution of those joints. The main ST-GCN++ inference scripts use the checkpoint corresponding to joint and joint-motion features, with skeleton input sequences sampled or padded to 300 frames before the recognizer pipeline.

The additional 2s-AGCN checkpoints are retained as experimental artifacts; they are not connected to the main inference scripts.

### Score Estimation

The current version maps the three predicted class probabilities onto an expected TS score:

```text
TS estimate = 30 × P(low) + 42 × P(mid) + 50 × P(high)
```

For quality classification, the inference scripts use the score-derived class when the largest class probability is at least 0.6 or exceeds the second-largest probability by at least 0.2. Otherwise, they select the class with the largest probability.

This is the probability-to-score mapping implemented in this repository, not a separately trained regression model.

## Evaluation and Visualization

- `test_model.py`: run inference on a single video and print the predicted score and class probabilities.
- `test_all_video2.py`: evaluate videos against the original clinical labels and export predictions, scores, class probabilities, and correctness to CSV.
- `print_summary.py`: summarize classification accuracy and the custom score-range-based correctness measure.
- `visual_test.py` and `visual_test_ema.py`: render skeleton visualizations and export annotated videos.
- `inference_results.csv`, `inference_results2.csv`, and `inference_summary2.csv`: stored experimental prediction reports.

The existing batch evaluation script traverses the configured dataset folders. Its aggregate results should not be interpreted as independent held-out test accuracy unless the input dataset has been separately restricted to held-out samples.

## Technology Stack

| Component | Technologies |
| --- | --- |
| Programming language | Python |
| Pose estimation | Ultralytics YOLO26x-Pose |
| Deep learning | PyTorch, MMAction2, MMCV, MMEngine |
| Skeleton modeling | ST-GCN, ST-GCN++, joint / joint-motion features |
| Preprocessing | NumPy, OpenCV, One Euro Filter |
| Data processing and evaluation | Pandas, openpyxl, CSV, Pickle |
| Visualization | OpenCV skeleton overlays and video export |

## Project Structure

```text
motion_detection_with_stgcn/
├── output_pkl.py                  # Pose extraction and dataset generation
├── read_pkl.py                    # Dataset inspection and CSV export
├── test_model.py                  # Single-video recognition and score inference
├── test_all_video2.py             # Batch inference and evaluation
├── print_summary.py               # Evaluation report and accuracy statistics
├── visual_test.py                  # Skeleton visualization
├── visual_test_ema.py              # Filtered skeleton visualization
├── skeleton_data.pkl              # Generated skeleton dataset
├── skeleton_data_summary.csv      # Dataset metadata summary
├── stgcn_joint.pth                # ST-GCN checkpoint
├── stgcnpp_joint_joint_motion.pth # ST-GCN++ checkpoint
├── gcn_model/2s-agcn/              # Additional experimental checkpoints
├── video/                         # Dataset video structure
├── label/                         # Clinical annotation structure
├── mmaction2                      # MMAction2 submodule reference
├── inference_results*.csv         # Stored inference results
├── inference_summary2.csv         # Evaluation summary
├── requirements.txt               # Recorded Python dependencies
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/WayneKu78945/motion_detection_with_stgcn.git
cd motion_detection_with_stgcn
```

If any downloaded model or dataset artifact is a Git LFS pointer, install Git LFS and run `git lfs pull`.

### 2. Prepare the Python environment

Set up a PyTorch environment compatible with your operating system and hardware. Install the required OpenMMLab and computer vision libraries. The repository records dependency versions in `requirements.txt`, including MMCV 2.1.0, MMEngine 0.10.7, and Ultralytics 8.4.5.

```bash
python -m pip install -r requirements.txt
```

The dependency list is a snapshot of the original environment; install a compatible PyTorch and MMAction2 environment separately if needed. MMCV may require an installation build compatible with your PyTorch and CUDA versions. Resolve overlapping OpenCV packages if they cause import conflicts.

### 3. Configure paths and weights

The original scripts contain machine-specific absolute Windows paths. Before running them, update the paths to match your local project:

- `POSE_MODEL_PATH`: YOLO26x-Pose checkpoint (`yolo26x-pose.pt`).
- `VIDEO_ROOT` and `LABEL_ROOT`: permitted dataset videos and annotation directories.
- `OUTPUT_PKL_PATH`: generated skeleton dataset destination.
- `CFG_PATH`: the exact MMAction2 model configuration matching the selected checkpoint.
- `CKPT_PATH`: the corresponding trained GCN model checkpoint.
- `VIDEO_PATH`: the input video for single-video inference.

The main inference scripts reference the custom configuration `mmaction2/configs/skeleton/stgcnpp/mystgcnpp_j+jm.py`. The MMAction2 entry in the repository is a submodule reference, so ensure that the matching local MMAction2 source and custom configuration are available before running inference or training.

### 4. Generate and inspect the skeleton dataset

After configuring the video and annotation paths:

```bash
python output_pkl.py
python read_pkl.py
```

### 5. Train or load a model

The repository provides existing model checkpoints. To retrain, use the MMAction2 training workflow with the corresponding custom model configuration and skeleton dataset. The exact training configuration must match the desired model variant.

### 6. Run single-video inference

After configuring `test_model.py`:

```bash
python test_model.py
```

### 7. Run batch evaluation and export results

```bash
python test_all_video2.py
python print_summary.py
```

For a visual inspection of the filtered skeleton output, adjust the input and output paths in the visualization script and run:

```bash
python visual_test_ema.py
```

## Current Scope and Limitations

- The system uses 2D skeletons, so performance depends on camera angle, visibility, and pose-estimation quality.
- Video-level stratification does not itself guarantee that subjects are exclusive to each split.
- The TS estimator uses a fixed class-probability mapping rather than a continuous regression head.
- Several experimental branches and preprocessing settings are retained; reproduction requires using the configuration that matches the selected checkpoint.
- The project is an exercise-quality research system, not a medical diagnostic tool.
