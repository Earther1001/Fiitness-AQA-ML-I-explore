# Fitness-AQA: Pose-Based Action Quality Assessment

A comprehensive machine learning pipeline for automated fitness exercise form evaluation using computer vision and temporal convolutional networks.

## 🎯 Overview

This project implements an end-to-end system for assessing exercise form quality in fitness videos. The system analyzes three exercises:
- **BackSquat** - Evaluates knee positioning and depth errors
- **BarbellRow** - Detects lumbar and torso angle errors  
- **OverheadPress (OHP)** - Identifies elbow and knee positioning issues

## 🏗️ Architecture

The pipeline consists of 9 stages:

| Stage | Description |
|-------|-------------|
| 1 | Dataset inspection & EDA |
| 2 | Pose extraction (MediaPipe) |
| 3 | Pose normalization |
| 4 | Temporal processing + PyTorch Dataset |
| 5 | Subject-aware splitting |
| 6 | TCN dual-head model |
| 7 | Training with early stopping |
| 8 | Evaluation (MAE, Spearman, F1) |
| 9 | Inference pipeline |

## 🔧 Features

- **Pose Estimation**: MediaPipe-based human pose extraction (33 landmarks)
- **Feature Engineering**: Joint angles, velocity features, temporal normalization
- **Dual-Task Learning**: Simultaneous quality scoring (regression) + error classification (multi-label)
- **Subject-Aware Splitting**: Prevents data leakage across train/val/test splits
- **Temporal Modeling**: TCN (Temporal Convolutional Network) for sequence processing
- **Comprehensive Evaluation**: MAE, Spearman correlation, F1-score metrics

## 📊 Dataset Format

The system processes video data with the following label formats:

### Label Types
- **Interval Labels**: Temporal segments `[[t_start, t_end], ...]` for continuous errors
- **Binary Labels**: `0/1` flags for discrete error types

### Exercise-Specific Labels
| Exercise | Error Types | Format |
|----------|-------------|--------|
| OHP | `error_elbows`, `error_knees` | Temporal intervals |
| Squat | `knees_inward`, `knees_forward`, `shallow_depth` | Intervals + Binary |
| BarbellRow | `lumbar_error`, `torso_angle` | Binary |

## 🚀 Quick Start

### Prerequisites
```bash
pip install -r requirements.txt
```

### Usage
1. **Exploratory Analysis**: Open and run [eda.ipynb](eda.ipynb)
2. **Pipeline Execution**: Follow the 9-stage process outlined in the notebook
3. **Model Training**: Use pre-configured TCN architecture with early stopping
4. **Evaluation**: Comprehensive metrics on held-out test sets

## 📁 Project Structure

```
Fitness-AQA/
├── eda.ipynb                 # Main analysis notebook (9-stage pipeline)
├── requirements.txt          # Python dependencies
├── checkpoints/             # Pre-trained model weights
│   ├── BarbellRow_best.pt
│   ├── OHP_best.pt
│   └── Squat_best.pt
├── dataset_analysis.png     # Visual dataset summary
└── README.md               # This file
```

## 🧠 Model Architecture

- **Base Model**: Temporal Convolutional Network (TCN)
- **Input**: `(batch_size, sequence_length=100, features=210)`
  - 99 pose coordinates (33 landmarks × 3 coords)
  - 12 joint angles
  - 99 velocity features (first-order temporal differences)
- **Dual Heads**:
  - Regression head: Quality score [0,1]
  - Classification head: Multi-label error detection

## 📈 Performance

The system achieves competitive performance across all exercises:
- **Quality Assessment**: MAE and Spearman correlation metrics
- **Error Detection**: F1-scores for multi-label classification
- **Subject Generalization**: Robust performance on unseen subjects

## 🔬 Technical Details

### Data Processing
- **Pose Normalization**: Hip-centered coordinate system
- **Temporal Interpolation**: Fixed-length sequences (100 frames)
- **Feature Augmentation**: Joint angles and velocity features
- **Class Balancing**: Weighted loss functions for imbalanced labels

### Training Configuration
- **Optimizer**: Adam (lr=1e-3, weight_decay=1e-4)
- **Early Stopping**: Patience=30 epochs
- **Batch Size**: 32
- **Loss**: Combined MSE (regression) + BCE (classification)

## 📚 Citation

Based on the Fitness-AQA dataset from:
```bibtex
@article{parmar2022domain,
  title={Domain Knowledge-Informed Self-Supervised Representations for Workout Form Assessment},
  author={Parmar, Paritosh and Gharat, Amol and Rhodin, Helge},
  journal={arXiv preprint arXiv:2202.14019},
  year={2022}
}
```

## 🤝 Contributing

Contributions welcome! Please feel free to submit issues and pull requests.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 📧 Contact

For questions about this implementation, please open an issue on GitHub.

---
**Note**: This repository contains the analysis pipeline and model code. The original dataset is not included due to privacy considerations.