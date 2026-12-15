# Pneumonia Classification Using CNN, Mamba, and Hybrid CNN–Mamba

## Overview

This repository contains the experimental implementation and evaluation of deep learning models for binary pneumonia classification using the PneumoniaMNIST dataset.

The study investigates three model configurations:

1. **CNN (ResNet18):** A convolutional neural network using an ImageNet-pretrained ResNet18 backbone.
2. **Mamba-only:** A custom Mamba-based model trained from scratch to process image patches as sequential tokens.
3. **Hybrid CNN–Mamba:** A hybrid architecture that combines CNN-based spatial feature extraction with Mamba-based sequence modeling.

The primary objective is to compare the classification performance of these architectures under a shared experimental protocol and examine whether integrating CNN and Mamba provides a meaningful advantage over a conventional CNN baseline.

The repository also includes supplementary experiments for ablation and hyperparameter analysis, providing additional investigation beyond the main comparative evaluation.

> **Research finding:** Under the evaluated experimental configuration, the pretrained ResNet18 baseline achieved the strongest overall classification performance. The Hybrid CNN–Mamba model remained competitive but did not consistently outperform the CNN baseline.

---

## Research Objectives

The study aims to:

- Develop and evaluate CNN, Mamba-only, and Hybrid CNN–Mamba architectures for binary pneumonia classification.
- Compare the models using a consistent dataset partitioning and evaluation protocol.
- Examine model performance through cross-validation and independent test-set evaluation.
- Analyze classification errors, particularly false-positive and false-negative predictions.
- Investigate prediction thresholds and probability calibration.
- Explore model interpretability using Grad-CAM for convolution-based architectures.
- Compare computational characteristics, including model parameters, model size, inference latency, throughput, and GPU memory consumption.
- Conduct supplementary ablation and hyperparameter experiments to investigate selected architectural and training configurations.

---

## Dataset

### PneumoniaMNIST

The experiments use PneumoniaMNIST, a binary chest X-ray image classification dataset from the MedMNIST collection.

| Attribute | Description |
|---|---|
| Dataset | PneumoniaMNIST |
| Task | Binary image classification |
| Input resolution | 224 × 224 pixels |
| Image channels | Grayscale |
| Classes | Normal and Pneumonia |
| Total images | 5,856 |
| Development set | 5,232 images |
| Independent test set | 624 images |

The development set is used for model development and five-fold cross-validation, while the independent test set is reserved for final evaluation.

The test set contains 234 Normal images and 390 Pneumonia images. Therefore, the dataset has an imbalanced class distribution, which is considered when interpreting classification metrics and error patterns.

### Classification Labels

- **Normal:** Chest X-ray images without the pneumonia class label.
- **Pneumonia:** Chest X-ray images labeled as pneumonia.

Pneumonia is treated as the positive class in the reported binary classification evaluation.

---

## Repository Structure

The repository contains two main experimental notebooks.

### 1. Main Notebook — Model Development and Comprehensive Evaluation

The main notebook implements the primary comparative experiment and additional evaluation analyses.

It covers the complete workflow, from data preparation and model construction to cross-validation, independent testing, explainability, and computational benchmarking.

Main components include:

- Dataset loading and preprocessing.
- Model architecture implementation.
- Training configuration and model optimization.
- Stratified five-fold cross-validation.
- Final model training and independent test evaluation.
- Classification metrics and confusion matrices.
- Decision-threshold analysis.
- Probability calibration analysis.
- Grad-CAM visualization.
- Computational efficiency benchmarking.

### 2. Supplementary Notebook — Ablation and Hyperparameter Study

The supplementary notebook contains additional experiments focused on selected architectural components and hyperparameter configurations.

Its purpose is to provide further experimental investigation beyond the primary comparison in the main notebook.

The supplementary experiments should be interpreted separately from the main comparative evaluation. Results from this notebook are not automatically interchangeable with the main experiment because the experimental configuration and purpose may differ.

---

## Methodology

### 1. Data Preparation

The dataset is prepared for 224 × 224 grayscale image classification.

The development and independent test sets are kept separate. Stratified five-fold cross-validation is applied to the development set to preserve class proportions across folds.

### 2. Model Architectures

#### CNN — ResNet18

The CNN baseline uses an ImageNet-pretrained ResNet18 architecture.

The convolutional backbone extracts hierarchical image features, which are subsequently used for binary classification.

#### Mamba-only

The Mamba-only model is implemented as a custom architecture and trained from scratch.

Images are divided into patches and represented as sequential tokens. The model processes these tokens using Mamba-based sequence modeling layers before producing the classification output.

#### Hybrid CNN–Mamba

The hybrid architecture combines convolutional feature extraction and sequence modeling.

Its main processing stages are:

1. Input chest X-ray image.
2. ResNet18-based CNN feature extraction.
3. Spatial feature-map conversion into tokens.
4. Linear projection of feature dimensions.
5. Mamba sequence modeling.
6. Classification head.

The ResNet18 backbone produces a spatial feature map of 7 × 7 × 512. This representation is converted into 49 spatial tokens, projected from 512 to 256 dimensions, and processed by two Mamba layers.

The principal Mamba configuration uses:

- `d_model = 256`
- `d_state = 16`
- `d_conv = 4`
- Number of Mamba layers: 2

### 3. Training Strategy

The main experiment uses a two-stage training strategy for architectures with a pretrained CNN backbone.

- **Stage A — Feature extraction:** The ResNet18 backbone is frozen while the classification components are trained.
- **Stage B — Fine-tuning:** The backbone is unfrozen and fine-tuned together with the remaining model components.

The training procedure uses:

- Adam optimizer.
- Class-weighted cross-entropy loss.
- Cosine annealing learning-rate scheduling.
- Batch size of 32.
- Random seed of 42.
- Early stopping with a patience of 3 during cross-validation.

For the five-fold experiment, the checkpoint with the lowest validation loss is retained for each fold.

The final training procedure uses the full development set and evaluates the resulting model on the independent test set.

### 4. Cross-Validation

Stratified five-fold cross-validation is performed using the 5,232-image development set.

Each fold uses a different training and validation partition. Performance metrics are aggregated across the five folds and reported using mean and standard deviation where applicable.

This procedure provides an estimate of model performance across different development-set partitions.

### 5. Independent Test Evaluation

After the cross-validation experiments, the models are evaluated on the separate 624-image test set.

The independent test set is not used for model fitting or threshold selection.

This evaluation provides a separate assessment of classification performance on previously held-out images.

---

## Main Notebook: Evaluation Components

### 1. Classification Performance

The main evaluation includes:

- Accuracy
- Precision
- Recall (Sensitivity)
- Specificity
- F1-score
- Macro-F1
- Weighted-F1
- AUC-ROC

Confusion matrices are also used to examine true positives, true negatives, false positives, and false negatives.

### 2. Additional Classification Metrics

The comprehensive evaluation includes additional metrics:

- Balanced Accuracy
- Matthews Correlation Coefficient (MCC)
- Negative Predictive Value (NPV)
- Average Precision (AP)

These metrics provide complementary perspectives on model performance, particularly under class imbalance.

**Note:** Average Precision is reported as AP. It should not automatically be described as a trapezoidal area-under-the-precision–recall-curve calculation.

### 3. Decision-Threshold Analysis

The notebook investigates classification performance at different decision thresholds.

The analysis includes:

- Threshold selection using out-of-fold prediction probabilities.
- Comparisons at matched sensitivity operating points.
- Comparisons at matched specificity operating points.
- Changes in false-positive and false-negative counts.
- ROC curves with selected operating points.
- Confidence intervals for sensitivity and specificity.
- Paired statistical comparisons.

Threshold selection is conducted using development-set out-of-fold predictions rather than optimizing directly on the independent test set.

This analysis is particularly relevant to screening-oriented applications, where the trade-off between missed pneumonia cases and false-positive classifications must be considered.

### 4. Probability Calibration

The comprehensive evaluation also examines the reliability of predicted probabilities.

The calibration analysis includes:

- Calibration curves.
- Brier score.
- Expected Calibration Error (ECE).

ECE is calculated using 10 bins in the implemented evaluation.

These analyses complement classification metrics by examining whether predicted probabilities correspond to observed outcomes.

### 5. Explainable AI — Grad-CAM

Grad-CAM is used to visualize image regions contributing to the predictions of convolution-based models.

The implementation covers:

- CNN (ResNet18).
- Hybrid CNN–Mamba.

Representative examples are examined across prediction categories:

- True Positive (TP).
- True Negative (TN).
- False Positive (FP).
- False Negative (FN).

Grad-CAM is not applied to the Mamba-only model because its architecture does not provide the convolutional feature maps required by the implemented Grad-CAM procedure.

The heatmaps provide a visual indication of regions influencing model predictions. They do not independently establish clinical validity or prove that the models identify clinically meaningful abnormalities. Clinical interpretation would require additional validation, including assessment by qualified radiologists.

### 6. Computational Efficiency

The main notebook evaluates computational characteristics beyond training duration.

The benchmark includes:

- Total model parameters.
- Model size.
- Inference latency.
- Throughput.
- Peak GPU memory consumption.

The inference benchmark uses a batch size of 1, a 224 × 224 input, 10 warm-up iterations, and 50 repeated measurements.

FLOPs/MACs are not included in the reported benchmark because the profiling dependency and compatibility requirements were not satisfied in the executed environment.

Peak GPU memory in this benchmark refers to inference memory consumption, not training memory.

---

## Main Notebook: Independent Test Results

The following table summarizes the results from the comprehensive evaluation notebook at the default classification threshold.

| Metric | CNN (ResNet18) | Mamba | Hybrid CNN–Mamba |
|---|---:|---:|---:|
| Accuracy | 0.9231 | 0.8237 | 0.9022 |
| Precision | 0.8940 | 0.7917 | 0.8664 |
| Recall | 0.9949 | 0.9744 | 0.9974 |
| F1-score | 0.9417 | 0.8736 | 0.9273 |
| Specificity | 0.8034 | 0.5726 | 0.7436 |
| AUC-ROC | 0.9861 | 0.9468 | 0.9712 |
| Macro-F1 | 0.9143 | 0.7913 | 0.8891 |
| Weighted-F1 | 0.9211 | 0.8119 | 0.8986 |

### Confusion Matrix Results

| Model | TP | TN | FP | FN |
|---|---:|---:|---:|---:|
| CNN (ResNet18) | 388 | 188 | 46 | 2 |
| Mamba | 380 | 134 | 100 | 10 |
| Hybrid CNN–Mamba | 389 | 174 | 60 | 1 |

### Additional Metrics

| Metric | CNN (ResNet18) | Mamba | Hybrid CNN–Mamba |
|---|---:|---:|---:|
| Balanced Accuracy | 0.8991 | 0.7735 | 0.8705 |
| MCC | 0.8398 | 0.6285 | 0.7986 |
| NPV | 0.9895 | 0.9306 | 0.9943 |
| Average Precision | 0.9904 | 0.9674 | 0.9683 |

### Calibration Results

| Metric | CNN (ResNet18) | Mamba | Hybrid CNN–Mamba |
|---|---:|---:|---:|
| Brier Score | 0.0631 | 0.1594 | 0.0873 |
| ECE | 0.0734 | 0.1615 | 0.0953 |

### Computational Efficiency Results

| Metric | CNN (ResNet18) | Mamba | Hybrid CNN–Mamba |
|---|---:|---:|---:|
| Total Parameters | 11,171,266 | 993,283 | 12,178,114 |
| Model Size (MB) | 42.691 | 3.799 | 46.538 |
| Inference Latency (ms/image) | 3.574 | 5.199 | 6.077 |
| Throughput (images/s) | 279.802 | 192.343 | 164.542 |
| Peak GPU Memory (MB) | 231.754 | 246.015 | 231.754 |

### Interpretation

The independent test results show that ResNet18 achieved the highest accuracy, F1-score, AUC-ROC, balanced accuracy, MCC, and Average Precision among the three models.

The Hybrid CNN–Mamba model achieved the highest recall and NPV, with one false-negative prediction. However, it also produced more false positives than ResNet18 and therefore achieved lower specificity.

The Mamba-only model had the smallest parameter count and model size, but its classification performance was lower than the other two models.

In the computational benchmark, ResNet18 achieved the lowest inference latency and highest throughput. The hybrid model did not demonstrate an inference-efficiency advantage under the evaluated configuration.

These findings indicate that the addition of Mamba did not produce a consistent improvement over the pretrained CNN baseline in this experiment.

---

## Supplementary Notebook: Ablation and Hyperparameter Study

The supplementary notebook extends the main experiment through additional investigations of model configurations.

Its role is to examine selected components and hyperparameter settings rather than replace the primary comparative evaluation.

The supplementary study should be considered separately from the main notebook because its experimental objective is different:

| Main Notebook | Supplementary Notebook |
|---|---|
| Compares CNN, Mamba, and Hybrid CNN–Mamba | Investigates selected model components and configurations |
| Focuses on the primary experimental protocol | Focuses on supplementary experiments |
| Includes cross-validation and independent test evaluation | Examines the selected ablation and hyperparameter configurations |
| Reports classification, calibration, explainability, and efficiency results | Provides additional evidence about the evaluated configurations |

The specific configurations, parameter values, and numerical findings should be taken directly from the supplementary notebook outputs.

---

## Experimental Environment

The main experiments were conducted using the following environment:

| Component | Configuration |
|---|---|
| Platform | Google Colab |
| GPU | NVIDIA Tesla T4 |
| Deep learning framework | PyTorch |
| PyTorch version | 2.11.0 |
| CUDA version | 12.8 |
| Input resolution | 224 × 224 |
| Batch size | 32 |
| Random seed | 42 |

The Mamba implementation is custom-built for the experiment rather than relying on the `mamba-ssm` package.

---

## Limitations

Several limitations should be considered when interpreting the experimental findings:

1. **Single dataset:** The experiments use PneumoniaMNIST, and external validation on independent datasets has not been conducted.
2. **Binary classification:** The study focuses on Normal versus Pneumonia classification and does not address multiple pulmonary diseases.
3. **Class imbalance:** The development and test sets have different class proportions, which may affect the interpretation of performance metrics.
4. **Pretraining differences:** ResNet18 and the hybrid model use ImageNet-pretrained CNN features, whereas the Mamba-only model is trained from scratch.
5. **Interpretability scope:** Grad-CAM is implemented for CNN-based architectures, and the resulting visualizations have not been clinically validated by radiologists.
6. **Computational profiling:** FLOPs/MACs are not reported in the executed benchmark.
7. **Clinical applicability:** The models are research prototypes and should not be considered diagnostic systems.
8. **Experimental scope:** The main comparison uses selected configurations. The supplementary ablation and hyperparameter experiments provide additional analysis but do not automatically establish that every possible architectural or training component has been exhaustively optimized.

---

## Reproducibility

To reproduce the experiments:

1. Open the main notebook in Google Colab.
2. Ensure that the required dataset and dependencies are available.
3. Execute the notebook cells in their intended order.
4. Allow the model training and five-fold cross-validation procedures to complete.
5. Review the generated evaluation outputs, including metrics, confusion matrices, plots, and benchmark results.
6. Open the supplementary ablation and hyperparameter notebook to examine the additional experiments.

For reproducibility, retain the specified dataset split, random seed, model configuration, and training settings.

---

## Conclusion

This repository provides a comparative investigation of CNN, Mamba-only, and Hybrid CNN–Mamba architectures for binary pneumonia classification using PneumoniaMNIST.

The main experiment evaluates classification performance through five-fold cross-validation and independent testing, supported by additional analyses of decision thresholds, probability calibration, Grad-CAM explainability, and computational efficiency.

The supplementary notebook extends the investigation through ablation and hyperparameter experiments.

Overall, the results demonstrate that the pretrained ResNet18 baseline achieved the strongest overall performance under the evaluated experimental protocol. Although the Hybrid CNN–Mamba model achieved high sensitivity, it did not consistently outperform the CNN baseline and incurred higher inference latency.

The findings emphasize the importance of evaluating hybrid architectures not only in terms of classification performance but also in terms of error distribution, probability reliability, interpretability, and computational cost.

---

## Disclaimer

This repository is intended for academic and research purposes only. The implemented models are experimental classification systems and are not intended to replace professional medical judgment, radiological assessment, or clinical diagnosis.
