# MarketMicrostructureML

![Automated Tests](https://github.com/swastikad-kgp/MarketMicrostructureML/actions/workflows/tests.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11-orange)
![Dataset](https://img.shields.io/badge/Dataset-FI--2010-blue)

A machine learning research project investigating short-term
price movement prediction using limit order book data.

The project compares classical machine learning algorithms
with temporal deep learning architectures and investigates
the effects of class imbalance, order book depth, prediction
horizon and model confidence on predictive performance.

## Overview

Limit order books represent the supply and demand of a
financial asset through outstanding buy and sell orders
at different price levels.

This project investigates whether the structure and temporal
evolution of the order book contain useful information
about future mid-price movements.

The prediction problem is formulated as a three-class
classification task:

- Upward price movement
- Stable price
- Downward price movement

## Project Objectives

- Predict short-term price movements from order book data.
- Compare classical and deep learning approaches.
- Investigate the effects of class imbalance.
- Analyse feature importance across order book depth.
- Study temporal dependencies in market microstructure.
- Evaluate performance across multiple prediction horizons.
- Investigate prediction confidence and probability calibration.

## Dataset

The project uses the FI-2010 limit order book benchmark
dataset containing financial market observations from
five stocks traded on the Helsinki Stock Exchange.

The experiments use the NoAuction, ZScore dataset variant.

### Dataset Source

- Dataset: FI-2010, Ntakaris et al.
- Official dataset: https://etsin.fairdata.fi/dataset/73eb48d7-4dbc-4a10-a52a-da745b47a649
- Original paper: https://doi.org/10.1002/for.2543

The original dataset is not redistributed in this repository.
Trained model artifacts and experimental results are provided
to support reproducibility.

- Dataset license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Rights holder: BigDataFinance

This project uses the first 40 order book features from the
NoAuction ZScore dataset, with sliding-window preprocessing
and zero-based class labels for model training.

### Input Features

Each observation contains 40 selected order book features:

- 10 ask prices
- 10 ask volumes
- 10 bid prices
- 10 bid volumes

The deep learning models receive sequences of 100
consecutive order book observations.

### Dataset Splits

| Split | Dataset | Observations |
|---|---|---:|
| Training | Train CF_7 | 254,750 |
| Validation | Test CF_7 | 55,478 |
| Testing | Test CF_8 | 52,172 |

After sequence construction, the test set contains
52,073 aligned evaluation samples.

### Prediction Horizons

Models are evaluated at five event-based prediction horizons:

- 10 events
- 20 events
- 30 events
- 50 events
- 100 events

These horizons represent market events rather than
fixed intervals of physical time.

## Methodology

```mermaid
flowchart TD
    A[Limit Order Book Dataset] --> B[Feature and Label Extraction]
    B --> C[Classical ML Pipeline]
    B --> D[Temporal Sequence Construction]
    C --> E[Logistic Regression]
    C --> F[XGBoost]
    D --> G[LSTM]
    D --> H[CNN-LSTM]
    E --> I[Model Evaluation]
    F --> I
    G --> I
    H --> I
    I --> J[Performance Comparison]
    I --> K[Confidence and Calibration]
    I --> L[Multi-Horizon Analysis]
```

## Models

### Classical Machine Learning

- Majority-class dummy classifier
- Logistic regression
- Class-balanced logistic regression
- XGBoost
- Class-balanced XGBoost

These models operate on individual order book snapshots.

### Long Short-Term Memory Network

The LSTM model learns temporal dependencies across
sequences of order book observations.

Architecture:

- Input: 100 x 40
- Two LSTM layers
- Hidden dimension: 64
- Dropout: 0.2
- Fully connected classification layer
- Output: 3 classes

Trainable parameters: 60,611

### CNN-LSTM

The CNN-LSTM combines convolutional feature extraction
with recurrent temporal modelling.

Convolutional layers learn relationships among order
book features, while LSTM layers model their evolution
across successive observations.

```mermaid
flowchart TD
    A["Input: 100 snapshots × 40 features"]
    B["Reshape: B × 1 × 100 × 40"]
    C["Conv2D: 16 channels, kernel 1×2<br/>B × 16 × 100 × 20"]
    D["Conv2D: 32 channels, kernel 1×2<br/>B × 32 × 100 × 10"]
    E["Temporal Conv2D: kernel 3×1<br/>B × 32 × 100 × 10"]
    F["Feature aggregation: kernel 1×10<br/>B × 64 × 100 × 1"]
    G["Reshape: B × 100 × 64"]
    H["Two-layer LSTM<br/>Hidden size: 64"]
    I["Final time step + Dropout 0.2"]
    J["Linear layer: 64 → 3"]
    K["Softmax during inference"]
    L["Up / Stationary / Down"]

    A --> B --> C --> D --> E --> F --> G --> H --> I --> J --> K --> L

    classDef input fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef conv fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef recurrent fill:#ede9fe,stroke:#7c3aed,color:#3b0764
    classDef output fill:#ffedd5,stroke:#ea580c,color:#7c2d12

    class A,B input
    class C,D,E,F conv
    class G,H,I recurrent
    class J,K,L output
```

Each convolutional layer is followed by batch normalization
and LeakyReLU activation (negative slope = 0.01).

B denotes the batch size. The model contains 91,795
trainable parameters.

Trainable parameters: 91,795

## Mathematical Formulation

Given a sequence of order book observations:

$$
X_t = [x_{t-99}, \ldots, x_t]
$$

where each observation belongs to a 40-dimensional
feature space, the model estimates:

$$
P(y_t = c \mid X_t)
$$

for each of the three price movement classes.

The output logits are converted into class probabilities
using the softmax function:

$$
p_c = \frac{e^{z_c}}{\sum_{j=1}^{3} e^{z_j}}
$$

Class-weighted cross-entropy is used in neural network
training to address class imbalance:

$$
L = -\frac{1}{\sum_i w_{y_i}}
\sum_{i=1}^{N} w_{y_i}\log p_{i,y_i}
$$

Model selection is based on validation Macro F1.

## Experimental Results

### Model Comparison

Results on 52,073 aligned test samples at the
10-event prediction horizon:

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Dummy classifier | 70.36% | 0.2753 |
| Logistic regression | 70.39% | 0.2803 |
| Balanced logistic regression | 47.70% | 0.3897 |
| XGBoost | 70.61% | 0.3390 |
| Balanced XGBoost | 49.17% | 0.4130 |
| LSTM | 74.38% | 0.6417 |
| CNN-LSTM | **80.01%** | **0.7156** |

![Model Comparison](results/test_model_comparison.png)

The CNN-LSTM achieves the highest test Macro F1
among the evaluated models.

Macro F1 is particularly important because accuracy
alone can conceal poor performance on minority classes.

## Training Analysis

### LSTM

![LSTM Loss](results/lstm_loss.png)

![LSTM Performance](results/lstm_performance.png)

### CNN-LSTM

![CNN-LSTM Loss](results/cnn_lstm_loss.png)

![CNN-LSTM Performance](results/cnn_lstm_performance.png)

## Feature Importance

XGBoost feature importance is used to investigate
the contribution of individual order book features
and different depth levels.

![Feature Importance](results/feature_importance.png)

![Depth Importance](results/depth_importance.png)

Feature importance reflects model-specific predictive
contributions and should not be interpreted as evidence
of causal relationships.

## Multi-Horizon Prediction

The CNN-LSTM architecture is trained and evaluated
separately for each prediction horizon.

| Horizon | Test Accuracy | Macro F1 |
|---|---:|---:|
| 10 | 80.01% | 0.7156 |
| 20 | 72.18% | 0.6504 |
| 30 | 74.59% | 0.7100 |
| 50 | 78.46% | 0.7696 |
| 100 | 78.08% | 0.7800 |

![Horizon Comparison](results/horizon_comparison.png)

Class distributions vary across prediction horizons.
Consequently, majority-class baselines are also
considered when comparing performance.

## Confidence Analysis

The maximum predicted class probability is used
as a confidence score.

Predictions below a selected confidence threshold
can be excluded to investigate the trade-off
between accuracy and prediction coverage.

| Confidence Threshold | Coverage | Accuracy |
|---|---:|---:|
| 0.00 | 100.00% | 80.01% |
| 0.50 | 90.65% | 83.27% |
| 0.60 | 77.11% | 87.13% |
| 0.70 | 57.04% | 91.50% |
| 0.80 | 38.11% | 93.44% |
| 0.90 | 20.88% | 94.62% |
| 0.95 | 12.23% | 95.37% |

![Confidence Analysis](results/confidence_analysis.png)

![Confidence Distribution](results/confidence_distribution.png)

Higher confidence thresholds improve accuracy on the
retained subset but reduce the number of predictions.

These results are descriptive test-set analyses,
not independently validated threshold-selection rules.

## Probability Calibration

Probability calibration investigates whether model
confidence corresponds to observed prediction accuracy.

| Metric | Value |
|---|---:|
| Expected Calibration Error | 0.068986 |
| Multiclass Brier Score | 0.305609 |
| Negative Log Likelihood | 0.562064 |

![Reliability Diagram](results/reliability_diagram.png)

## Dataset Integrity Audit

An exact snapshot hash comparison was performed
across the three dataset splits.

| Comparison | Shared Unique Hashes |
|---|---:|
| Training vs Validation | 0 |
| Training vs Testing | 0 |
| Validation vs Testing | 0 |

No shared feature snapshot hashes were detected.

This diagnostic does not establish the complete
absence of temporal or preprocessing leakage.

## Repository Structure

```text
MarketMicrostructureML/
|
|-- src/
|   |-- data_loader.py
|   |-- inspect_data.py
|   |-- train_baseline.py
|   |-- train_xgboost.py
|   |-- feature_importance.py
|   |-- sequence_dataset.py
|   |-- lstm_model.py
|   |-- train_lstm.py
|   |-- cnn_lstm_model.py
|   |-- train_cnn_lstm.py
|   |-- evaluate_models.py
|   |-- evaluate_horizons.py
|   |-- confidence_analysis.py
|   |-- calibration_analysis.py
|   |-- audit_dataset.py
|
|-- tests/
|   |-- test_sequence_dataset.py
|   |-- test_models.py
|
|-- models/
|-- results/
|-- data/
|-- notebooks/
|-- requirements.txt
|-- requirements-full.txt
|-- .gitignore
|-- README.md
```

## Installation

Python 3.12 is recommended to reproduce the
original experimental environment.

Create a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the main dependencies:

```powershell
python -m pip install -r requirements.txt
```

Install PyTorch separately using the appropriate
CPU or CUDA installation instructions from:

https://pytorch.org/get-started/locally/

The original experiments used:

- Python 3.12.10
- PyTorch 2.11.0+cu128
- CUDA 12.8
- NVIDIA GeForce RTX 3050 Laptop GPU (6 GB)

The XGBoost training configuration uses CUDA.
CPU-only environments require changing its device
configuration to CPU.

## Dataset Configuration

Download the FI-2010 benchmark dataset from its
original distribution source.

The raw dataset is not included in this repository.

The required files are:

```text
Train_Dst_NoAuction_ZScore_CF_7.txt
Test_Dst_NoAuction_ZScore_CF_7.txt
Test_Dst_NoAuction_ZScore_CF_8.txt
```

By default, the data loader searches for these files
in the MLDatasets directory inside the user's home folder.

Alternatively, configure a custom dataset directory:

```powershell
$env:LOB_DATA_DIR = "C:\path\to\dataset"
```

## Reproducing the Experiments

Run all commands from the repository root.

### Classical Models

```powershell
python src/train_baseline.py
python src/train_xgboost.py
python src/feature_importance.py
```

### Deep Learning Models

```powershell
python src/train_lstm.py
python src/train_cnn_lstm.py
```

### Additional Prediction Horizons

```powershell
foreach ($h in 1,2,3,4) {
    python src/train_cnn_lstm.py --horizon $h
    if ($LASTEXITCODE -ne 0) { break }
}
```

### Evaluation and Analysis

```powershell
python src/evaluate_models.py
python src/evaluate_horizons.py
python src/confidence_analysis.py
python src/calibration_analysis.py
python src/audit_dataset.py
```

## Testing

Run the automated test suite:

```powershell
python -m unittest discover -s tests -v
```

The project contains 15 automated tests covering:

- Sequence construction
- Feature dimensions
- Label alignment
- Invalid input handling
- Neural network output dimensions
- Numerical stability
- Probability normalization
- Gradient computation
- Parameter updates
- Trained checkpoint compatibility

All 15 tests passed in the original development environment.

Checkpoint-loading tests require the trained model files.

## Limitations

- The experiments use a single historical benchmark dataset.
- Stock and trading-session boundaries within the
  supplied arrays have not been independently verified.
  Some temporal windows may cross these boundaries.
- The original dataset normalization procedure has
  not been independently audited.
- Exact snapshot overlap checks cannot rule out
  all forms of data leakage.
- The classical models receive individual snapshots,
  whereas temporal models receive 100 observations.
  Their input information is therefore not identical.
- Prediction accuracy does not establish trading profitability.
- Transaction costs, slippage, execution latency and
  market impact are not incorporated.
- Confidence threshold results are descriptive and
  have not been validated on a further independent dataset.
- The project is a research prototype rather than
  a production trading system.

## Future Work

- Boundary-aware temporal sequence construction
- Walk-forward evaluation
- Cross-stock generalization
- Engineered microstructure features
- Order book imbalance and microprice analysis
- Alternative temporal architectures
- Probability recalibration
- Transaction-cost-aware strategy evaluation
- Integration with an order book simulation engine

## References

Ntakaris, A., Magris, M., Kanniainen, J.,
Gabbouj, M., and Iosifidis, A. (2018).

Benchmark Dataset for Mid-Price Forecasting of Limit
Order Book Data with Machine Learning Methods.

Journal of Forecasting.

Zhang, Z., Zohren, S., and Roberts, S. (2019).

DeepLOB: Deep Convolutional Neural Networks for
Limit Order Books.

IEEE Transactions on Signal Processing.

The CNN-LSTM implemented in this project is a custom
simplified architecture inspired by convolutional and
recurrent approaches to limit order book modelling,
rather than an exact reproduction of DeepLOB.


## Pretrained Model Inference

Run a demonstration using the included trained checkpoints:

```bash
python src/inference_demo.py
```

Select a different prediction horizon:

```bash
python src/inference_demo.py --horizon 100
```

Supply a custom NumPy input:

```bash
python src/inference_demo.py --input sample.npy
```

Custom inputs must contain 100 consecutive order book snapshots
with 40 features each, using the same feature ordering and
normalization convention as the training dataset.

The default demonstration uses synthetic input to verify
checkpoint loading and inference functionality. Its predictions
are not intended as trading signals.

## License

The project source code is licensed under the [MIT License](LICENSE).

The FI-2010 dataset is separately licensed under CC BY 4.0.
See the Dataset section for attribution and source information.

## Author

Swastika Dash

Indian Institute of Technology Kharagpur

A personal research and learning project exploring machine learning,
quantitative finance and market microstructure through experimental
modelling and empirical evaluation.
