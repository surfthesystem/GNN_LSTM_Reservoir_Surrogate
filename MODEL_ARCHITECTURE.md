# GNN-LSTM Surrogate Model for Reservoir Production Forecasting

## Overview

This repository contains a state-of-the-art Graph Neural Network (GNN) combined with Long Short-Term Memory (LSTM) architecture for predicting oil and water production rates in reservoir simulations. The model achieves exceptional performance with R² scores of 0.89 for oil and 0.99 for water production predictions.

## Key Innovation: Hybrid Loss Function

The breakthrough in achieving high accuracy, particularly for water production predictions, came from recognizing that **oil and water production have fundamentally different characteristics**:

### Oil Production
- Continuous and relatively smooth decline curves
- Well-behaved in log-space
- Standard MSE loss in log-space works well

### Water Production
- Exhibits breakthrough behavior (sudden onset)
- Many dry periods (zero production)
- Discontinuous and harder to predict

### Our Solution: Two-Stage Water Modeling

We developed a hybrid loss function that treats oil and water differently:

```python
# Oil: Log-space MSE (proven effective)
oil_loss = MSE(log1p(oil_pred), log1p(oil_target))

# Water: Two-stage approach
1. Classification (30% weight): Detect dry vs wet periods
2. Regression (70% weight): Predict rates only for wet periods
```

This approach improved water R² from **-0.029 (catastrophic failure) to 0.99 (near-perfect)**.

## Architecture Details

### 1. Graph Neural Network (GNN) Module
Processes spatial relationships between wells using physics-informed edge features.

**Node Features:**
- **Producers (24 wells)**: BHP, permeability, porosity, cumulative production
- **Injectors (6 wells)**: Injection rate, permeability, porosity

**Edge Features (Physics-Informed):**
- Inverse distance (1/r)
- Directional encoding (cos θ, sin θ)
- Anisotropic effective permeability
- Transmissibility
- Fracture intensity and enhancement
- Average porosity along edge

**Architecture:**
- 3 GNN layers with 128 hidden dimensions
- Graph attention mechanism
- Dropout: 0.2

### 2. LSTM Module (Per-Well Architecture)
Processes temporal dynamics independently for each well.

**Architecture:**
- 2 LSTM layers with 256 hidden dimensions
- Bidirectional: False (causal prediction)
- Per-well processing for better individualized predictions
- Dropout: 0.2

### 3. Decoder Module
Maps LSTM outputs to production rates.

**Architecture:**
- 2 fully connected layers: [256 → 128 → 64 → 2]
- Output: [oil_rate, water_rate] per well
- Activation: ReLU with dropout

## Training Configuration

### Data Split
- **Training**: 280 scenarios (70%)
- **Validation**: 60 scenarios (15%)
- **Test**: 60 scenarios (15%)

### Optimization
- **Optimizer**: Adam with weight decay 0.0001
- **Learning Rate**: 0.001 with ReduceLROnPlateau scheduler
- **Batch Size**: 8
- **Gradient Clipping**: max_norm = 1.0
- **Early Stopping**: Patience = 15 epochs

### Loss Weights
- **Oil Loss Weight**: 1.0
- **Water Loss Weight**: 1.5 (higher priority due to challenge)

## Performance Metrics

### Test Set Results (Corrected Evaluation)
```
Oil R²:    0.8853
Water R²:  0.9868
Oil MAPE:  31.77%
Water MAPE: 196.93%  (high due to many near-zero values)
```

### Per-Well Performance
- All 24 wells show positive R² for both oil and water
- Previously problematic wells (0, 1, 11, 16) now perform excellently
- Consistent performance across different reservoir scenarios

## Data Pipeline

### 1. Input Preprocessing
```python
# Log transformation for targets (handles zeros gracefully)
oil_rates_log = np.log1p(oil_rates)
water_rates_log = np.log1p(water_rates)

# Normalization using training statistics
normalized = (value - train_mean) / train_std
```

### 2. Critical: Normalization Statistics
**Important**: Always use training set statistics for validation and test sets to avoid data leakage.

### 3. Output Post-processing
```python
# Inverse log transformation
oil_rates_original = np.expm1(oil_rates_predicted)
water_rates_original = np.expm1(water_rates_predicted)
```

## File Structure

```
surrogate-modelling-1/
├── ml/
│   ├── models/
│   │   └── surrogate.py          # GNN-LSTM model architecture
│   ├── losses/
│   │   └── hybrid_loss.py        # Hybrid loss implementation
│   ├── data/
│   │   ├── simple_dataset.py     # Dataset with edge features
│   │   └── edge_features.py      # Physics-based edge computations
│   └── scripts/
│       ├── train.py              # Main training script
│       └── evaluate_phase6.py    # Evaluation script
├── config.yaml                   # Model configuration
└── results/
    └── ml_experiments/
        └── final_model/          # Trained model and results
```

## Usage

### Training
```bash
cd /home/vanlaer_ca/surrogate-modelling-1
python ml/scripts/train.py
```

### Evaluation
```bash
python ml/scripts/evaluate_phase6.py
```

### Key Configuration (config.yaml)
```yaml
loss:
  type: 'hybrid'
  oil:
    use_log_space: true
    weight: 1.0
  water:
    type: 'two_stage'
    weight: 1.5
    classification:
      weight: 0.3
      breakthrough_threshold: 1.0
    regression:
      weight: 0.7
      loss_type: 'huber'
```

## Why This Approach Works

### 1. Physics-Informed Features
The edge features capture actual reservoir physics (permeability, transmissibility, fractures) rather than just geometric relationships.

### 2. Per-Well LSTM Processing
Each well has unique characteristics. Processing them independently allows the model to learn well-specific patterns.

### 3. Hybrid Loss Function
Recognizing that water behaves differently from oil and treating it accordingly was the key breakthrough.

### 4. Log-Space Transformations
Oil and water rates span multiple orders of magnitude. Log-space helps the model handle this range effectively.

## Key Lessons Learned

1. **Domain Knowledge Matters**: Understanding that water breakthrough is fundamentally different from oil decline led to the hybrid approach.

2. **Start Simple, Then Specialize**: We started with uniform MSE loss, identified the water prediction issue, then developed a targeted solution.

3. **Data Leakage is Subtle**: Even using test set normalization statistics can inflate results. Always use training statistics.

4. **Debugging Negative R²**: When R² is negative, predictions are worse than using the mean. This usually indicates a systematic issue, not just poor performance.

## Future Improvements

1. **Ensemble Methods**: Combine multiple models for uncertainty quantification
2. **Attention Mechanisms**: Add temporal attention to capture long-range dependencies
3. **Multi-Task Learning**: Jointly predict pressure, saturation, and rates
4. **Transfer Learning**: Fine-tune for specific field conditions

## Citation

If you use this model, please cite:
```
GNN-LSTM Surrogate Model for Reservoir Simulation
Developed using hybrid loss functions for improved water breakthrough prediction
2024
```

## Requirements

- PyTorch >= 1.12.0
- NumPy >= 1.21.0
- scikit-learn >= 1.0.0
- tqdm
- matplotlib (for visualization)

## Contact

For questions about the implementation or methodology, please refer to the technical documentation or create an issue in the repository.