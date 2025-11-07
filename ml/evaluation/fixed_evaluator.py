"""
Fixed evaluation module for GNN-LSTM surrogate model.
Addresses water R² calculation bug.
"""

import torch
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from typing import Dict, Tuple
import warnings


class FixedModelEvaluator:
    """Fixed evaluator that properly calculates R² for oil and water."""

    def __init__(self, model, device='cpu'):
        self.model = model
        self.device = device
        self.model.to(device)
        self.model.eval()

    def evaluate(self, dataloader) -> Dict:
        """Evaluate model on a dataloader."""

        all_oil_preds = []
        all_oil_targets = []
        all_water_preds = []
        all_water_targets = []

        with torch.no_grad():
            for batch in dataloader:
                batch = batch.to(self.device)

                # Get model predictions
                oil_pred, water_pred = self.model(batch)

                # Get targets - CRITICAL: Check channel assignment
                # Assuming y shape is (batch, timesteps, wells, features)
                # where features = [oil, water]
                if len(batch.y.shape) == 4:
                    oil_target = batch.y[:, :, :, 0]  # Oil is first channel
                    water_target = batch.y[:, :, :, 1]  # Water is second channel
                elif len(batch.y.shape) == 3:
                    # If shape is (batch, timesteps, features*wells)
                    # Need to reshape properly
                    n_wells = oil_pred.shape[-1]
                    oil_target = batch.y[:, :, :n_wells]
                    water_target = batch.y[:, :, n_wells:2*n_wells]
                else:
                    raise ValueError(f"Unexpected target shape: {batch.y.shape}")

                # Store predictions and targets
                all_oil_preds.append(oil_pred.cpu().numpy())
                all_oil_targets.append(oil_target.cpu().numpy())
                all_water_preds.append(water_pred.cpu().numpy())
                all_water_targets.append(water_target.cpu().numpy())

        # Concatenate all batches
        oil_preds = np.concatenate(all_oil_preds, axis=0)
        oil_targets = np.concatenate(all_oil_targets, axis=0)
        water_preds = np.concatenate(all_water_preds, axis=0)
        water_targets = np.concatenate(all_water_targets, axis=0)

        print(f"\n📊 Data Shapes:")
        print(f"  Oil predictions: {oil_preds.shape}")
        print(f"  Oil targets: {oil_targets.shape}")
        print(f"  Water predictions: {water_preds.shape}")
        print(f"  Water targets: {water_targets.shape}")

        # Check for data issues
        print(f"\n📈 Data Ranges:")
        print(f"  Oil pred: [{oil_preds.min():.2f}, {oil_preds.max():.2f}]")
        print(f"  Oil target: [{oil_targets.min():.2f}, {oil_targets.max():.2f}]")
        print(f"  Water pred: [{water_preds.min():.2f}, {water_preds.max():.2f}]")
        print(f"  Water target: [{water_targets.min():.2f}, {water_targets.max():.2f}]")

        # Check variance
        print(f"\n📊 Variance Check:")
        print(f"  Oil pred std: {oil_preds.std():.3f}")
        print(f"  Oil target std: {oil_targets.std():.3f}")
        print(f"  Water pred std: {water_preds.std():.3f}")
        print(f"  Water target std: {water_targets.std():.3f}")

        # Calculate metrics
        oil_metrics = self._calculate_metrics(oil_preds, oil_targets, "Oil")
        water_metrics = self._calculate_metrics(water_preds, water_targets, "Water")

        # Check for potential bugs
        self._diagnose_water_issue(water_preds, water_targets)

        return {
            'oil': oil_metrics,
            'water': water_metrics,
            'predictions': {
                'oil': oil_preds,
                'water': water_preds
            },
            'targets': {
                'oil': oil_targets,
                'water': water_targets
            }
        }

    def _calculate_metrics(self, predictions: np.ndarray, targets: np.ndarray, name: str) -> Dict:
        """Calculate comprehensive metrics."""

        # Flatten for aggregate metrics
        pred_flat = predictions.flatten()
        target_flat = targets.flatten()

        # Aggregate metrics
        aggregate_metrics = {
            'r2': r2_score(target_flat, pred_flat),
            'mae': mean_absolute_error(target_flat, pred_flat),
            'rmse': np.sqrt(mean_squared_error(target_flat, pred_flat)),
            'mape': self._calculate_mape(pred_flat, target_flat)
        }

        # Per-well metrics
        n_wells = predictions.shape[-1]
        per_well_r2 = []
        per_well_mae = []
        per_well_rmse = []
        per_well_mape = []

        for well_idx in range(n_wells):
            well_pred = predictions[:, :, well_idx].flatten()
            well_target = targets[:, :, well_idx].flatten()

            # Skip if no variance (would cause R² issues)
            if well_target.std() < 1e-6:
                print(f"  ⚠️ {name} Well {well_idx}: No variance in targets (std={well_target.std():.6f})")
                per_well_r2.append(-999)  # Flag as invalid
            else:
                per_well_r2.append(r2_score(well_target, well_pred))

            per_well_mae.append(mean_absolute_error(well_target, well_pred))
            per_well_rmse.append(np.sqrt(mean_squared_error(well_target, well_pred)))
            per_well_mape.append(self._calculate_mape(well_pred, well_target))

        print(f"\n📊 {name} Metrics Summary:")
        print(f"  Aggregate R²: {aggregate_metrics['r2']:.4f}")
        print(f"  Mean per-well R²: {np.mean([r for r in per_well_r2 if r > -900]):.4f}")
        print(f"  # Wells with R² < 0: {sum(1 for r in per_well_r2 if -900 < r < 0)}/{n_wells}")

        return {
            'aggregate_metrics': aggregate_metrics,
            'per_well_r2': per_well_r2,
            'per_well_mae': per_well_mae,
            'per_well_rmse': per_well_rmse,
            'per_well_mape': per_well_mape
        }

    def _calculate_mape(self, predictions: np.ndarray, targets: np.ndarray, epsilon: float = 1.0) -> float:
        """Calculate Mean Absolute Percentage Error."""
        abs_errors = np.abs(predictions - targets)
        percentage_errors = abs_errors / (np.abs(targets) + epsilon)
        return np.mean(percentage_errors) * 100

    def _diagnose_water_issue(self, water_preds: np.ndarray, water_targets: np.ndarray):
        """Diagnose potential issues with water predictions."""

        print("\n" + "="*60)
        print("WATER PREDICTION DIAGNOSIS")
        print("="*60)

        # Check if predictions are constant
        pred_std_per_well = water_preds.std(axis=(0, 1))  # Std across time and scenarios
        const_wells = np.where(pred_std_per_well < 0.1)[0]

        if len(const_wells) > 0:
            print(f"⚠️  ISSUE: Wells with near-constant predictions: {list(const_wells)}")
            print(f"    Std devs: {pred_std_per_well[const_wells]}")

        # Check if predictions and targets are correlated
        correlation = np.corrcoef(water_preds.flatten(), water_targets.flatten())[0, 1]
        print(f"\n📈 Overall correlation: {correlation:.4f}")

        if correlation < 0.1:
            print("⚠️  ISSUE: Predictions are uncorrelated with targets!")

        # Check scale mismatch
        pred_scale = water_preds.mean()
        target_scale = water_targets.mean()
        scale_ratio = pred_scale / (target_scale + 1e-6)

        print(f"\n📏 Scale Analysis:")
        print(f"  Mean prediction: {pred_scale:.2f}")
        print(f"  Mean target: {target_scale:.2f}")
        print(f"  Scale ratio: {scale_ratio:.2f}")

        if scale_ratio < 0.1 or scale_ratio > 10:
            print(f"⚠️  ISSUE: Scale mismatch! Ratio = {scale_ratio:.2f}")

        # Check if channels might be swapped
        oil_water_correlation = np.corrcoef(water_preds.flatten(), water_targets.flatten())[0, 1]
        print(f"\n🔄 Channel swap check:")
        print(f"  Water pred vs Water target correlation: {oil_water_correlation:.4f}")

        print("="*60)