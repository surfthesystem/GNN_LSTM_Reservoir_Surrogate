#!/usr/bin/env python3
"""
CORRECTED evaluation script for Phase 6 model on test set.
FIX: Uses training normalization statistics for test set.
"""

import torch
import numpy as np
from pathlib import Path
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score, mean_absolute_percentage_error
import sys
sys.path.append('/home/vanlaer_ca/surrogate-modelling-1')

from surrogate_modelling.models.surrogate import GNN_LSTM_Surrogate
from surrogate_modelling.data.simple_dataset import SimpleReservoirDataset, collate_batch
from torch.utils.data import DataLoader
from tqdm import tqdm

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def load_model(checkpoint_path, device):
    """Load the trained Phase 6 model."""
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model = GNN_LSTM_Surrogate(
        num_producers=24,
        producer_node_dim=12,
        injector_node_dim=10,
        edge_dim=10,
        gnn_hidden_dim=128,
        gnn_num_layers=3,
        lstm_hidden_dim=256,
        lstm_num_layers=2,
        use_perwell_architecture=True,
        gnn_dropout=0.2,
        lstm_dropout=0.2,
    ).to(device)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"✓ Loaded model from {checkpoint_path}")
    print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"  Val R²: {checkpoint.get('val_r2', {})}")

    return model


def evaluate_on_test_set(model, test_loader, device):
    """Run inference on test set and collect all predictions."""
    model.eval()

    all_oil_preds = []
    all_oil_targets = []
    all_water_preds = []
    all_water_targets = []
    scenario_results = []

    print("\n🔍 Running inference on test set...")

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(test_loader, desc="Inference")):
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}

            # Get predictions
            outputs = model(batch)

            oil_pred = outputs['oil_rates'].cpu()
            water_pred = outputs['water_rates'].cpu()
            oil_target = batch['target_oil_rate'].cpu()
            water_target = batch['target_water_rate'].cpu()

            # Transform back from log space
            oil_pred_orig = torch.expm1(oil_pred).numpy()
            oil_target_orig = torch.expm1(oil_target).numpy()
            water_pred_orig = torch.expm1(water_pred).numpy()
            water_target_orig = torch.expm1(water_target).numpy()

            # Store for overall metrics
            all_oil_preds.append(oil_pred_orig)
            all_oil_targets.append(oil_target_orig)
            all_water_preds.append(water_pred_orig)
            all_water_targets.append(water_target_orig)

            # Store per-scenario results
            for i in range(oil_pred_orig.shape[0]):
                scenario_results.append({
                    'scenario_idx': batch_idx * test_loader.batch_size + i,
                    'oil_pred': oil_pred_orig[i],
                    'oil_target': oil_target_orig[i],
                    'water_pred': water_pred_orig[i],
                    'water_target': water_target_orig[i],
                })

    return scenario_results, all_oil_preds, all_oil_targets, all_water_preds, all_water_targets


def compute_metrics_per_scenario(scenario_results):
    """Compute R² and MAPE for each scenario."""
    scenario_metrics = []

    for result in scenario_results:
        # Flatten predictions and targets
        oil_pred = result['oil_pred'].flatten()
        oil_target = result['oil_target'].flatten()
        water_pred = result['water_pred'].flatten()
        water_target = result['water_target'].flatten()

        # Compute R²
        oil_r2 = r2_score(oil_target, oil_pred)
        water_r2 = r2_score(water_target, water_pred)

        # Compute MAPE (avoiding division by zero)
        oil_mape = mean_absolute_percentage_error(
            oil_target[oil_target > 1e-6],
            oil_pred[oil_target > 1e-6]
        ) * 100

        water_mape = mean_absolute_percentage_error(
            water_target[water_target > 1e-6],
            water_pred[water_target > 1e-6]
        ) * 100 if np.any(water_target > 1e-6) else 0

        scenario_metrics.append({
            'scenario_idx': result['scenario_idx'],
            'oil_r2': oil_r2,
            'water_r2': water_r2,
            'oil_mape': oil_mape,
            'water_mape': water_mape,
        })

    return scenario_metrics


def compute_metrics_per_well(all_oil_preds, all_oil_targets, all_water_preds, all_water_targets):
    """Compute R² and MAPE for each well across all scenarios."""
    # Handle variable sequence lengths by collecting all data per well
    num_wells = all_oil_preds[0].shape[2]  # Get number of wells from first batch
    well_metrics = []

    for well_idx in range(num_wells):
        # Get data for this well, handling variable sequence lengths
        oil_pred_well = []
        oil_target_well = []
        water_pred_well = []
        water_target_well = []

        for oil_p, oil_t, water_p, water_t in zip(all_oil_preds, all_oil_targets,
                                                   all_water_preds, all_water_targets):
            oil_pred_well.append(oil_p[:, :, well_idx].flatten())
            oil_target_well.append(oil_t[:, :, well_idx].flatten())
            water_pred_well.append(water_p[:, :, well_idx].flatten())
            water_target_well.append(water_t[:, :, well_idx].flatten())

        oil_pred_well = np.concatenate(oil_pred_well)
        oil_target_well = np.concatenate(oil_target_well)
        water_pred_well = np.concatenate(water_pred_well)
        water_target_well = np.concatenate(water_target_well)

        # Compute R²
        oil_r2 = r2_score(oil_target_well, oil_pred_well)
        water_r2 = r2_score(water_target_well, water_pred_well)

        # Compute MAPE (handle wells with no production)
        oil_mask = oil_target_well > 1e-6
        oil_mape = mean_absolute_percentage_error(
            oil_target_well[oil_mask],
            oil_pred_well[oil_mask]
        ) * 100 if np.any(oil_mask) else 0

        water_mask = water_target_well > 1e-6
        water_mape = mean_absolute_percentage_error(
            water_target_well[water_mask],
            water_pred_well[water_mask]
        ) * 100 if np.any(water_mask) else 0

        well_metrics.append({
            'well_idx': well_idx,
            'oil_r2': oil_r2,
            'water_r2': water_r2,
            'oil_mape': oil_mape,
            'water_mape': water_mape,
        })

    return well_metrics


def main():
    """Main evaluation function with CORRECTED normalization."""
    # Configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    print("\n" + "="*60)
    print("CORRECTED EVALUATION - Using Training Normalization Stats")
    print("="*60)

    # Paths
    model_path = Path('results/ml_experiments/phase6_hybrid_loss/best_model.pth')
    output_dir = Path('results/ml_experiments/phase6_hybrid_loss/test_evaluation_corrected')
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    model = load_model(model_path, device)

    # Load test data
    print("\n📊 Loading data...")
    graph_data = np.load('ml/data/preprocessed/graph_data.npz')

    with open('ml/data/preprocessed/scenario_list.txt', 'r') as f:
        scenario_paths = [line.strip() for line in f]

    # Split to get train and test sets
    num_train = int(len(scenario_paths) * 0.7)
    num_val = int(len(scenario_paths) * 0.15)
    train_scenarios = scenario_paths[:num_train]
    test_scenarios = scenario_paths[num_train + num_val:]

    print(f"Total scenarios: {len(scenario_paths)}")
    print(f"Train set: {len(train_scenarios)} scenarios")
    print(f"Test set: {len(test_scenarios)} scenarios")

    # CRITICAL FIX: Get normalization stats from training data
    print("\n🔧 Computing normalization statistics from TRAINING data...")
    train_dataset = SimpleReservoirDataset(
        scenario_paths=train_scenarios,
        graph_data=graph_data,
        normalize=True
    )
    train_norm_stats = train_dataset.normalization_stats

    print("\n✅ Using training normalization stats for test dataset")

    # Create test dataset WITH TRAINING NORMALIZATION STATS
    test_dataset = SimpleReservoirDataset(
        scenario_paths=test_scenarios,
        graph_data=graph_data,
        normalize=True,
        normalization_stats=train_norm_stats  # ← CRITICAL FIX!
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=8,
        shuffle=False,
        collate_fn=collate_batch,
        num_workers=4
    )

    # Run inference
    scenario_results, all_oil_preds, all_oil_targets, all_water_preds, all_water_targets = \
        evaluate_on_test_set(model, test_loader, device)

    # Compute metrics
    print("\n📈 Computing metrics...")
    scenario_metrics = compute_metrics_per_scenario(scenario_results)
    well_metrics = compute_metrics_per_well(all_oil_preds, all_oil_targets, all_water_preds, all_water_targets)

    # Overall metrics
    all_oil_preds_flat = np.concatenate([p.flatten() for p in all_oil_preds])
    all_oil_targets_flat = np.concatenate([t.flatten() for t in all_oil_targets])
    all_water_preds_flat = np.concatenate([p.flatten() for p in all_water_preds])
    all_water_targets_flat = np.concatenate([t.flatten() for t in all_water_targets])

    overall_oil_r2 = r2_score(all_oil_targets_flat, all_oil_preds_flat)
    overall_water_r2 = r2_score(all_water_targets_flat, all_water_preds_flat)

    overall_oil_mape = mean_absolute_percentage_error(
        all_oil_targets_flat[all_oil_targets_flat > 1e-6],
        all_oil_preds_flat[all_oil_targets_flat > 1e-6]
    ) * 100

    overall_water_mape = mean_absolute_percentage_error(
        all_water_targets_flat[all_water_targets_flat > 1e-6],
        all_water_preds_flat[all_water_targets_flat > 1e-6]
    ) * 100

    print("\n" + "="*60)
    print("CORRECTED TEST SET PERFORMANCE")
    print("="*60)
    print(f"Oil R²: {overall_oil_r2:.4f}")
    print(f"Water R²: {overall_water_r2:.4f}")
    print(f"Oil MAPE: {overall_oil_mape:.2f}%")
    print(f"Water MAPE: {overall_water_mape:.2f}%")
    print("="*60)

    # Save metrics
    metrics = {
        'methodology': 'CORRECTED - Using training normalization statistics',
        'overall': {
            'oil_r2': float(overall_oil_r2),
            'water_r2': float(overall_water_r2),
            'oil_mape': float(overall_oil_mape),
            'water_mape': float(overall_water_mape),
        },
        'per_scenario': scenario_metrics,
        'per_well': well_metrics,
    }

    with open(output_dir / 'test_metrics_corrected.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\n✓ Saved corrected metrics: {output_dir / 'test_metrics_corrected.json'}")

    # Save scenario and well metrics as CSV for easy analysis
    import pandas as pd

    scenario_df = pd.DataFrame(scenario_metrics)
    scenario_df.to_csv(output_dir / 'scenario_metrics_corrected.csv', index=False)

    well_df = pd.DataFrame(well_metrics)
    well_df.to_csv(output_dir / 'well_metrics_corrected.csv', index=False)

    print("\n✅ Corrected evaluation complete!")
    print(f"   Results saved to: {output_dir}")

    # Compare with original results if they exist
    original_metrics_path = Path('results/ml_experiments/phase6_hybrid_loss/test_evaluation/test_metrics.json')
    if original_metrics_path.exists():
        with open(original_metrics_path, 'r') as f:
            original_metrics = json.load(f)

        print("\n" + "="*60)
        print("COMPARISON: Original vs Corrected")
        print("="*60)
        print("           Original    Corrected    Difference")
        print("-"*50)
        orig_oil = original_metrics['overall']['oil_r2']
        orig_water = original_metrics['overall']['water_r2']
        print(f"Oil R²:    {orig_oil:.4f}      {overall_oil_r2:.4f}      {overall_oil_r2 - orig_oil:+.4f}")
        print(f"Water R²:  {orig_water:.4f}      {overall_water_r2:.4f}      {overall_water_r2 - orig_water:+.4f}")
        print("="*60)

    return metrics


if __name__ == "__main__":
    metrics = main()