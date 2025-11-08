#!/usr/bin/env python3
"""
Training script for Phase 6: Hybrid loss for improved water R² predictions.
Uses different loss functions for oil (log-space MSE) and water (two-stage).
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
import argparse
import yaml
import json
from tqdm import tqdm
from sklearn.metrics import r2_score
import sys
import glob
sys.path.append('/home/vanlaer_ca/surrogate-modelling-1')

from surrogate_modelling.models.surrogate import GNN_LSTM_Surrogate
from surrogate_modelling.data.simple_dataset import SimpleReservoirDataset, collate_batch
from torch.utils.data import DataLoader
from surrogate_modelling.losses.loss_functions import CombinedHybridLoss


def load_config(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def train_epoch(model, train_loader, loss_fn, optimizer, device, epoch):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    oil_loss_sum = 0
    water_loss_sum = 0
    wet_fraction_sum = 0
    num_batches = 0

    pbar = tqdm(train_loader, desc=f'Epoch {epoch}')

    for batch_idx, batch in enumerate(pbar):
        # Move to device
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}

        # Forward pass
        optimizer.zero_grad()
        outputs = model(batch)

        # Get predictions and targets
        oil_pred = outputs['oil_rates']  # (batch, T, wells)
        water_pred = outputs['water_rates']  # (batch, T, wells)
        oil_target = batch['target_oil_rate']  # (batch, T, wells)
        water_target = batch['target_water_rate']  # (batch, T, wells)

        # Compute hybrid loss
        loss_dict = loss_fn(oil_pred, oil_target, water_pred, water_target)
        loss = loss_dict['total_loss']

        # Track individual losses
        oil_loss_sum += loss_dict.get('oil_loss', 0).item()
        water_loss_sum += loss_dict.get('water_total_loss', 0).item()
        wet_fraction_sum += loss_dict.get('wet_fraction', 0).item()

        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'oil': f'{loss_dict.get("oil_loss", 0):.4f}',
            'water': f'{loss_dict.get("water_total_loss", 0):.4f}',
            'wet%': f'{loss_dict.get("wet_fraction", 0):.2%}'
        })

        # Backward pass
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        # Track
        total_loss += loss.item()
        num_batches += 1

    avg_loss = total_loss / num_batches
    avg_oil_loss = oil_loss_sum / num_batches
    avg_water_loss = water_loss_sum / num_batches
    avg_wet_fraction = wet_fraction_sum / num_batches

    return avg_loss, avg_oil_loss, avg_water_loss, avg_wet_fraction


def validate(model, val_loader, loss_fn, device):
    """Validate the model."""
    model.eval()
    total_loss = 0
    num_batches = 0

    all_oil_preds = []
    all_oil_targets = []
    all_water_preds = []
    all_water_targets = []

    with torch.no_grad():
        for batch in tqdm(val_loader, desc='Validation'):
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}

            # Forward pass
            outputs = model(batch)

            oil_pred = outputs['oil_rates']
            water_pred = outputs['water_rates']
            oil_target = batch['target_oil_rate']
            water_target = batch['target_water_rate']

            # Compute loss
            loss_dict = loss_fn(oil_pred, oil_target, water_pred, water_target)
            loss = loss_dict['total_loss']

            total_loss += loss.item()
            num_batches += 1

            # Collect for R² calculation
            all_oil_preds.append(oil_pred.cpu())
            all_oil_targets.append(oil_target.cpu())
            all_water_preds.append(water_pred.cpu())
            all_water_targets.append(water_target.cpu())

    avg_loss = total_loss / num_batches

    # Compute R² scores
    r2_scores = {}
    if all_oil_preds:
        # Handle variable sequence lengths by flattening each batch first
        oil_preds_flat = []
        oil_targets_flat = []
        water_preds_flat = []
        water_targets_flat = []

        for oil_p, oil_t, water_p, water_t in zip(all_oil_preds, all_oil_targets,
                                                   all_water_preds, all_water_targets):
            # Flatten each batch individually before concatenating
            oil_preds_flat.append(oil_p.flatten())
            oil_targets_flat.append(oil_t.flatten())
            water_preds_flat.append(water_p.flatten())
            water_targets_flat.append(water_t.flatten())

        # Now concatenate the flattened tensors
        oil_preds = torch.cat(oil_preds_flat).numpy()
        oil_targets = torch.cat(oil_targets_flat).numpy()
        water_preds = torch.cat(water_preds_flat).numpy()
        water_targets = torch.cat(water_targets_flat).numpy()

        # Transform back from log space (both oil and water are in log space from the dataset)
        oil_preds = np.expm1(oil_preds)
        oil_targets = np.expm1(oil_targets)
        water_preds = np.expm1(water_preds)
        water_targets = np.expm1(water_targets)

        # Compute R²
        oil_r2 = r2_score(oil_targets, oil_preds)
        water_r2 = r2_score(water_targets, water_preds)

        r2_scores = {
            'oil_r2': oil_r2,
            'water_r2': water_r2
        }

    return avg_loss, r2_scores


def main():
    """Main training function for Phase 6."""
    # Config for Phase 6
    config = {
        'experiment_name': 'phase6_hybrid_loss',
        'batch_size': 8,
        'num_epochs': 30,
        'learning_rate': 0.001,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    }

    device = torch.device(config['device'])
    print(f"Using device: {device}")

    # Create output directory
    output_dir = Path('results/ml_experiments') / config['experiment_name']
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load preprocessed graph data
    graph_data = np.load('ml/data/preprocessed/graph_data.npz')

    # Load scenario list
    with open('ml/data/preprocessed/scenario_list.txt', 'r') as f:
        scenario_paths = [line.strip() for line in f]
    print(f"Found {len(scenario_paths)} total scenarios")

    # Split data
    num_scenarios = len(scenario_paths)
    num_train = int(num_scenarios * 0.7)
    num_val = int(num_scenarios * 0.15)

    train_scenarios = scenario_paths[:num_train]
    val_scenarios = scenario_paths[num_train:num_train + num_val]
    test_scenarios = scenario_paths[num_train + num_val:]

    print(f"Split: {len(train_scenarios)} train, {len(val_scenarios)} val, {len(test_scenarios)} test")

    # Create datasets
    train_dataset = SimpleReservoirDataset(
        scenario_paths=train_scenarios,
        graph_data=graph_data,
        normalize=True
    )

    # Get normalization stats from training set
    norm_stats = train_dataset.normalization_stats

    val_dataset = SimpleReservoirDataset(
        scenario_paths=val_scenarios,
        graph_data=graph_data,
        normalize=True,
        normalization_stats=norm_stats  # Use train stats
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        collate_fn=collate_batch,
        num_workers=4
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        collate_fn=collate_batch,
        num_workers=4
    )

    # Create model (matching Phase 5a architecture)
    model = GNN_LSTM_Surrogate(
        num_producers=24,
        producer_node_dim=12,  # With x,y coords
        injector_node_dim=10,  # With x,y coords
        edge_dim=10,
        gnn_hidden_dim=128,
        gnn_num_layers=3,
        lstm_hidden_dim=256,
        lstm_num_layers=2,
        use_perwell_architecture=True,  # Per-well LSTM
        gnn_dropout=0.2,
        lstm_dropout=0.2,
    ).to(device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Create hybrid loss function
    loss_fn = CombinedHybridLoss(
        oil_weight=1.0,
        water_weight=1.5,  # Higher weight for water
        water_breakthrough_threshold=1.0,
        water_classification_weight=0.3,
        water_regression_weight=0.7,
    )
    print(f"Using loss function: CombinedHybridLoss (two-stage water modeling)")

    # Create optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=0.0001,
    )

    # Create scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        patience=5,
        factor=0.5,
        min_lr=1e-5,
    )

    # Training loop
    best_val_loss = float('inf')
    best_water_r2 = -float('inf')
    patience_counter = 0
    training_history = []

    for epoch in range(1, config['num_epochs'] + 1):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{config['num_epochs']}")
        print(f"{'='*60}")

        # Train
        train_loss, train_oil_loss, train_water_loss, wet_frac = train_epoch(
            model, train_loader, loss_fn, optimizer, device, epoch
        )

        # Validate
        val_loss, val_r2 = validate(model, val_loader, loss_fn, device)

        # Log results
        print(f"\nTrain Loss: {train_loss:.4f} (Oil: {train_oil_loss:.4f}, Water: {train_water_loss:.4f})")
        print(f"Val Loss: {val_loss:.4f}")
        print(f"Wet Fraction: {wet_frac:.2%}")
        if val_r2:
            print(f"Val R²: Oil={val_r2['oil_r2']:.4f}, Water={val_r2['water_r2']:.4f}")

            # Check if water R² improved
            if val_r2['water_r2'] > best_water_r2:
                best_water_r2 = val_r2['water_r2']
                print(f"✨ New best Water R²: {best_water_r2:.4f}")

        # Track history
        history_entry = {
            'epoch': epoch,
            'train_loss': train_loss,
            'train_oil_loss': train_oil_loss,
            'train_water_loss': train_water_loss,
            'val_loss': val_loss,
            'wet_fraction': wet_frac,
            **val_r2
        }
        training_history.append(history_entry)

        # Save history
        with open(output_dir / 'training_history.json', 'w') as f:
            json.dump(training_history, f, indent=2)

        # Scheduler step
        scheduler.step(val_loss)

        # Save best model based on water R²
        if val_r2 and val_r2['water_r2'] > 0 and val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0

            # Save best model
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_r2': val_r2,
                'wet_fraction': wet_frac,
            }, output_dir / 'best_model.pth')
            print(f"✓ Saved best model (Water R²: {val_r2['water_r2']:.4f})")
        else:
            patience_counter += 1
            print(f"Patience: {patience_counter}/10")

            if patience_counter >= 10:
                print("\n⚠️  Early stopping triggered!")
                break

        # Save periodic checkpoint
        if epoch % 5 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_r2': val_r2,
            }, output_dir / f'checkpoint_epoch_{epoch}.pth')

    print("\n" + "="*60)
    print("Training Complete!")
    print(f"Best Val Loss: {best_val_loss:.4f}")
    print(f"Best Water R²: {best_water_r2:.4f}")
    print(f"Results saved to: {output_dir}")
    print("="*60)

    # Final summary
    if training_history:
        final = training_history[-1]
        print("\nFinal Performance:")
        print(f"  Oil R²: {final.get('oil_r2', 0):.4f}")
        print(f"  Water R²: {final.get('water_r2', 0):.4f}")

        # Check improvement
        if final.get('water_r2', -1) > 0:
            print("\n✅ SUCCESS! Water R² is now positive!")
            print(f"   Improved from -0.029 to {final.get('water_r2', 0):.4f}")
        else:
            print("\n⚠️  Water R² still negative. May need more epochs or tuning.")


if __name__ == "__main__":
    main()