"""
Advanced loss functions for reservoir surrogate models.

Implements loss functions that address the low-production well problem:
1. Per-well weighted loss: weights wells inversely by production level
2. Log-scale loss: computes loss in log-space for relative error focus
3. Hybrid loss: combines both approaches
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightedMSELoss(nn.Module):
    """
    Per-well weighted MSE loss.

    Weights each well inversely by its mean production rate to ensure
    the model cares about relative errors on low-rate wells.

    Args:
        epsilon: Small constant to avoid division by zero
        normalize_weights: Whether to normalize weights to sum to num_wells
    """

    def __init__(self, epsilon=1.0, normalize_weights=True):
        super(WeightedMSELoss, self).__init__()
        self.epsilon = epsilon
        self.normalize_weights = normalize_weights

    def forward(self, predictions, targets):
        """
        Compute per-well weighted MSE loss.

        Args:
            predictions: (batch, T, num_wells) predicted rates
            targets: (batch, T, num_wells) target rates

        Returns:
            Scalar loss value
        """
        # Compute mean production per well (averaged across batch and time)
        # Shape: (num_wells,)
        well_mean_rates = targets.mean(dim=(0, 1))  # Average across batch and time

        # Compute inverse weights (low-rate wells get higher weight)
        # Add epsilon to avoid division by zero and to limit the weight for very low rates
        well_weights = 1.0 / (well_mean_rates + self.epsilon)

        # Normalize weights so they sum to num_wells (preserves loss scale)
        if self.normalize_weights:
            well_weights = well_weights / well_weights.mean()

        # Reshape weights for broadcasting: (1, 1, num_wells)
        well_weights = well_weights.view(1, 1, -1)

        # Compute squared errors per well
        squared_errors = (predictions - targets) ** 2

        # Apply weights
        weighted_squared_errors = squared_errors * well_weights

        # Return mean loss
        return weighted_squared_errors.mean()


class LogScaleMSELoss(nn.Module):
    """
    MSE loss computed in log-space for relative error focus.

    Computes loss as MSE(log(1 + pred), log(1 + target)).
    This makes the model care about relative errors rather than absolute errors.

    Args:
        epsilon: Small constant added before log to handle zeros
    """

    def __init__(self, epsilon=1e-8):
        super(LogScaleMSELoss, self).__init__()
        self.epsilon = epsilon

    def forward(self, predictions, targets):
        """
        Compute MSE loss in log-space.

        Args:
            predictions: (batch, T, num_wells) predicted rates
            targets: (batch, T, num_wells) target rates

        Returns:
            Scalar loss value
        """
        # Clamp predictions and targets to ensure they're non-negative
        # (production rates should always be non-negative)
        predictions = torch.clamp(predictions, min=0.0)
        targets = torch.clamp(targets, min=0.0)

        # Apply log transformation with epsilon for better scaling
        # Using configurable epsilon instead of fixed log1p
        # This allows better control over the relative weighting
        log_pred = torch.log(predictions + self.epsilon)
        log_target = torch.log(targets + self.epsilon)

        # Compute MSE in log-space
        return F.mse_loss(log_pred, log_target)


class HybridWeightedLogLoss(nn.Module):
    """
    Hybrid loss combining per-well weighting and log-scale computation.

    This is the recommended loss for addressing low-production wells:
    1. Computes log-transformed rates (for relative error focus)
    2. Applies per-well weights (to balance high/low rate wells)
    3. Computes weighted MSE

    Args:
        epsilon_log: Small constant for log transformation
        epsilon_weight: Small constant for weight computation
        normalize_weights: Whether to normalize weights
    """

    def __init__(self, epsilon_log=1e-8, epsilon_weight=1.0, normalize_weights=True):
        super(HybridWeightedLogLoss, self).__init__()
        self.epsilon_log = epsilon_log
        self.epsilon_weight = epsilon_weight
        self.normalize_weights = normalize_weights

    def forward(self, predictions, targets):
        """
        Compute hybrid weighted log-scale loss.

        Args:
            predictions: (batch, T, num_wells) predicted rates
            targets: (batch, T, num_wells) target rates

        Returns:
            Scalar loss value
        """
        # Step 1: Clamp to ensure non-negative rates
        predictions = torch.clamp(predictions, min=0.0)
        targets = torch.clamp(targets, min=0.0)

        # Step 2: Transform to log-space
        log_pred = torch.log1p(predictions)
        log_target = torch.log1p(targets)

        # Step 3: Compute well weights based on mean production (in original space)
        well_mean_rates = targets.mean(dim=(0, 1))  # (num_wells,)
        well_weights = 1.0 / (well_mean_rates + self.epsilon_weight)

        if self.normalize_weights:
            well_weights = well_weights / well_weights.mean()

        # Reshape for broadcasting
        well_weights = well_weights.view(1, 1, -1)

        # Step 4: Compute weighted MSE in log-space
        squared_errors = (log_pred - log_target) ** 2
        weighted_squared_errors = squared_errors * well_weights

        return weighted_squared_errors.mean()


class MAPELoss(nn.Module):
    """
    Mean Absolute Percentage Error loss for natural percentage optimization.

    MAPE = mean(|pred - target| / (target + epsilon))

    Args:
        epsilon: Small constant to avoid division by zero (e.g., 1.0 STB/day)
    """

    def __init__(self, epsilon=1.0):
        super(MAPELoss, self).__init__()
        self.epsilon = epsilon

    def forward(self, predictions, targets):
        """
        Compute MAPE loss.

        Args:
            predictions: (batch, T, num_wells) predicted rates
            targets: (batch, T, num_wells) target rates

        Returns:
            Scalar loss value
        """
        # Ensure non-negative
        predictions = torch.clamp(predictions, min=0.0)
        targets = torch.clamp(targets, min=0.0)

        # Compute absolute percentage error
        abs_errors = torch.abs(predictions - targets)
        percentage_errors = abs_errors / (targets + self.epsilon)

        # Return mean
        return percentage_errors.mean()


class WeightedRelativeErrorLoss(nn.Module):
    """
    Weighted relative error loss (Phase 4).

    Directly penalizes relative errors with per-well weighting:
    - relative_error = (pred - target) / (target + 1.0)
    - weight = 1.0 / (well_mean_production + epsilon)
    - loss = weight * relative_error^2

    This gives low-production wells higher weight during training,
    forcing the model to learn their behavior instead of regressing
    toward the dataset mean.

    Args:
        epsilon: Small constant for weight computation (e.g., 0.1 STB/day)
        normalize_weights: Whether to normalize weights to sum to num_wells
    """

    def __init__(self, epsilon=0.1, normalize_weights=True):
        super(WeightedRelativeErrorLoss, self).__init__()
        self.epsilon = epsilon
        self.normalize_weights = normalize_weights

    def forward(self, predictions, targets):
        """
        Compute weighted relative error loss.

        Args:
            predictions: (batch, T, num_wells) predicted rates
            targets: (batch, T, num_wells) target rates

        Returns:
            Scalar loss value
        """
        # Clamp predictions to ensure non-negative
        predictions = torch.clamp(predictions, min=0.0)
        targets = torch.clamp(targets, min=0.0)

        # Compute per-well mean production (averaged across batch and time)
        well_mean_rates = targets.mean(dim=(0, 1))  # (num_wells,)

        # Compute inverse weights (low-rate wells get higher weight)
        well_weights = 1.0 / (well_mean_rates + self.epsilon)

        # Normalize weights to preserve loss scale
        if self.normalize_weights:
            well_weights = well_weights / well_weights.mean()

        # Reshape for broadcasting: (1, 1, num_wells)
        well_weights = well_weights.view(1, 1, -1)

        # Compute relative errors
        # Add 1.0 to denominator to avoid division by zero for shut-in wells
        relative_errors = (predictions - targets) / (targets + 1.0)

        # Squared relative errors
        squared_relative_errors = relative_errors ** 2

        # Apply per-well weights
        weighted_errors = squared_relative_errors * well_weights

        # Return mean loss
        return weighted_errors.mean()


class SurrogateModelLoss(nn.Module):
    """
    Complete loss function for surrogate model with oil and water rates.

    Supports multiple loss types:
    - 'mse': Standard MSE
    - 'weighted_mse': Per-well weighted MSE
    - 'log_mse': MSE in log-space
    - 'hybrid': Weighted log-scale MSE
    - 'weighted_relative_error': Weighted relative error (Phase 4)
    - 'mape': Mean Absolute Percentage Error (Phase 5c)

    Args:
        loss_type: Type of loss
        beta: Weight for oil rate loss
        alpha: Weight for water rate loss
        epsilon_log: Epsilon for log transformation
        epsilon_weight: Epsilon for weight computation
    """

    def __init__(
        self,
        loss_type='weighted_relative_error',
        beta=80.0,
        alpha=1.0,
        epsilon_log=1e-8,
        epsilon_weight=0.1,
    ):
        super(SurrogateModelLoss, self).__init__()
        self.loss_type = loss_type
        self.beta = beta
        self.alpha = alpha

        # Initialize appropriate loss function
        if loss_type == 'mse':
            self.criterion = nn.MSELoss()
        elif loss_type == 'weighted_mse':
            self.criterion = WeightedMSELoss(epsilon=epsilon_weight)
        elif loss_type == 'log_mse':
            self.criterion = LogScaleMSELoss(epsilon=epsilon_log)
        elif loss_type == 'hybrid':
            self.criterion = HybridWeightedLogLoss(
                epsilon_log=epsilon_log,
                epsilon_weight=epsilon_weight,
            )
        elif loss_type == 'weighted_relative_error':
            self.criterion = WeightedRelativeErrorLoss(epsilon=epsilon_weight)
        elif loss_type == 'mape':
            self.criterion = MAPELoss(epsilon=epsilon_weight)
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")

    def forward(self, predictions, targets):
        """
        Compute combined loss for oil and water rates.

        Args:
            predictions: Dict with 'oil_rates' and 'water_rates'
            targets: Dict with 'oil_rates' and 'water_rates'

        Returns:
            Scalar loss value
        """
        pred_oil = predictions['oil_rates']
        pred_water = predictions['water_rates']
        target_oil = targets['oil_rates']
        target_water = targets['water_rates']

        # Compute loss for each fluid
        if self.loss_type == 'mse':
            loss_oil = self.criterion(pred_oil, target_oil)
            loss_water = self.criterion(pred_water, target_water)
        else:
            # Custom loss functions handle per-well weighting
            loss_oil = self.criterion(pred_oil, target_oil)
            loss_water = self.criterion(pred_water, target_water)

        # Combine with weights
        total_loss = self.beta * loss_oil + self.alpha * loss_water

        return total_loss, loss_oil, loss_water


def get_loss_function(config):
    """
    Factory function to create loss function from config.

    Args:
        config: Dictionary with loss configuration

    Returns:
        Loss function instance
    """
    loss_config = config.get('loss', {})

    loss_type = loss_config.get('type', 'weighted_relative_error')
    beta = loss_config.get('beta', 80.0)
    alpha = loss_config.get('alpha', 1.0)
    epsilon_log = loss_config.get('epsilon_log', 1e-8)
    # Read epsilon for weighted loss functions (Phase 4: default 0.1 STB/day)
    epsilon_weight = loss_config.get('epsilon', loss_config.get('epsilon_weight', 0.1))

    return SurrogateModelLoss(
        loss_type=loss_type,
        beta=beta,
        alpha=alpha,
        epsilon_log=epsilon_log,
        epsilon_weight=epsilon_weight,
    )


if __name__ == "__main__":
    # Test loss functions
    print("Testing loss functions...")

    torch.manual_seed(42)

    batch_size = 4
    T = 61
    num_wells = 24

    # Create dummy data with realistic production patterns
    # High-rate wells: 100-200 STB/day
    # Low-rate wells: 1-10 STB/day
    targets_oil = torch.cat([
        torch.abs(torch.randn(batch_size, T, 12)) * 20 + 150,  # High-rate wells
        torch.abs(torch.randn(batch_size, T, 12)) * 2 + 5,     # Low-rate wells
    ], dim=2)

    targets_water = torch.cat([
        torch.abs(torch.randn(batch_size, T, 12)) * 10 + 50,   # High-rate wells
        torch.abs(torch.randn(batch_size, T, 12)) * 0.5 + 1,   # Low-rate wells
    ], dim=2)

    # Predictions with 10% error
    predictions_oil = torch.abs(targets_oil * (1 + torch.randn_like(targets_oil) * 0.1))
    predictions_water = torch.abs(targets_water * (1 + torch.randn_like(targets_water) * 0.1))

    # Test different loss functions
    print("\n1. Standard MSE Loss:")
    loss_mse = SurrogateModelLoss(loss_type='mse', beta=80, alpha=1)
    total, oil, water = loss_mse(
        {'oil_rates': predictions_oil, 'water_rates': predictions_water},
        {'oil_rates': targets_oil, 'water_rates': targets_water}
    )
    print(f"   Total: {total.item():.4f}, Oil: {oil.item():.4f}, Water: {water.item():.4f}")

    print("\n2. Weighted MSE Loss (per-well weighted):")
    loss_weighted = SurrogateModelLoss(loss_type='weighted_mse', beta=80, alpha=1, epsilon_weight=1.0)
    total, oil, water = loss_weighted(
        {'oil_rates': predictions_oil, 'water_rates': predictions_water},
        {'oil_rates': targets_oil, 'water_rates': targets_water}
    )
    print(f"   Total: {total.item():.4f}, Oil: {oil.item():.4f}, Water: {water.item():.4f}")
    print(f"   Note: Weighted loss is higher because low-rate wells now contribute more")

    print("\n3. Log-Scale MSE Loss:")
    loss_log = SurrogateModelLoss(loss_type='log_mse', beta=80, alpha=1)
    total, oil, water = loss_log(
        {'oil_rates': predictions_oil, 'water_rates': predictions_water},
        {'oil_rates': targets_oil, 'water_rates': targets_water}
    )
    print(f"   Total: {total.item():.4f}, Oil: {oil.item():.4f}, Water: {water.item():.4f}")
    print(f"   Note: Log-scale focuses on relative errors")

    print("\n4. Hybrid Weighted Log-Scale Loss (RECOMMENDED):")
    loss_hybrid = SurrogateModelLoss(loss_type='hybrid', beta=80, alpha=1, epsilon_weight=1.0)
    total, oil, water = loss_hybrid(
        {'oil_rates': predictions_oil, 'water_rates': predictions_water},
        {'oil_rates': targets_oil, 'water_rates': targets_water}
    )
    print(f"   Total: {total.item():.4f}, Oil: {oil.item():.4f}, Water: {water.item():.4f}")
    print(f"   Note: Combines per-well weighting + log-scale for best performance on low-rate wells")

    print("\n✓ Loss function tests complete!")
