"""
Hybrid loss functions for oil and water production prediction.

Implements different loss strategies for oil vs water to handle their
different characteristics (continuous vs breakthrough behavior).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HybridOilWaterLoss(nn.Module):
    """
    Hybrid loss that uses different strategies for oil and water.

    - Oil: Log-space MSE (working well)
    - Water: Huber loss with breakthrough detection
    """

    def __init__(
        self,
        oil_weight: float = 1.0,
        water_weight: float = 1.0,
        water_huber_delta: float = 10.0,
        water_breakthrough_threshold: float = 1.0,
        use_log_for_oil: bool = True,
        use_log_for_water: bool = False,
        water_dry_penalty: float = 0.1,
    ):
        """
        Args:
            oil_weight: Weight for oil loss
            water_weight: Weight for water loss
            water_huber_delta: Delta parameter for Huber loss on water
            water_breakthrough_threshold: Threshold to detect water breakthrough (STB/day)
            use_log_for_oil: Whether to use log-space for oil
            use_log_for_water: Whether to use log-space for water
            water_dry_penalty: Penalty factor for dry well predictions
        """
        super().__init__()
        self.oil_weight = oil_weight
        self.water_weight = water_weight
        self.water_huber_delta = water_huber_delta
        self.water_breakthrough_threshold = water_breakthrough_threshold
        self.use_log_for_oil = use_log_for_oil
        self.use_log_for_water = use_log_for_water
        self.water_dry_penalty = water_dry_penalty

    def forward(
        self,
        oil_pred: torch.Tensor,
        oil_target: torch.Tensor,
        water_pred: torch.Tensor,
        water_target: torch.Tensor,
    ) -> dict:
        """
        Compute hybrid loss.

        Args:
            oil_pred: Predicted oil rates (batch, T, wells)
            oil_target: Target oil rates (batch, T, wells)
            water_pred: Predicted water rates (batch, T, wells)
            water_target: Target water rates (batch, T, wells)

        Returns:
            Dict with total_loss, oil_loss, water_loss
        """
        # Oil loss: Log-space MSE (proven to work well)
        if self.use_log_for_oil:
            # Assuming inputs are already in log space for Phase 5a
            oil_loss = F.mse_loss(oil_pred, oil_target)
        else:
            # Linear space MSE
            oil_loss = F.mse_loss(oil_pred, oil_target)

        # Water loss: More sophisticated handling
        if self.use_log_for_water:
            # Simple log-space MSE (original approach)
            water_loss = F.mse_loss(water_pred, water_target)
        else:
            # Huber loss for water to handle outliers and breakthrough events
            water_loss_base = F.huber_loss(
                water_pred,
                water_target,
                delta=self.water_huber_delta,
                reduction='none'
            )

            # Apply extra weight to non-dry periods (water > threshold)
            water_mask = (water_target > self.water_breakthrough_threshold).float()

            # Weight: higher for producing wells, lower for dry wells
            water_weights = water_mask + (1 - water_mask) * self.water_dry_penalty

            # Weighted mean
            water_loss = (water_loss_base * water_weights).mean()

        # Combine losses
        total_loss = self.oil_weight * oil_loss + self.water_weight * water_loss

        return {
            'total_loss': total_loss,
            'oil_loss': oil_loss,
            'water_loss': water_loss,
        }


class TwoStageWaterLoss(nn.Module):
    """
    Two-stage loss for water prediction:
    1. Classification loss for dry/wet detection
    2. Regression loss for production rate (only for wet periods)
    """

    def __init__(
        self,
        breakthrough_threshold: float = 1.0,
        classification_weight: float = 0.3,
        regression_weight: float = 0.7,
        use_focal_loss: bool = True,
        focal_gamma: float = 2.0,
    ):
        """
        Args:
            breakthrough_threshold: Threshold for dry/wet classification (STB/day)
            classification_weight: Weight for classification loss
            regression_weight: Weight for regression loss
            use_focal_loss: Use focal loss for imbalanced dry/wet classification
            focal_gamma: Gamma parameter for focal loss
        """
        super().__init__()
        self.breakthrough_threshold = breakthrough_threshold
        self.classification_weight = classification_weight
        self.regression_weight = regression_weight
        self.use_focal_loss = use_focal_loss
        self.focal_gamma = focal_gamma

    def focal_loss(self, pred_prob, target, gamma=2.0):
        """Focal loss for imbalanced classification."""
        ce_loss = F.binary_cross_entropy(pred_prob, target, reduction='none')
        p_t = pred_prob * target + (1 - pred_prob) * (1 - target)
        focal_weight = (1 - p_t) ** gamma
        return (focal_weight * ce_loss).mean()

    def forward(
        self,
        water_pred: torch.Tensor,
        water_target: torch.Tensor,
        water_class_pred: torch.Tensor = None,
    ) -> dict:
        """
        Compute two-stage water loss.

        Args:
            water_pred: Predicted water rates (batch, T, wells)
            water_target: Target water rates (batch, T, wells)
            water_class_pred: Optional water classification predictions (batch, T, wells)
                             Values should be in [0, 1] representing wet probability

        Returns:
            Dict with total_loss, classification_loss, regression_loss
        """
        # Create binary labels for wet/dry classification
        water_is_wet = (water_target > self.breakthrough_threshold).float()

        # Classification loss (if classification predictions provided)
        if water_class_pred is not None:
            if self.use_focal_loss:
                class_loss = self.focal_loss(
                    water_class_pred,
                    water_is_wet,
                    gamma=self.focal_gamma
                )
            else:
                class_loss = F.binary_cross_entropy(
                    water_class_pred,
                    water_is_wet
                )
        else:
            # If no explicit classification, use implicit classification from regression
            # Sigmoid of normalized predictions as proxy for wet probability
            water_class_proxy = torch.sigmoid(water_pred / 10.0)  # Scale factor of 10
            class_loss = F.binary_cross_entropy(
                water_class_proxy,
                water_is_wet
            )

        # Regression loss (only for wet periods)
        wet_mask = water_is_wet.bool()

        if wet_mask.any():
            # Huber loss for wet periods only
            wet_pred = water_pred[wet_mask]
            wet_target = water_target[wet_mask]
            regression_loss = F.huber_loss(wet_pred, wet_target, delta=10.0)
        else:
            # No wet periods in this batch
            regression_loss = torch.tensor(0.0, device=water_pred.device)

        # Combine losses
        total_loss = (
            self.classification_weight * class_loss +
            self.regression_weight * regression_loss
        )

        return {
            'total_loss': total_loss,
            'classification_loss': class_loss,
            'regression_loss': regression_loss,
            'wet_fraction': water_is_wet.mean(),  # For monitoring
        }


class CombinedHybridLoss(nn.Module):
    """
    Combined loss using log-space MSE for oil and two-stage loss for water.
    """

    def __init__(
        self,
        oil_weight: float = 1.0,
        water_weight: float = 1.0,
        water_breakthrough_threshold: float = 1.0,
        water_classification_weight: float = 0.3,
        water_regression_weight: float = 0.7,
    ):
        super().__init__()
        self.oil_weight = oil_weight
        self.water_weight = water_weight

        # Two-stage water loss
        self.water_loss = TwoStageWaterLoss(
            breakthrough_threshold=water_breakthrough_threshold,
            classification_weight=water_classification_weight,
            regression_weight=water_regression_weight,
        )

    def forward(
        self,
        oil_pred: torch.Tensor,
        oil_target: torch.Tensor,
        water_pred: torch.Tensor,
        water_target: torch.Tensor,
        water_class_pred: torch.Tensor = None,
    ) -> dict:
        """
        Compute combined loss.

        Returns:
            Dict with detailed loss breakdown
        """
        # Oil loss: Simple MSE in log space (assuming already transformed)
        oil_loss = F.mse_loss(oil_pred, oil_target)

        # Water loss: Two-stage approach
        water_losses = self.water_loss(water_pred, water_target, water_class_pred)

        # Combine
        total_loss = (
            self.oil_weight * oil_loss +
            self.water_weight * water_losses['total_loss']
        )

        return {
            'total_loss': total_loss,
            'oil_loss': oil_loss,
            'water_total_loss': water_losses['total_loss'],
            'water_class_loss': water_losses['classification_loss'],
            'water_reg_loss': water_losses['regression_loss'],
            'wet_fraction': water_losses['wet_fraction'],
        }