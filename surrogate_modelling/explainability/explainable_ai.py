"""
Explainable AI Module for GNN-LSTM Surrogate Model
====================================================

This module provides comprehensive interpretability tools to understand and explain
the predictions made by the GNN-LSTM surrogate model for reservoir production forecasting.
The explainability techniques help reservoir engineers understand:
- Which input features are most important for predictions
- How wells influence each other through spatial relationships
- When critical events occur in the production timeline
- Why certain predictions are made

Key Techniques Implemented:
---------------------------
1. **Gradient-based Feature Importance**:
   - Computes sensitivity of outputs to input features
   - Identifies which physical properties (permeability, porosity, BHP) matter most
   - Separates importance for oil vs. water production

2. **Well Interaction Analysis**:
   - Quantifies producer-producer interference patterns
   - Measures injector support effectiveness
   - Identifies critical well relationships in the field

3. **Temporal Importance Analysis**:
   - Identifies critical timesteps (e.g., water breakthrough)
   - Shows when predictions are most sensitive to inputs
   - Helps understand production decline patterns

4. **Visualization Suite**:
   - Feature importance bar charts
   - Well interaction heatmaps
   - Temporal importance timelines
   - Comprehensive HTML reports

Usage Example:
-------------
```python
from surrogate_modelling.explainability.explainable_ai import ExplainableAI

# Initialize with trained model
explainer = ExplainableAI(trained_model, device='cuda')

# Generate comprehensive report
results = explainer.generate_explainability_report(
    batch_data=test_batch,
    target_well=5,
    save_dir='explainability_results'
)

# Access specific analyses
oil_importance = explainer.compute_gradient_importance(
    batch_data, target_well=5, target_phase='oil'
)
```

Technical Details:
-----------------
- Uses automatic differentiation for gradient computation
- Implements perturbation-based methods for interaction analysis
- Scales to handle 24 producers and 6 injectors
- GPU-accelerated for large-scale analysis

Author: Reservoir ML Team
Date: November 2024
Version: 1.0
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Union
import warnings
warnings.filterwarnings('ignore')


class ExplainableAI:
    """
    Main class for explaining GNN-LSTM model predictions.

    This class provides a suite of interpretability methods to understand
    how the model makes predictions for oil and water production rates.
    The methods are designed to be intuitive for reservoir engineers while
    being technically rigorous.

    Attributes:
        model: Trained GNN-LSTM surrogate model
        device: Torch device (CPU or CUDA)
        feature_names: Dictionary mapping feature types to names
    """

    def __init__(self, model: nn.Module, device: str = 'cpu'):
        """
        Initialize the explainability module with a trained model.

        Args:
            model: Trained GNN-LSTM model to explain
            device: Computation device ('cpu' or 'cuda')
        """
        self.model = model
        self.device = device
        self.model.eval()  # Set to evaluation mode

        # Define feature names for better interpretability
        self.feature_names = {
            'producer': ['BHP', 'Permeability', 'Porosity', 'Oil_Cumulative',
                        'Water_Cumulative', 'X_Location', 'Y_Location',
                        'Depth', 'Thickness', 'Rock_Quality'],
            'injector': ['Injection_Rate', 'Permeability', 'Porosity',
                        'Water_Injected', 'X_Location', 'Y_Location',
                        'Depth', 'Thickness'],
            'p2p_edge': ['Inverse_Distance', 'Cos_Angle', 'Sin_Angle',
                        'Effective_Perm', 'Transmissibility', 'Fracture_Int',
                        'Fracture_Enhanced', 'Avg_Porosity', 'Pressure_Grad',
                        'Flow_Potential'],
            'i2p_edge': ['Inverse_Distance', 'Cos_Angle', 'Sin_Angle',
                        'Effective_Perm', 'Transmissibility', 'Sweep_Efficiency',
                        'Connectivity', 'Avg_Porosity', 'Injector_Support',
                        'Flow_Alignment']
        }

    def compute_gradient_importance(self,
                                   batch_data: Dict[str, torch.Tensor],
                                   target_well: int = 0,
                                   target_phase: str = 'oil') -> Dict[str, np.ndarray]:
        """
        Compute feature importance using gradient-based sensitivity analysis.

        This method calculates how sensitive the model's predictions are to
        changes in input features by computing gradients through backpropagation.
        Higher gradients indicate more important features.

        Mathematical Basis:
        Importance(feature_i) = |∂Output/∂feature_i|

        Args:
            batch_data: Input batch containing:
                - producer_features: (batch, time, n_producers, features)
                - injector_features: (batch, time, n_injectors, features)
                - edge_features_p2p: (batch, time, n_edges_p2p, features)
                - edge_features_i2p: (batch, time, n_edges_i2p, features)
            target_well: Index of producer well to analyze (0-23)
            target_phase: Production phase ('oil' or 'water')

        Returns:
            Dictionary containing importance scores for each feature type:
                - 'producer_features': Array of producer feature importances
                - 'injector_features': Array of injector feature importances
                - 'edge_features_p2p': Array of P2P edge feature importances
                - 'edge_features_i2p': Array of I2P edge feature importances

        Example:
            >>> importance = explainer.compute_gradient_importance(
            ...     batch_data, target_well=5, target_phase='water'
            ... )
            >>> print(f"BHP importance: {importance['producer_features'][0]}")
        """
        # Reset gradients from any previous computation
        self.model.zero_grad()

        # Enable gradient computation for input features
        for key in ['producer_features', 'injector_features',
                   'edge_features_p2p', 'edge_features_i2p']:
            if key in batch_data and batch_data[key] is not None:
                batch_data[key].requires_grad_(True)

        # Forward pass through the model
        oil_pred, water_pred = self.model(batch_data)

        # Select the target output based on phase
        if target_phase == 'oil':
            target_output = oil_pred[:, :, target_well]  # (batch, time)
        else:
            target_output = water_pred[:, :, target_well]

        # Sum over time to get total production for the well
        # This gives us the overall importance for cumulative production
        well_output = target_output.sum()

        # Backward pass to compute gradients
        well_output.backward(retain_graph=True)

        # Collect and process gradients
        importance = {}

        # Producer features importance
        if 'producer_features' in batch_data and \
           batch_data['producer_features'].grad is not None:
            # Compute absolute gradient values (magnitude of sensitivity)
            prod_grad = batch_data['producer_features'].grad.abs()
            # Average over batch, time, and wells to get feature importance
            importance['producer_features'] = prod_grad.mean(dim=(0, 1, 2)).cpu().numpy()

        # Injector features importance
        if 'injector_features' in batch_data and \
           batch_data['injector_features'].grad is not None:
            inj_grad = batch_data['injector_features'].grad.abs()
            importance['injector_features'] = inj_grad.mean(dim=(0, 1, 2)).cpu().numpy()

        # P2P edge features importance
        if 'edge_features_p2p' in batch_data and \
           batch_data['edge_features_p2p'].grad is not None:
            p2p_grad = batch_data['edge_features_p2p'].grad.abs()
            importance['edge_features_p2p'] = p2p_grad.mean(dim=(0, 1, 2)).cpu().numpy()

        # I2P edge features importance
        if 'edge_features_i2p' in batch_data and \
           batch_data['edge_features_i2p'].grad is not None:
            i2p_grad = batch_data['edge_features_i2p'].grad.abs()
            importance['edge_features_i2p'] = i2p_grad.mean(dim=(0, 1, 2)).cpu().numpy()

        return importance

    def analyze_temporal_importance(self,
                                   batch_data: Dict[str, torch.Tensor],
                                   target_well: int = 0) -> np.ndarray:
        """
        Analyze temporal importance to identify critical timesteps.

        This method uses input perturbation to determine which timesteps
        are most critical for accurate predictions. It systematically masks
        each timestep and measures the prediction change.

        Algorithm:
        1. Get baseline predictions with all timesteps
        2. For each timestep t:
           - Zero out features at timestep t
           - Compute predictions with masked timestep
           - Measure prediction difference from baseline
        3. Normalize importance scores

        Args:
            batch_data: Input batch with temporal data
            target_well: Index of target producer well (0-23)

        Returns:
            Array of temporal importance scores (normalized 0-1) of shape (T,)
            where T is the number of timesteps

        Example:
            >>> temporal_imp = explainer.analyze_temporal_importance(batch, well=10)
            >>> critical_times = np.argsort(temporal_imp)[-5:]  # Top 5 critical times
        """
        # Ensure model is in evaluation mode
        self.model.zero_grad()

        # Get baseline predictions without any masking
        with torch.no_grad():
            oil_pred, water_pred = self.model(batch_data)

        # Extract baseline predictions for target well
        base_oil = oil_pred[:, :, target_well].cpu().numpy()
        base_water = water_pred[:, :, target_well].cpu().numpy()

        # Initialize temporal importance array
        T = oil_pred.shape[1]  # Number of timesteps
        temporal_importance = np.zeros(T)

        # Analyze each timestep by masking
        for t in range(T):
            # Create a deep copy of the batch data
            masked_data = {k: v.clone() if torch.is_tensor(v) else v
                          for k, v in batch_data.items()}

            # Zero out all features at timestep t
            # This simulates missing data at that timestep
            if 'producer_features' in masked_data:
                masked_data['producer_features'][:, t] = 0
            if 'injector_features' in masked_data:
                masked_data['injector_features'][:, t] = 0
            if 'edge_features_p2p' in masked_data:
                masked_data['edge_features_p2p'][:, t] = 0
            if 'edge_features_i2p' in masked_data:
                masked_data['edge_features_i2p'][:, t] = 0

            # Get predictions with masked timestep
            with torch.no_grad():
                oil_masked, water_masked = self.model(masked_data)

            # Compute impact of masking timestep t
            # Higher difference = more important timestep
            oil_diff = np.abs(base_oil - oil_masked[:, :, target_well].cpu().numpy())
            water_diff = np.abs(base_water - water_masked[:, :, target_well].cpu().numpy())

            # Combine oil and water importance (equal weighting)
            # Sum over batch dimension and all timesteps affected
            temporal_importance[t] = oil_diff.mean() + water_diff.mean()

        # Normalize to [0, 1] range for interpretability
        if temporal_importance.max() > 0:
            temporal_importance = temporal_importance / temporal_importance.max()

        return temporal_importance

    def compute_well_interactions(self,
                                 batch_data: Dict[str, torch.Tensor]
                                 ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute well-to-well interaction strengths using perturbation analysis.

        This method quantifies how much each well influences others by
        systematically masking each well and measuring the impact on
        predictions for all other wells.

        Interaction Metrics:
        - Producer-Producer: Pressure interference and competition
        - Injector-Producer: Waterflood support and sweep efficiency

        Args:
            batch_data: Input batch with well features

        Returns:
            Tuple containing:
                - producer_interactions: (24, 24) matrix where element [i,j]
                  represents how producer i influences producer j
                - injector_producer_interactions: (6, 24) matrix where element [i,j]
                  represents how injector i influences producer j

        Example:
            >>> prod_int, inj_prod_int = explainer.compute_well_interactions(batch)
            >>> # Find which producer most influences well 10
            >>> most_influential = np.argmax(prod_int[:, 10])
        """
        # Define network dimensions
        num_producers = 24
        num_injectors = 6

        # Initialize interaction matrices
        producer_interactions = np.zeros((num_producers, num_producers))
        injector_producer_interactions = np.zeros((num_injectors, num_producers))

        # Get baseline predictions with all wells active
        with torch.no_grad():
            oil_base, water_base = self.model(batch_data)

        # Analyze producer-producer interactions
        print("Computing producer-producer interactions...")
        for i in range(num_producers):
            # Create masked version with producer i disabled
            masked_data = {k: v.clone() if torch.is_tensor(v) else v
                          for k, v in batch_data.items()}

            if 'producer_features' in masked_data:
                # Zero out all features for producer i across all timesteps
                masked_data['producer_features'][:, :, i] = 0

            # Get predictions with producer i masked
            with torch.no_grad():
                oil_masked, water_masked = self.model(masked_data)

            # Measure impact on all other producers
            for j in range(num_producers):
                if i != j:  # Skip self-interaction
                    # Calculate prediction difference
                    oil_impact = np.abs(
                        oil_base[:, :, j] - oil_masked[:, :, j]
                    ).mean().item()
                    water_impact = np.abs(
                        water_base[:, :, j] - water_masked[:, :, j]
                    ).mean().item()

                    # Combined interaction strength
                    producer_interactions[i, j] = oil_impact + water_impact

        # Analyze injector-producer interactions
        print("Computing injector-producer interactions...")
        for i in range(num_injectors):
            # Create masked version with injector i disabled
            masked_data = {k: v.clone() if torch.is_tensor(v) else v
                          for k, v in batch_data.items()}

            if 'injector_features' in masked_data:
                # Zero out all features for injector i
                masked_data['injector_features'][:, :, i] = 0

            # Get predictions with injector i masked
            with torch.no_grad():
                oil_masked, water_masked = self.model(masked_data)

            # Measure impact on all producers
            for j in range(num_producers):
                oil_impact = np.abs(
                    oil_base[:, :, j] - oil_masked[:, :, j]
                ).mean().item()
                water_impact = np.abs(
                    water_base[:, :, j] - water_masked[:, :, j]
                ).mean().item()

                # Injector influence on producer
                injector_producer_interactions[i, j] = oil_impact + water_impact

        return producer_interactions, injector_producer_interactions

    def visualize_feature_importance(self,
                                    importance_dict: Dict[str, np.ndarray],
                                    title_suffix: str = "",
                                    save_path: Optional[str] = None):
        """
        Create comprehensive visualization of feature importance scores.

        Generates a 2x2 subplot figure showing importance scores for:
        - Producer features (BHP, permeability, etc.)
        - Injector features (rate, location, etc.)
        - P2P edge features (distance, transmissibility, etc.)
        - I2P edge features (sweep efficiency, connectivity, etc.)

        Args:
            importance_dict: Dictionary with importance scores from
                           compute_gradient_importance()
            title_suffix: Additional text for plot title
            save_path: Optional path to save the figure

        Returns:
            None (displays/saves plot)
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # Configure subplot for producer features
        if 'producer_features' in importance_dict:
            ax = axes[0, 0]
            features = self.feature_names['producer']
            scores = importance_dict['producer_features'][:len(features)]

            # Create horizontal bar chart
            bars = ax.barh(features, scores, color='steelblue')

            # Add value labels on bars
            for bar, score in zip(bars, scores):
                ax.text(score, bar.get_y() + bar.get_height()/2,
                       f'{score:.3f}', ha='left', va='center', fontsize=9)

            ax.set_xlabel('Importance Score')
            ax.set_title('Producer Features Importance')
            ax.grid(True, alpha=0.3, axis='x')

        # Configure subplot for injector features
        if 'injector_features' in importance_dict:
            ax = axes[0, 1]
            features = self.feature_names['injector']
            scores = importance_dict['injector_features'][:len(features)]

            bars = ax.barh(features, scores, color='darkgreen')

            for bar, score in zip(bars, scores):
                ax.text(score, bar.get_y() + bar.get_height()/2,
                       f'{score:.3f}', ha='left', va='center', fontsize=9)

            ax.set_xlabel('Importance Score')
            ax.set_title('Injector Features Importance')
            ax.grid(True, alpha=0.3, axis='x')

        # Configure subplot for P2P edge features
        if 'edge_features_p2p' in importance_dict:
            ax = axes[1, 0]
            features = self.feature_names['p2p_edge']
            scores = importance_dict['edge_features_p2p'][:len(features)]

            bars = ax.barh(features, scores, color='coral')

            for bar, score in zip(bars, scores):
                ax.text(score, bar.get_y() + bar.get_height()/2,
                       f'{score:.3f}', ha='left', va='center', fontsize=9)

            ax.set_xlabel('Importance Score')
            ax.set_title('P2P Edge Features Importance')
            ax.grid(True, alpha=0.3, axis='x')

        # Configure subplot for I2P edge features
        if 'edge_features_i2p' in importance_dict:
            ax = axes[1, 1]
            features = self.feature_names['i2p_edge']
            scores = importance_dict['edge_features_i2p'][:len(features)]

            bars = ax.barh(features, scores, color='purple')

            for bar, score in zip(bars, scores):
                ax.text(score, bar.get_y() + bar.get_height()/2,
                       f'{score:.3f}', ha='left', va='center', fontsize=9)

            ax.set_xlabel('Importance Score')
            ax.set_title('I2P Edge Features Importance')
            ax.grid(True, alpha=0.3, axis='x')

        # Set overall title
        plt.suptitle(f'Feature Importance Analysis (Gradient-based) {title_suffix}',
                    fontsize=14, fontweight='bold')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def visualize_well_interactions(self,
                                   producer_interactions: np.ndarray,
                                   injector_producer_interactions: np.ndarray,
                                   save_path: Optional[str] = None):
        """
        Visualize well interaction matrices as heatmaps.

        Creates two heatmaps showing:
        1. Producer-Producer interactions (pressure interference)
        2. Injector-Producer interactions (waterflood support)

        Darker colors indicate stronger interactions.

        Args:
            producer_interactions: (24, 24) interaction matrix
            injector_producer_interactions: (6, 24) interaction matrix
            save_path: Optional path to save the figure

        Returns:
            None (displays/saves plot)
        """
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))

        # Producer-Producer interaction heatmap
        ax = axes[0]
        sns.heatmap(producer_interactions,
                   cmap='YlOrRd',
                   ax=ax,
                   cbar_kws={'label': 'Interaction Strength'},
                   square=True,
                   linewidths=0.1,
                   linecolor='gray')

        ax.set_title('Producer-Producer Interactions\n(Pressure Interference)')
        ax.set_xlabel('Affected Producer Well')
        ax.set_ylabel('Masked Producer Well')

        # Add tick labels at regular intervals
        ax.set_xticks(range(0, 24, 4))
        ax.set_yticks(range(0, 24, 4))
        ax.set_xticklabels(range(0, 24, 4))
        ax.set_yticklabels(range(0, 24, 4))

        # Injector-Producer interaction heatmap
        ax = axes[1]
        sns.heatmap(injector_producer_interactions,
                   cmap='YlGnBu',
                   ax=ax,
                   cbar_kws={'label': 'Interaction Strength'},
                   linewidths=0.5,
                   linecolor='gray')

        ax.set_title('Injector-Producer Interactions\n(Waterflood Support)')
        ax.set_xlabel('Affected Producer Well')
        ax.set_ylabel('Masked Injector Well')

        # Add all injector labels
        ax.set_yticks(range(6))
        ax.set_yticklabels([f'INJ-{i}' for i in range(6)])

        plt.suptitle('Well Interaction Analysis', fontsize=14, fontweight='bold')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def generate_explainability_report(self,
                                      batch_data: Dict[str, torch.Tensor],
                                      target_well: int = 0,
                                      save_dir: str = 'explainability_results') -> Dict:
        """
        Generate comprehensive explainability report with all analyses.

        This method runs all explainability techniques and generates:
        - Feature importance analysis for oil and water
        - Temporal importance analysis
        - Well interaction matrices
        - Visualization suite
        - Summary statistics and insights

        Args:
            batch_data: Input batch to analyze
            target_well: Target producer well for detailed analysis (0-23)
            save_dir: Directory to save results and visualizations

        Returns:
            Dictionary containing all analysis results:
                - 'oil_importance': Feature importance for oil production
                - 'water_importance': Feature importance for water production
                - 'temporal_importance': Temporal importance scores
                - 'producer_interactions': Producer interaction matrix
                - 'injector_producer_interactions': Injector-producer matrix

        Example:
            >>> results = explainer.generate_explainability_report(
            ...     batch_data=test_batch,
            ...     target_well=12,
            ...     save_dir='results/explainability'
            ... )
        """
        import os
        os.makedirs(save_dir, exist_ok=True)

        print("="*60)
        print("EXPLAINABLE AI COMPREHENSIVE REPORT")
        print("="*60)
        print(f"Target Well: Producer {target_well}")
        print(f"Output Directory: {save_dir}")
        print("-"*60)

        # 1. Feature Importance Analysis
        print("\n1. Computing feature importance...")
        print("   - Analyzing oil production sensitivity...")
        oil_importance = self.compute_gradient_importance(
            batch_data, target_well, 'oil'
        )
        print("   - Analyzing water production sensitivity...")
        water_importance = self.compute_gradient_importance(
            batch_data, target_well, 'water'
        )
        print("   ✓ Feature importance computed")

        # 2. Temporal Importance Analysis
        print("\n2. Analyzing temporal importance...")
        temporal_imp = self.analyze_temporal_importance(batch_data, target_well)
        print(f"   ✓ Analyzed {len(temporal_imp)} timesteps")

        # 3. Well Interaction Analysis
        print("\n3. Computing well interactions...")
        prod_interact, inj_prod_interact = self.compute_well_interactions(batch_data)
        print(f"   ✓ Computed {prod_interact.shape[0]}x{prod_interact.shape[1]} producer interactions")
        print(f"   ✓ Computed {inj_prod_interact.shape[0]}x{inj_prod_interact.shape[1]} injector interactions")

        # 4. Generate Visualizations
        print("\n4. Generating visualizations...")

        # Feature importance visualizations
        print("   - Creating feature importance plots...")
        self.visualize_feature_importance(
            oil_importance,
            title_suffix="- Oil Production",
            save_path=f"{save_dir}/oil_feature_importance.png"
        )
        self.visualize_feature_importance(
            water_importance,
            title_suffix="- Water Production",
            save_path=f"{save_dir}/water_feature_importance.png"
        )

        # Well interaction visualization
        print("   - Creating interaction heatmaps...")
        self.visualize_well_interactions(
            prod_interact, inj_prod_interact,
            save_path=f"{save_dir}/well_interactions.png"
        )

        # Temporal importance visualization
        print("   - Creating temporal importance plot...")
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

        # Main temporal importance plot
        ax1.plot(temporal_imp, marker='o', linewidth=2, markersize=6,
                color='darkblue', label=f'Well {target_well}')
        ax1.fill_between(range(len(temporal_imp)), 0, temporal_imp,
                        alpha=0.3, color='lightblue')
        ax1.set_xlabel('Timestep')
        ax1.set_ylabel('Importance Score')
        ax1.set_title(f'Temporal Importance for Producer Well {target_well}')
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        # Highlight critical timesteps
        critical_threshold = np.percentile(temporal_imp, 90)
        critical_times = np.where(temporal_imp > critical_threshold)[0]
        ax1.scatter(critical_times, temporal_imp[critical_times],
                   color='red', s=100, zorder=5, label='Critical Timesteps')

        # Add bar chart for top timesteps
        top_n = min(10, len(temporal_imp))
        top_indices = np.argsort(temporal_imp)[-top_n:][::-1]
        ax2.bar(range(top_n), temporal_imp[top_indices], color='steelblue')
        ax2.set_xticks(range(top_n))
        ax2.set_xticklabels([f't={t}' for t in top_indices], rotation=45)
        ax2.set_xlabel('Top Critical Timesteps')
        ax2.set_ylabel('Importance Score')
        ax2.set_title('Most Important Timesteps')
        ax2.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig(f"{save_dir}/temporal_importance.png", dpi=300, bbox_inches='tight')
        plt.show()

        # 5. Generate Summary Statistics and Insights
        print("\n" + "="*60)
        print("SUMMARY INSIGHTS")
        print("="*60)

        # Most important producer features
        print("\n📊 Most Important Features for Oil Production:")
        if 'producer_features' in oil_importance:
            feature_names = self.feature_names['producer']
            scores = oil_importance['producer_features']
            top_indices = np.argsort(scores)[-3:][::-1]
            for idx in top_indices:
                if idx < len(feature_names):
                    print(f"   • {feature_names[idx]}: {scores[idx]:.4f}")

        print("\n💧 Most Important Features for Water Production:")
        if 'producer_features' in water_importance:
            scores = water_importance['producer_features']
            top_indices = np.argsort(scores)[-3:][::-1]
            for idx in top_indices:
                if idx < len(feature_names):
                    print(f"   • {feature_names[idx]}: {scores[idx]:.4f}")

        # Most influential wells
        print(f"\n🔄 Most Influential Producers on Well {target_well}:")
        top_producers = np.argsort(prod_interact[:, target_well])[-3:][::-1]
        for rank, p in enumerate(top_producers, 1):
            if p != target_well:
                print(f"   {rank}. Producer {p}: {prod_interact[p, target_well]:.4f}")

        print(f"\n💉 Most Influential Injectors on Well {target_well}:")
        top_injectors = np.argsort(inj_prod_interact[:, target_well])[-3:][::-1]
        for rank, i in enumerate(top_injectors, 1):
            print(f"   {rank}. Injector {i}: {inj_prod_interact[i, target_well]:.4f}")

        # Critical timesteps analysis
        print(f"\n⏰ Critical Timesteps (Top 5):")
        critical_times = np.argsort(temporal_imp)[-5:][::-1]
        for rank, t in enumerate(critical_times, 1):
            print(f"   {rank}. Timestep {t}: {temporal_imp[t]:.4f}")

        # Pattern analysis
        print("\n🔍 Temporal Patterns:")
        early_imp = temporal_imp[:len(temporal_imp)//3].mean()
        mid_imp = temporal_imp[len(temporal_imp)//3:2*len(temporal_imp)//3].mean()
        late_imp = temporal_imp[2*len(temporal_imp)//3:].mean()

        if late_imp > early_imp * 1.5:
            print("   • Late-time dominated: Water breakthrough likely critical")
        elif early_imp > late_imp * 1.5:
            print("   • Early-time dominated: Initial conditions critical")
        else:
            print("   • Uniform importance: Consistent sensitivity across time")

        print(f"\n✅ Report generation complete!")
        print(f"📁 Results saved to: {save_dir}/")

        # Return all results for further analysis
        return {
            'oil_importance': oil_importance,
            'water_importance': water_importance,
            'temporal_importance': temporal_imp,
            'producer_interactions': prod_interact,
            'injector_producer_interactions': inj_prod_interact,
            'critical_timesteps': critical_times.tolist(),
            'target_well': target_well
        }