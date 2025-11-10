#!/usr/bin/env python3
"""
Scenario Analysis and Visualization

Analyzes all 400 scenarios and generates comprehensive visualizations
showing the Latin Hypercube Sampling design space coverage.

Author: Generated for documentation
Date: November 2025
"""

import numpy as np
import matplotlib.pyplot as plt
import json
from pathlib import Path
from typing import Dict, List, Tuple
import seaborn as sns

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'


class ScenarioAnalyzer:
    """Analyze and visualize 400 reservoir simulation scenarios"""

    def __init__(self, scenario_dir: str):
        """
        Initialize analyzer

        Args:
            scenario_dir: Directory containing scenarios
        """
        self.scenario_dir = Path(scenario_dir)
        self.scenarios = []
        self.load_scenarios()

    def load_scenarios(self):
        """Load all scenarios from JSON files"""
        print("Loading scenarios...")

        # Load from all stages
        for stage_dir in ['stage1_coarse', 'stage2_refinement', 'stage3_edge_cases']:
            stage_path = self.scenario_dir / stage_dir
            if stage_path.exists():
                for json_file in sorted(stage_path.glob('scenario_*.json')):
                    with open(json_file, 'r') as f:
                        scenario = json.load(f)
                        self.scenarios.append(scenario)

        print(f"Loaded {len(self.scenarios)} scenarios")

    def extract_statistics(self) -> Dict:
        """Extract statistics from all scenarios"""
        print("\nExtracting statistics...")

        stats = {
            'n_scenarios': len(self.scenarios),
            'producer_bhp': [],
            'injector_rates': [],
            'vrr': [],
            'stages': {1: 0, 2: 0, 3: 0},
            'edge_cases': {}
        }

        for scenario in self.scenarios:
            # Producer BHP (flatten time series)
            prod_bhps = np.array(scenario['producer_bhps'])
            stats['producer_bhp'].extend(prod_bhps.flatten().tolist())

            # Injector rates (flatten time series)
            inj_rates = np.array(scenario['injector_rates'])
            stats['injector_rates'].extend(inj_rates.flatten().tolist())

            # VRR
            stats['vrr'].append(scenario.get('vrr', 1.0))

            # Stage count
            stage = scenario.get('stage', 1)
            stats['stages'][stage] += 1

            # Edge cases
            edge_case = scenario.get('edge_case', 'normal')
            stats['edge_cases'][edge_case] = stats['edge_cases'].get(edge_case, 0) + 1

        # Convert to numpy arrays
        stats['producer_bhp'] = np.array(stats['producer_bhp'])
        stats['injector_rates'] = np.array(stats['injector_rates'])
        stats['vrr'] = np.array(stats['vrr'])

        return stats

    def plot_distributions(self, stats: Dict, output_dir: Path):
        """Plot distributions of key parameters"""
        print("\nCreating distribution plots...")

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Scenario Parameter Distributions (400 Scenarios)',
                     fontsize=16, fontweight='bold', y=0.995)

        # Producer BHP distribution
        ax = axes[0, 0]
        # Create histogram with range parameter to force bins in the visible range
        # Use 100 bins within the 150-250 range for fine-grained distribution
        ax.hist(stats['producer_bhp'], bins=100, range=(150, 250),
                color='steelblue', edgecolor='black', alpha=0.7, linewidth=0.5)
        ax.axvline(stats['producer_bhp'].mean(), color='red', linestyle='--',
                   linewidth=2, label=f'Mean: {stats["producer_bhp"].mean():.1f} bara')
        ax.set_xlabel('Producer BHP (bara)', fontsize=11, fontweight='bold')
        ax.set_ylabel('Frequency', fontsize=11, fontweight='bold')
        ax.set_title('Producer Bottom-Hole Pressure', fontsize=12, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3)
        # Set x-axis limit to zoom into tight distribution (150-250 bara)
        ax.set_xlim(150, 250)

        # Injector rate distribution
        ax = axes[0, 1]
        ax.hist(stats['injector_rates'], bins=50, color='coral', edgecolor='black', alpha=0.7)
        ax.axvline(stats['injector_rates'].mean(), color='darkred', linestyle='--',
                   linewidth=2, label=f'Mean: {stats["injector_rates"].mean():.0f} m³/day')
        ax.set_xlabel('Injector Rate (m³/day)', fontsize=11, fontweight='bold')
        ax.set_ylabel('Frequency', fontsize=11, fontweight='bold')
        ax.set_title('Water Injection Rates', fontsize=12, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3)

        # VRR distribution
        ax = axes[0, 2]
        ax.hist(stats['vrr'], bins=30, color='green', edgecolor='black', alpha=0.7)
        ax.axvline(stats['vrr'].mean(), color='darkgreen', linestyle='--',
                   linewidth=2, label=f'Mean: {stats["vrr"].mean():.2f}')
        ax.axvline(1.0, color='gray', linestyle=':', linewidth=2, label='VRR = 1.0')
        ax.set_xlabel('Voidage Replacement Ratio (VRR)', fontsize=11, fontweight='bold')
        ax.set_ylabel('Frequency', fontsize=11, fontweight='bold')
        ax.set_title('Voidage Replacement Ratio', fontsize=12, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3)

        # Stage distribution (pie chart)
        ax = axes[1, 0]
        stages = list(stats['stages'].keys())
        counts = [stats['stages'][s] for s in stages]
        colors = ['#8dd3c7', '#ffffb3', '#fb8072']
        labels = [f'Stage {s}: {c} scenarios' for s, c in zip(stages, counts)]
        ax.pie(counts, labels=labels, colors=colors, autopct='%1.1f%%',
               startangle=90, textprops={'fontsize': 10, 'fontweight': 'bold'})
        ax.set_title('Scenarios by Stage', fontsize=12, fontweight='bold')

        # Edge cases distribution (bar chart)
        ax = axes[1, 1]
        edge_cases = list(stats['edge_cases'].keys())
        edge_counts = [stats['edge_cases'][e] for e in edge_cases]

        # Shorten labels for display
        label_map = {
            'normal': 'Normal',
            'well_shutin': 'Well Shut-in',
            'rapid_change': 'Rapid Change',
            'aggressive_early': 'Aggressive',
            'constraint_violation': 'Constraint Viol.',
            'cyclic_injection': 'Cyclic Inj.'
        }
        display_labels = [label_map.get(e, e) for e in edge_cases]

        bars = ax.bar(range(len(edge_cases)), edge_counts, color='purple', alpha=0.7, edgecolor='black')
        ax.set_xticks(range(len(edge_cases)))
        ax.set_xticklabels(display_labels, rotation=45, ha='right', fontsize=9)
        ax.set_ylabel('Count', fontsize=11, fontweight='bold')
        ax.set_title('Edge Case Distribution (Stage 3)', fontsize=12, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)

        # Add count labels on bars
        for i, (bar, count) in enumerate(zip(bars, edge_counts)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                   f'{int(count)}', ha='center', va='bottom', fontsize=9, fontweight='bold')

        # Statistics summary
        ax = axes[1, 2]
        ax.axis('off')

        summary_text = f"""SCENARIO STATISTICS

Total Scenarios: {stats['n_scenarios']}

Stage Distribution:
  Stage 1 (Coarse): {stats['stages'][1]}
  Stage 2 (Refinement): {stats['stages'][2]}
  Stage 3 (Edge Cases): {stats['stages'][3]}

Producer BHP:
  Mean: {stats['producer_bhp'].mean():.1f} bara
  Std:  {stats['producer_bhp'].std():.1f} bara
  Min:  {stats['producer_bhp'].min():.1f} bara
  Max:  {stats['producer_bhp'].max():.1f} bara
  P10:  {np.percentile(stats['producer_bhp'], 10):.1f} bara
  P90:  {np.percentile(stats['producer_bhp'], 90):.1f} bara

Injector Rates:
  Mean: {stats['injector_rates'].mean():.0f} m³/day
  Std:  {stats['injector_rates'].std():.0f} m³/day
  Min:  {stats['injector_rates'].min():.0f} m³/day
  Max:  {stats['injector_rates'].max():.0f} m³/day

VRR:
  Mean: {stats['vrr'].mean():.3f}
  Std:  {stats['vrr'].std():.3f}
  Range: [{stats['vrr'].min():.3f}, {stats['vrr'].max():.3f}]
"""

        ax.text(0.05, 0.95, summary_text, transform=ax.transAxes,
               fontfamily='monospace', fontsize=9, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

        plt.tight_layout()
        plt.savefig(output_dir / 'scenario_distributions.png', dpi=300, bbox_inches='tight')
        plt.close()

        print(f"  Saved: {output_dir / 'scenario_distributions.png'}")

    def plot_lhs_coverage(self, output_dir: Path, n_samples: int = 400):
        """Plot Latin Hypercube Sampling coverage in 2D projections"""
        print("\nCreating LHS coverage plots...")

        # Extract control parameter samples for first 400 scenarios
        inj_rates_mean = []
        prod_bhp_mean = []
        vrr_values = []

        for scenario in self.scenarios[:n_samples]:
            inj_rates = np.array(scenario['injector_rates'])
            prod_bhps = np.array(scenario['producer_bhps'])

            inj_rates_mean.append(inj_rates.mean())
            prod_bhp_mean.append(prod_bhps.mean())
            vrr_values.append(scenario.get('vrr', 1.0))

        inj_rates_mean = np.array(inj_rates_mean)
        prod_bhp_mean = np.array(prod_bhp_mean)
        vrr_values = np.array(vrr_values)

        # Create figure
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))
        fig.suptitle('Latin Hypercube Sampling Coverage (400 Scenarios)',
                     fontsize=16, fontweight='bold', y=1.02)

        # Injection Rate vs Producer BHP
        ax = axes[0]
        scatter = ax.scatter(inj_rates_mean, prod_bhp_mean, c=vrr_values,
                           cmap='viridis', s=50, alpha=0.7, edgecolors='black', linewidths=0.5)
        ax.set_xlabel('Mean Injection Rate (m³/day)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Mean Producer BHP (bara)', fontsize=12, fontweight='bold')
        ax.set_title('Injection Rate vs Producer BHP', fontsize=13, fontweight='bold')
        ax.grid(alpha=0.3)
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('VRR', fontsize=11, fontweight='bold')

        # Injection Rate vs VRR
        ax = axes[1]
        stage_colors = []
        for scenario in self.scenarios[:n_samples]:
            stage = scenario.get('stage', 1)
            if stage == 1:
                stage_colors.append('blue')
            elif stage == 2:
                stage_colors.append('green')
            else:
                stage_colors.append('red')

        ax.scatter(inj_rates_mean, vrr_values, c=stage_colors, s=50, alpha=0.7,
                  edgecolors='black', linewidths=0.5)
        ax.set_xlabel('Mean Injection Rate (m³/day)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Voidage Replacement Ratio', fontsize=12, fontweight='bold')
        ax.set_title('Injection Rate vs VRR', fontsize=13, fontweight='bold')
        ax.axhline(y=1.0, color='gray', linestyle='--', linewidth=2, label='VRR = 1.0')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=10)

        # Add custom legend for stages
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor='blue', edgecolor='black', label='Stage 1 (Coarse)'),
                          Patch(facecolor='green', edgecolor='black', label='Stage 2 (Refinement)'),
                          Patch(facecolor='red', edgecolor='black', label='Stage 3 (Edge Cases)')]
        ax.legend(handles=legend_elements, fontsize=10, loc='upper right')

        # Producer BHP vs VRR
        ax = axes[2]
        ax.scatter(prod_bhp_mean, vrr_values, c=stage_colors, s=50, alpha=0.7,
                  edgecolors='black', linewidths=0.5)
        ax.set_xlabel('Mean Producer BHP (bara)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Voidage Replacement Ratio', fontsize=12, fontweight='bold')
        ax.set_title('Producer BHP vs VRR', fontsize=13, fontweight='bold')
        ax.axhline(y=1.0, color='gray', linestyle='--', linewidth=2, label='VRR = 1.0')
        ax.grid(alpha=0.3)
        ax.legend(handles=legend_elements, fontsize=10, loc='upper right')

        plt.tight_layout()
        plt.savefig(output_dir / 'lhs_coverage.png', dpi=300, bbox_inches='tight')
        plt.close()

        print(f"  Saved: {output_dir / 'lhs_coverage.png'}")

    def plot_time_series_examples(self, output_dir: Path, scenario_ids: List[int] = [1, 75, 151, 225, 301, 375]):
        """Plot time series for example scenarios"""
        print("\nCreating time series example plots...")

        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        fig.suptitle('Example Control Schedules (6 Representative Scenarios)',
                     fontsize=16, fontweight='bold', y=0.995)

        axes = axes.flatten()

        for idx, scenario_id in enumerate(scenario_ids):
            scenario = self.scenarios[scenario_id - 1]
            ax = axes[idx]

            # Extract data
            times = np.array(scenario['period_times'])
            inj_rates = np.array(scenario['injector_rates'])
            prod_bhps = np.array(scenario['producer_bhps'])

            # Plot injection rates
            ax_inj = ax
            for i in range(inj_rates.shape[1]):
                ax_inj.plot(times, inj_rates[:, i], linewidth=1.5, alpha=0.7)
            ax_inj.set_xlabel('Time (years)', fontsize=10, fontweight='bold')
            ax_inj.set_ylabel('Injection Rate (m³/day)', fontsize=10, fontweight='bold', color='blue')
            ax_inj.tick_params(axis='y', labelcolor='blue')
            ax_inj.grid(alpha=0.3)

            # Plot producer BHPs on secondary axis
            ax_prod = ax_inj.twinx()
            for i in range(min(4, prod_bhps.shape[1])):  # Plot first 4 producers
                ax_prod.plot(times, prod_bhps[:, i], linestyle='--', linewidth=1.5, alpha=0.7)
            ax_prod.set_ylabel('Producer BHP (bara)', fontsize=10, fontweight='bold', color='red')
            ax_prod.tick_params(axis='y', labelcolor='red')

            # Title with metadata
            stage = scenario.get('stage', 1)
            vrr = scenario.get('vrr', 1.0)
            edge_case = scenario.get('edge_case', 'normal')
            title = f'Scenario {scenario_id} (Stage {stage}, VRR={vrr:.2f})'
            if edge_case != 'normal':
                title += f'\n{edge_case}'
            ax.set_title(title, fontsize=11, fontweight='bold')

        plt.tight_layout()
        plt.savefig(output_dir / 'time_series_examples.png', dpi=300, bbox_inches='tight')
        plt.close()

        print(f"  Saved: {output_dir / 'time_series_examples.png'}")

    def extract_parameter_matrix(self) -> Tuple[np.ndarray, List[str]]:
        """
        Extract full 32-dimensional parameter matrix for all scenarios

        Samples control parameters at 4 time points (early, mid-early, mid-late, late)
        for a subset of wells to create 32 features.

        Returns:
            param_matrix: (n_scenarios, 32) array
            param_names: List of parameter names
        """
        n_scenarios = len(self.scenarios)
        param_matrix = np.zeros((n_scenarios, 32))

        # Parameter names
        param_names = []

        # Sample 4 producers at 4 time points = 16 parameters
        sampled_producers = [0, 7, 15, 23]  # Representative producers across field
        time_points = [0, 6, 13, 19]  # Early, mid-early, mid-late, late

        for prod_idx, prod in enumerate(sampled_producers):
            for time_idx, time in enumerate(time_points):
                param_names.append(f'P{prod+1}_T{time+1}')

        # Sample all 6 injectors at 2-3 time points = 16 parameters
        # 6 injectors × 2 times = 12, plus 4 more samples
        for inj in range(6):
            for time_idx in range(2):
                time = time_points[time_idx]
                param_names.append(f'I{inj+1}_T{time+1}')
        # Add 4 more samples for balance (injectors at late time)
        for inj in range(4):
            param_names.append(f'I{inj+1}_T{time_points[-1]+1}')

        for i, scenario in enumerate(self.scenarios):
            prod_bhps = np.array(scenario['producer_bhps'])  # (20, 24)
            inj_rates = np.array(scenario['injector_rates'])  # (20, 6)

            # Extract producer BHPs (16 parameters)
            param_idx = 0
            for prod in sampled_producers:
                for time in time_points:
                    param_matrix[i, param_idx] = prod_bhps[time, prod]
                    param_idx += 1

            # Extract injector rates (16 parameters)
            for inj in range(6):
                for time_idx in range(2):
                    time = time_points[time_idx]
                    param_matrix[i, param_idx] = inj_rates[time, inj]
                    param_idx += 1
            # Add 4 more samples
            for inj in range(4):
                param_matrix[i, param_idx] = inj_rates[time_points[-1], inj]
                param_idx += 1

        return param_matrix, param_names

    def plot_correlation_matrix(self, output_dir: Path):
        """Plot correlation matrix for all 32 control parameters"""
        print("\nCreating correlation matrix...")

        # Extract parameter matrix
        param_matrix, param_names = self.extract_parameter_matrix()

        # Compute correlation matrix
        corr_matrix = np.corrcoef(param_matrix.T)

        # Create figure
        fig, ax = plt.subplots(figsize=(16, 14))

        # Plot heatmap
        im = ax.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')

        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Correlation Coefficient', fontsize=12, fontweight='bold')

        # Set ticks
        ax.set_xticks(np.arange(32))
        ax.set_yticks(np.arange(32))

        # Simplified labels for readability
        simple_labels = []
        for i in range(16):
            simple_labels.append(f'P{i+1}')  # Producer params
        for i in range(16):
            simple_labels.append(f'I{i+1}')  # Injector params

        ax.set_xticklabels(simple_labels, fontsize=8, rotation=90)
        ax.set_yticklabels(simple_labels, fontsize=8)

        # Add grid
        ax.set_xticks(np.arange(32) - 0.5, minor=True)
        ax.set_yticks(np.arange(32) - 0.5, minor=True)
        ax.grid(which='minor', color='gray', linestyle='-', linewidth=0.5, alpha=0.2)

        # Title and labels
        ax.set_title('Parameter Correlation Matrix (32 Control Parameters)\nLatin Hypercube Sampling - 400 Scenarios',
                    fontsize=14, fontweight='bold', pad=20)
        ax.set_xlabel('Control Parameters (P: Producer BHP, I: Injector Rate)',
                     fontsize=11, fontweight='bold')
        ax.set_ylabel('Control Parameters (P: Producer BHP, I: Injector Rate)',
                     fontsize=11, fontweight='bold')

        # Add statistics text
        off_diag_corr = corr_matrix[~np.eye(32, dtype=bool)]
        stats_text = f'Off-diagonal correlations:\n'
        stats_text += f'Mean: {off_diag_corr.mean():.4f}\n'
        stats_text += f'Std:  {off_diag_corr.std():.4f}\n'
        stats_text += f'Max:  {off_diag_corr.max():.4f}\n'
        stats_text += f'Min:  {off_diag_corr.min():.4f}'

        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
               fontfamily='monospace', fontsize=9, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))

        plt.tight_layout()
        plt.savefig(output_dir / 'correlation_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()

        print(f"  Saved: {output_dir / 'correlation_matrix.png'}")
        print(f"  Mean absolute off-diagonal correlation: {np.abs(off_diag_corr).mean():.4f}")

    def plot_parameter_coverage(self, output_dir: Path):
        """Plot box plots showing coverage of all 32 parameters"""
        print("\nCreating parameter coverage plots...")

        # Extract parameter matrix
        param_matrix, param_names = self.extract_parameter_matrix()

        # Create figure with two subplots (producer and injector)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(20, 12))
        fig.suptitle('Parameter Range Coverage - All 32 Control Parameters (400 Scenarios)',
                    fontsize=16, fontweight='bold', y=0.995)

        # Producer BHP parameters (first 16)
        producer_data = param_matrix[:, :16]
        bp1 = ax1.boxplot(producer_data, positions=range(1, 17), widths=0.6,
                          patch_artist=True, showfliers=True,
                          boxprops=dict(facecolor='steelblue', alpha=0.7),
                          medianprops=dict(color='red', linewidth=2),
                          whiskerprops=dict(color='black', linewidth=1.5),
                          capprops=dict(color='black', linewidth=1.5),
                          flierprops=dict(marker='o', markersize=3, alpha=0.3))

        ax1.set_xlabel('Producer BHP Parameters (4 Groups × 4 Time Periods)',
                      fontsize=12, fontweight='bold')
        ax1.set_ylabel('Bottom-Hole Pressure (bara)', fontsize=12, fontweight='bold')
        ax1.set_title('Producer BHP Control Parameters (P1-P16)', fontsize=13, fontweight='bold')
        ax1.grid(axis='y', alpha=0.3, linestyle='--')
        ax1.set_xticks(range(1, 17))

        # Group labels
        group_labels = []
        for g in range(1, 5):
            for t in range(1, 5):
                group_labels.append(f'G{g}T{t}')
        ax1.set_xticklabels(group_labels, fontsize=9, rotation=45, ha='right')

        # Add vertical lines to separate groups
        for x in [4.5, 8.5, 12.5]:
            ax1.axvline(x=x, color='gray', linestyle=':', linewidth=2, alpha=0.5)

        # Statistics text for producers
        prod_stats = f'Producer BHP Statistics:\n'
        prod_stats += f'Global Min:  {producer_data.min():.1f} bara\n'
        prod_stats += f'Global Max:  {producer_data.max():.1f} bara\n'
        prod_stats += f'Global Mean: {producer_data.mean():.1f} bara\n'
        prod_stats += f'Global Std:  {producer_data.std():.1f} bara'

        ax1.text(0.98, 0.97, prod_stats, transform=ax1.transAxes,
                fontfamily='monospace', fontsize=9, verticalalignment='top',
                horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))

        # Set y-axis limit to zoom into tight distribution (150-250 bara)
        ax1.set_ylim(150, 250)

        # Injector rate parameters (last 16)
        injector_data = param_matrix[:, 16:32]
        bp2 = ax2.boxplot(injector_data, positions=range(1, 17), widths=0.6,
                          patch_artist=True, showfliers=True,
                          boxprops=dict(facecolor='coral', alpha=0.7),
                          medianprops=dict(color='darkred', linewidth=2),
                          whiskerprops=dict(color='black', linewidth=1.5),
                          capprops=dict(color='black', linewidth=1.5),
                          flierprops=dict(marker='o', markersize=3, alpha=0.3))

        ax2.set_xlabel('Injector Rate Parameters (Wells × Time Periods)',
                      fontsize=12, fontweight='bold')
        ax2.set_ylabel('Injection Rate (m³/day)', fontsize=12, fontweight='bold')
        ax2.set_title('Injector Rate Control Parameters (I1-I16)', fontsize=13, fontweight='bold')
        ax2.grid(axis='y', alpha=0.3, linestyle='--')
        ax2.set_xticks(range(1, 17))

        # Detailed labels for injectors showing well and time period
        # Pattern: INJ1-T1, INJ1-T2, INJ2-T1, INJ2-T2, ... INJ6-T1, INJ6-T2, INJ1-T4, INJ2-T4, INJ3-T4, INJ4-T4
        inj_labels = []
        # First 12 parameters: 6 injectors × 2 time points
        for inj in range(1, 7):
            for t in [1, 2]:
                inj_labels.append(f'INJ{inj}\nT{t}')
        # Last 4 parameters: injectors 1-4 at time point 4
        for inj in range(1, 5):
            inj_labels.append(f'INJ{inj}\nT4')

        ax2.set_xticklabels(inj_labels, fontsize=9, rotation=0)

        # Add vertical lines to separate injector groups and time periods
        # Separate after every 2 boxes (each injector has 2 time points for first 12 params)
        for x in [2.5, 4.5, 6.5, 8.5, 10.5, 12.5]:
            ax2.axvline(x=x, color='gray', linestyle=':', linewidth=1.5, alpha=0.5)

        # Statistics text for injectors
        inj_stats = f'Injector Rate Statistics:\n'
        inj_stats += f'Global Min:  {injector_data.min():.0f} m³/day\n'
        inj_stats += f'Global Max:  {injector_data.max():.0f} m³/day\n'
        inj_stats += f'Global Mean: {injector_data.mean():.0f} m³/day\n'
        inj_stats += f'Global Std:  {injector_data.std():.0f} m³/day'

        ax2.text(0.98, 0.97, inj_stats, transform=ax2.transAxes,
                fontfamily='monospace', fontsize=9, verticalalignment='top',
                horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))

        plt.tight_layout()
        plt.savefig(output_dir / 'parameter_coverage.png', dpi=300, bbox_inches='tight')
        plt.close()

        print(f"  Saved: {output_dir / 'parameter_coverage.png'}")

    def plot_pca_projection(self, output_dir: Path):
        """Plot PCA projection of 32D parameter space to 2D"""
        print("\nCreating PCA projection...")

        from sklearn.decomposition import PCA

        # Extract parameter matrix
        param_matrix, param_names = self.extract_parameter_matrix()

        # Standardize data
        param_standardized = (param_matrix - param_matrix.mean(axis=0)) / param_matrix.std(axis=0)

        # Apply PCA
        pca = PCA(n_components=2)
        param_pca = pca.fit_transform(param_standardized)

        # Extract stage and VRR information
        stages = []
        vrr_values = []
        for scenario in self.scenarios:
            stages.append(scenario.get('stage', 1))
            vrr_values.append(scenario.get('vrr', 1.0))

        stages = np.array(stages)
        vrr_values = np.array(vrr_values)

        # Create figure with two subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
        fig.suptitle('PCA Projection of 32D Control Parameter Space (400 Scenarios)',
                    fontsize=16, fontweight='bold', y=1.00)

        # Plot 1: Colored by stage
        stage_colors = ['blue' if s == 1 else 'green' if s == 2 else 'red' for s in stages]
        ax1.scatter(param_pca[:, 0], param_pca[:, 1], c=stage_colors, s=60, alpha=0.7,
                   edgecolors='black', linewidths=0.5)

        ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)',
                      fontsize=12, fontweight='bold')
        ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)',
                      fontsize=12, fontweight='bold')
        ax1.set_title('Coverage by Sampling Stage', fontsize=13, fontweight='bold')
        ax1.grid(alpha=0.3)

        # Custom legend for stages
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='blue', edgecolor='black', label=f'Stage 1: Coarse ({(stages==1).sum()} scenarios)'),
            Patch(facecolor='green', edgecolor='black', label=f'Stage 2: Refinement ({(stages==2).sum()} scenarios)'),
            Patch(facecolor='red', edgecolor='black', label=f'Stage 3: Edge Cases ({(stages==3).sum()} scenarios)')
        ]
        ax1.legend(handles=legend_elements, fontsize=10, loc='best')

        # Plot 2: Colored by VRR
        scatter = ax2.scatter(param_pca[:, 0], param_pca[:, 1], c=vrr_values,
                            cmap='viridis', s=60, alpha=0.7,
                            edgecolors='black', linewidths=0.5)

        ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)',
                      fontsize=12, fontweight='bold')
        ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)',
                      fontsize=12, fontweight='bold')
        ax2.set_title('Coverage by Voidage Replacement Ratio (VRR)', fontsize=13, fontweight='bold')
        ax2.grid(alpha=0.3)

        cbar = plt.colorbar(scatter, ax=ax2)
        cbar.set_label('VRR', fontsize=11, fontweight='bold')

        # Add statistics text
        pca_stats = f'PCA Statistics:\n'
        pca_stats += f'PC1 variance: {pca.explained_variance_ratio_[0]*100:.2f}%\n'
        pca_stats += f'PC2 variance: {pca.explained_variance_ratio_[1]*100:.2f}%\n'
        pca_stats += f'Total variance: {(pca.explained_variance_ratio_[:2].sum())*100:.2f}%\n'
        pca_stats += f'\nOriginal dimensions: 32\n'
        pca_stats += f'Projected dimensions: 2'

        ax2.text(0.02, 0.98, pca_stats, transform=ax2.transAxes,
                fontfamily='monospace', fontsize=9, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.6))

        plt.tight_layout()
        plt.savefig(output_dir / 'pca_projection.png', dpi=300, bbox_inches='tight')
        plt.close()

        print(f"  Saved: {output_dir / 'pca_projection.png'}")
        print(f"  PC1+PC2 explain {(pca.explained_variance_ratio_[:2].sum())*100:.2f}% of variance")

    def plot_field_production_envelopes(self, output_dir: Path, npz_dir: str = None):
        """
        Plot field-level cumulative production envelopes showing range across all scenarios

        Args:
            output_dir: Directory to save visualization
            npz_dir: Directory containing NPZ scenario files
        """
        print("\nCreating field production envelope plots...")

        if npz_dir is None:
            # Default NPZ directory
            npz_dir = Path(__file__).parent.parent.parent / 'ml' / 'data' / 'npz_scenarios'
        else:
            npz_dir = Path(npz_dir)

        if not npz_dir.exists():
            print(f"  Warning: NPZ directory not found: {npz_dir}")
            print(f"  Skipping production envelope plots")
            return

        # Load all scenarios
        n_scenarios = len(self.scenarios)
        times_all = []
        cum_oil_all = []
        cum_water_prod_all = []
        cum_water_inj_all = []

        print(f"  Loading {n_scenarios} NPZ files...")
        for i, scenario in enumerate(self.scenarios):
            scenario_id = scenario['scenario_id']

            # Find NPZ file (could be in subdirectory)
            npz_file = npz_dir / f"scenario_{scenario_id:04d}" / f"scenario_{scenario_id:04d}.npz"
            if not npz_file.exists():
                npz_file = npz_dir / f"scenario_{scenario_id:04d}.npz"

            if not npz_file.exists():
                continue

            try:
                data = np.load(npz_file)

                # Extract time (days)
                t_days = data['t']  # (31,)
                t_years = t_days / 365.25

                # Extract rates (STB/day or m3/day)
                oil_rates = data['well_oil_rate_stb']  # (30, 31) - all wells
                water_rates = data['well_water_rate_stb']  # (30, 31)

                # Determine which wells are producers vs injectors
                n_producers = int(data['num_producers'])
                n_injectors = int(data['num_injectors'])

                # First n_producers are producers, rest are injectors
                oil_rate_field = oil_rates[:n_producers, :].sum(axis=0)  # (31,)
                water_prod_field = water_rates[:n_producers, :].sum(axis=0)  # (31,)
                water_inj_field = water_rates[n_producers:n_producers+n_injectors, :].sum(axis=0)  # (31,)

                # Compute cumulative using trapezoidal integration
                cum_oil = np.zeros_like(t_days)
                cum_water_prod = np.zeros_like(t_days)
                cum_water_inj = np.zeros_like(t_days)

                for j in range(1, len(t_days)):
                    dt = t_days[j] - t_days[j-1]
                    cum_oil[j] = cum_oil[j-1] + 0.5 * (oil_rate_field[j] + oil_rate_field[j-1]) * dt
                    cum_water_prod[j] = cum_water_prod[j-1] + 0.5 * (water_prod_field[j] + water_prod_field[j-1]) * dt
                    cum_water_inj[j] = cum_water_inj[j-1] + 0.5 * (water_inj_field[j] + water_inj_field[j-1]) * dt

                # Convert to thousands of barrels (MSTB)
                cum_oil = cum_oil / 1000.0
                cum_water_prod = cum_water_prod / 1000.0
                cum_water_inj = cum_water_inj / 1000.0

                times_all.append(t_years)
                cum_oil_all.append(cum_oil)
                cum_water_prod_all.append(cum_water_prod)
                cum_water_inj_all.append(cum_water_inj)

                if (i + 1) % 100 == 0:
                    print(f"    Loaded {i+1}/{n_scenarios} scenarios...")

            except Exception as e:
                print(f"  Warning: Could not load scenario {scenario_id}: {e}")
                continue

        if len(cum_oil_all) == 0:
            print("  Error: No valid NPZ files found")
            return

        print(f"  Successfully loaded {len(cum_oil_all)} scenarios")

        # Use first scenario's time array as reference (all scenarios should have same time points)
        t_years = times_all[0]

        # Convert to arrays
        cum_oil_all = np.array(cum_oil_all)  # (n_scenarios, 31)
        cum_water_prod_all = np.array(cum_water_prod_all)  # (n_scenarios, 31)
        cum_water_inj_all = np.array(cum_water_inj_all)  # (n_scenarios, 31)

        # Compute percentiles
        p10_oil = np.percentile(cum_oil_all, 10, axis=0)
        p50_oil = np.percentile(cum_oil_all, 50, axis=0)
        p90_oil = np.percentile(cum_oil_all, 90, axis=0)
        min_oil = cum_oil_all.min(axis=0)
        max_oil = cum_oil_all.max(axis=0)

        p10_wprod = np.percentile(cum_water_prod_all, 10, axis=0)
        p50_wprod = np.percentile(cum_water_prod_all, 50, axis=0)
        p90_wprod = np.percentile(cum_water_prod_all, 90, axis=0)
        min_wprod = cum_water_prod_all.min(axis=0)
        max_wprod = cum_water_prod_all.max(axis=0)

        p10_winj = np.percentile(cum_water_inj_all, 10, axis=0)
        p50_winj = np.percentile(cum_water_inj_all, 50, axis=0)
        p90_winj = np.percentile(cum_water_inj_all, 90, axis=0)
        min_winj = cum_water_inj_all.min(axis=0)
        max_winj = cum_water_inj_all.max(axis=0)

        # Create figure
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(16, 14))
        fig.suptitle(f'Field-Level Cumulative Production Envelopes ({len(cum_oil_all)} Scenarios)',
                    fontsize=16, fontweight='bold', y=0.995)

        # Plot 1: Cumulative Oil Production
        ax1.fill_between(t_years, min_oil, max_oil, alpha=0.15, color='darkgreen', label='Min-Max Range')
        ax1.fill_between(t_years, p10_oil, p90_oil, alpha=0.3, color='green', label='P10-P90 Range')
        ax1.plot(t_years, p50_oil, 'g-', linewidth=3, label='P50 (Median)')
        ax1.plot(t_years, p10_oil, 'g--', linewidth=1.5, alpha=0.7, label='P10')
        ax1.plot(t_years, p90_oil, 'g--', linewidth=1.5, alpha=0.7, label='P90')

        ax1.set_xlabel('Time (years)', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Cumulative Oil Production (MSTB)', fontsize=12, fontweight='bold')
        ax1.set_title('Cumulative Oil Production - Field Total', fontsize=13, fontweight='bold')
        ax1.grid(alpha=0.3, linestyle='--')
        ax1.legend(fontsize=10, loc='upper left')

        # Add statistics text
        final_p50 = p50_oil[-1]
        final_p10 = p10_oil[-1]
        final_p90 = p90_oil[-1]
        stats_text = f'Final EUR Statistics (5 years):\n'
        stats_text += f'P90: {final_p90:.1f} MSTB\n'
        stats_text += f'P50: {final_p50:.1f} MSTB\n'
        stats_text += f'P10: {final_p10:.1f} MSTB\n'
        stats_text += f'Min: {min_oil[-1]:.1f} MSTB\n'
        stats_text += f'Max: {max_oil[-1]:.1f} MSTB'

        ax1.text(0.98, 0.05, stats_text, transform=ax1.transAxes,
                fontfamily='monospace', fontsize=9, verticalalignment='bottom',
                horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))

        # Plot 2: Cumulative Water Production
        ax2.fill_between(t_years, min_wprod, max_wprod, alpha=0.15, color='darkblue', label='Min-Max Range')
        ax2.fill_between(t_years, p10_wprod, p90_wprod, alpha=0.3, color='blue', label='P10-P90 Range')
        ax2.plot(t_years, p50_wprod, 'b-', linewidth=3, label='P50 (Median)')
        ax2.plot(t_years, p10_wprod, 'b--', linewidth=1.5, alpha=0.7, label='P10')
        ax2.plot(t_years, p90_wprod, 'b--', linewidth=1.5, alpha=0.7, label='P90')

        ax2.set_xlabel('Time (years)', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Cumulative Water Production (MSTB)', fontsize=12, fontweight='bold')
        ax2.set_title('Cumulative Water Production - Field Total', fontsize=13, fontweight='bold')
        ax2.grid(alpha=0.3, linestyle='--')
        ax2.legend(fontsize=10, loc='upper left')

        # Add statistics
        final_p50_wp = p50_wprod[-1]
        stats_text2 = f'Final Water Production (5 years):\n'
        stats_text2 += f'P90: {p90_wprod[-1]:.1f} MSTB\n'
        stats_text2 += f'P50: {final_p50_wp:.1f} MSTB\n'
        stats_text2 += f'P10: {p10_wprod[-1]:.1f} MSTB\n'
        stats_text2 += f'Min: {min_wprod[-1]:.1f} MSTB\n'
        stats_text2 += f'Max: {max_wprod[-1]:.1f} MSTB'

        ax2.text(0.98, 0.05, stats_text2, transform=ax2.transAxes,
                fontfamily='monospace', fontsize=9, verticalalignment='bottom',
                horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))

        # Plot 3: Cumulative Water Injection
        ax3.fill_between(t_years, min_winj, max_winj, alpha=0.15, color='darkred', label='Min-Max Range')
        ax3.fill_between(t_years, p10_winj, p90_winj, alpha=0.3, color='red', label='P10-P90 Range')
        ax3.plot(t_years, p50_winj, 'r-', linewidth=3, label='P50 (Median)')
        ax3.plot(t_years, p10_winj, 'r--', linewidth=1.5, alpha=0.7, label='P10')
        ax3.plot(t_years, p90_winj, 'r--', linewidth=1.5, alpha=0.7, label='P90')

        ax3.set_xlabel('Time (years)', fontsize=12, fontweight='bold')
        ax3.set_ylabel('Cumulative Water Injection (MSTB)', fontsize=12, fontweight='bold')
        ax3.set_title('Cumulative Water Injection - Field Total', fontsize=13, fontweight='bold')
        ax3.grid(alpha=0.3, linestyle='--')
        ax3.legend(fontsize=10, loc='upper left')

        # Add statistics
        final_p50_wi = p50_winj[-1]
        stats_text3 = f'Final Water Injection (5 years):\n'
        stats_text3 += f'P90: {p90_winj[-1]:.1f} MSTB\n'
        stats_text3 += f'P50: {final_p50_wi:.1f} MSTB\n'
        stats_text3 += f'P10: {p10_winj[-1]:.1f} MSTB\n'
        stats_text3 += f'Min: {min_winj[-1]:.1f} MSTB\n'
        stats_text3 += f'Max: {max_winj[-1]:.1f} MSTB'

        ax3.text(0.98, 0.05, stats_text3, transform=ax3.transAxes,
                fontfamily='monospace', fontsize=9, verticalalignment='bottom',
                horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.7))

        plt.tight_layout()
        plt.savefig(output_dir / 'field_production_envelopes.png', dpi=300, bbox_inches='tight')
        plt.close()

        print(f"  Saved: {output_dir / 'field_production_envelopes.png'}")
        print(f"  Final P50 cumulative oil: {final_p50:.1f} MSTB")
        print(f"  Final P50 cumulative water prod: {final_p50_wp:.1f} MSTB")
        print(f"  Final P50 cumulative water inj: {final_p50_wi:.1f} MSTB")

    def generate_all_visualizations(self, output_dir: str):
        """Generate all visualizations"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        print(f"\n{'='*70}")
        print("SCENARIO ANALYSIS AND VISUALIZATION")
        print(f"{'='*70}")

        # Extract statistics
        stats = self.extract_statistics()

        # Generate plots
        self.plot_distributions(stats, output_path)
        self.plot_lhs_coverage(output_path)
        self.plot_time_series_examples(output_path)

        # Generate advanced statistical visualizations
        self.plot_correlation_matrix(output_path)
        self.plot_parameter_coverage(output_path)
        self.plot_pca_projection(output_path)

        # Generate field production envelopes
        self.plot_field_production_envelopes(output_path)

        print(f"\n{'='*70}")
        print("✓ VISUALIZATION COMPLETE")
        print(f"{'='*70}")
        print(f"\nOutput directory: {output_path}")
        print("Generated files:")
        print("  - scenario_distributions.png")
        print("  - lhs_coverage.png")
        print("  - time_series_examples.png")
        print("  - correlation_matrix.png")
        print("  - parameter_coverage.png")
        print("  - pca_projection.png")
        print("  - field_production_envelopes.png")


def main():
    """Main execution"""
    import argparse

    parser = argparse.ArgumentParser(description='Analyze and visualize scenarios')
    parser.add_argument('--scenario-dir', type=str,
                       default='scenarios',
                       help='Directory containing scenarios')
    parser.add_argument('--output-dir', type=str,
                       default='scenarios/analysis',
                       help='Output directory for visualizations')

    args = parser.parse_args()

    # Create analyzer
    analyzer = ScenarioAnalyzer(args.scenario_dir)

    # Generate visualizations
    analyzer.generate_all_visualizations(args.output_dir)


if __name__ == "__main__":
    main()
