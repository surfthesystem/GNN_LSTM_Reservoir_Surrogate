"""
Validation Module: Run OPM Flow Simulation with Optimized Controls
===================================================================
This module validates the optimization results by running the actual OPM Flow simulator
with the optimized well controls and comparing against the surrogate model predictions.
"""

import numpy as np
import json
import os
import sys
import subprocess
import matplotlib.pyplot as plt
from typing import Dict, Tuple, Optional
import pandas as pd
from datetime import datetime, timedelta

sys.path.append('/home/vanlaer_ca/surrogate-modelling-1')


class OPMValidator:
    """
    Validate optimized controls using OPM Flow simulator
    """

    def __init__(self,
                base_deck_path: str = '/home/vanlaer_ca/surrogate-modelling-1/opm_simulator/enhanced_carbonate_model_optimized',
                output_dir: str = 'validation_results'):
        """
        Initialize validator

        Args:
            base_deck_path: Path to base OPM deck
            output_dir: Directory for validation results
        """
        self.base_deck_path = base_deck_path
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        # Well names in OPM
        self.producer_names = [f'PROD{i+1:02d}' for i in range(24)]
        self.injector_names = [f'INJ{i+1:02d}' for i in range(6)]

    def create_optimized_deck(self,
                             optimal_controls: Dict,
                             deck_name: str = 'OPTIMIZED') -> str:
        """
        Create OPM deck with optimized controls

        Args:
            optimal_controls: Dictionary with optimized well controls
            deck_name: Name for the new deck

        Returns:
            Path to the new deck file
        """
        print("\n" + "="*60)
        print("Creating OPM Deck with Optimized Controls")
        print("="*60)

        # Read base deck template
        base_deck_file = os.path.join(self.base_deck_path, 'CARBONATE_BASE.DATA')

        # Create new deck content
        deck_content = []
        deck_content.append("-- Optimized Production Deck")
        deck_content.append(f"-- Generated on {datetime.now()}")
        deck_content.append(f"-- Optimization Method: {optimal_controls['method']}")
        deck_content.append(f"-- Expected NPV: ${optimal_controls['npv']:,.2f}")
        deck_content.append("")

        # Include base deck
        deck_content.append(f"INCLUDE")
        deck_content.append(f"  '{base_deck_file}' /")
        deck_content.append("")

        # Add schedule section with optimized controls
        deck_content.append("SCHEDULE")
        deck_content.append("")

        # Define control periods
        num_control_periods = optimal_controls['config']['num_control_periods']
        time_horizon = optimal_controls['config']['time_horizon']
        days_per_period = time_horizon / num_control_periods

        producer_bhps = np.array(optimal_controls['producer_bhps'])
        injector_rates = np.array(optimal_controls['injector_rates'])

        # Initial well controls
        deck_content.append("WELSPECS")
        for i, well in enumerate(self.producer_names):
            deck_content.append(f"  '{well}' 'FIELD' {10+i*8} {10+i*8} 1* 'OIL' /")
        for i, well in enumerate(self.injector_names):
            deck_content.append(f"  '{well}' 'FIELD' {50+i*15} {50+i*15} 1* 'WATER' /")
        deck_content.append("/")
        deck_content.append("")

        # Well completions
        deck_content.append("COMPDAT")
        for well in self.producer_names:
            deck_content.append(f"  '{well}' 1* 1* 1 10 'OPEN' 1* 1* 0.2 /")
        for well in self.injector_names:
            deck_content.append(f"  '{well}' 1* 1* 1 10 'OPEN' 1* 1* 0.2 /")
        deck_content.append("/")
        deck_content.append("")

        # Apply optimized controls for each period
        current_date = datetime(2025, 1, 1)

        for period in range(num_control_periods):
            deck_content.append(f"-- Control Period {period + 1}")
            deck_content.append("")

            # Producer controls (BHP)
            deck_content.append("WCONPROD")
            for i, well in enumerate(self.producer_names):
                bhp = producer_bhps[i, period]
                deck_content.append(f"  '{well}' 'OPEN' 'BHP' 5* {bhp:.1f} /")
            deck_content.append("/")
            deck_content.append("")

            # Injector controls (Rate)
            deck_content.append("WCONINJE")
            for i, well in enumerate(self.injector_names):
                rate = injector_rates[i, period]
                deck_content.append(f"  '{well}' 'WATER' 'OPEN' 'RATE' {rate:.1f} 1* 400 /")
            deck_content.append("/")
            deck_content.append("")

            # Time step
            current_date += timedelta(days=days_per_period)
            deck_content.append("TSTEP")
            deck_content.append(f"  {days_per_period:.0f} /")
            deck_content.append("")

        deck_content.append("END")

        # Write deck file
        deck_path = os.path.join(self.output_dir, f"{deck_name}.DATA")
        with open(deck_path, 'w') as f:
            f.write('\n'.join(deck_content))

        print(f"Created optimized deck: {deck_path}")
        return deck_path

    def run_opm_simulation(self, deck_path: str) -> Dict:
        """
        Run OPM Flow simulation

        Args:
            deck_path: Path to deck file

        Returns:
            Simulation results dictionary
        """
        print("\n" + "="*60)
        print("Running OPM Flow Simulation")
        print("="*60)

        # Change to output directory
        os.chdir(self.output_dir)

        # Run Flow
        try:
            result = subprocess.run(
                ['flow', deck_path],
                capture_output=True,
                text=True,
                timeout=1800  # 30 minute timeout
            )

            if result.returncode == 0:
                print("✓ Simulation completed successfully")
            else:
                print("✗ Simulation failed")
                print("Error output:", result.stderr)
                return None

        except subprocess.TimeoutExpired:
            print("✗ Simulation timed out")
            return None
        except Exception as e:
            print(f"✗ Error running simulation: {e}")
            return None

        # Parse results
        return self.parse_simulation_results(os.path.splitext(deck_path)[0])

    def parse_simulation_results(self, case_name: str) -> Dict:
        """
        Parse OPM simulation results

        Args:
            case_name: Base name of the simulation case

        Returns:
            Dictionary with production data
        """
        print("\nParsing simulation results...")

        try:
            from resdata.summary import Summary

            # Load summary file
            summary = Summary(f"{case_name}.UNSMRY")

            # Extract production data
            time_days = summary.days

            # Oil production rates
            oil_rates = {}
            for well in self.producer_names:
                key = f"WOPR:{well}"
                if summary.has_key(key):
                    oil_rates[well] = summary.get_values(key)

            # Water production rates
            water_rates = {}
            for well in self.producer_names:
                key = f"WWPR:{well}"
                if summary.has_key(key):
                    water_rates[well] = summary.get_values(key)

            # Injection rates
            injection_rates = {}
            for well in self.injector_names:
                key = f"WWIR:{well}"
                if summary.has_key(key):
                    injection_rates[well] = summary.get_values(key)

            # Field totals
            field_oil = summary.get_values("FOPR") if summary.has_key("FOPR") else None
            field_water = summary.get_values("FWPR") if summary.has_key("FWPR") else None
            field_injection = summary.get_values("FWIR") if summary.has_key("FWIR") else None

            # Cumulative production
            cum_oil = summary.get_values("FOPT") if summary.has_key("FOPT") else None
            cum_water = summary.get_values("FWPT") if summary.has_key("FWPT") else None

            results = {
                'time_days': time_days,
                'oil_rates': oil_rates,
                'water_rates': water_rates,
                'injection_rates': injection_rates,
                'field_oil_rate': field_oil,
                'field_water_rate': field_water,
                'field_injection_rate': field_injection,
                'cumulative_oil': cum_oil,
                'cumulative_water': cum_water
            }

            print(f"✓ Parsed {len(time_days)} timesteps")
            return results

        except Exception as e:
            print(f"✗ Error parsing results: {e}")
            return None

    def compare_with_surrogate(self,
                               opm_results: Dict,
                               surrogate_predictions: Dict) -> Dict:
        """
        Compare OPM simulation results with surrogate model predictions

        Args:
            opm_results: Results from OPM simulation
            surrogate_predictions: Predictions from surrogate model

        Returns:
            Comparison metrics
        """
        print("\n" + "="*60)
        print("Comparing OPM Results with Surrogate Predictions")
        print("="*60)

        # Convert to numpy arrays for easier comparison
        opm_oil_total = sum([np.sum(rates) for rates in opm_results['oil_rates'].values()])
        opm_water_total = sum([np.sum(rates) for rates in opm_results['water_rates'].values()])

        # Calculate metrics
        oil_error = abs(opm_oil_total - surrogate_predictions['total_oil_production']) / opm_oil_total
        water_error = abs(opm_water_total - surrogate_predictions['total_water_production']) / opm_water_total

        # Water cut comparison
        opm_water_cut = opm_water_total / (opm_oil_total + opm_water_total)
        surrogate_water_cut = surrogate_predictions['total_water_production'] / \
                            (surrogate_predictions['total_oil_production'] +
                             surrogate_predictions['total_water_production'])

        comparison = {
            'opm_oil_total': opm_oil_total,
            'surrogate_oil_total': surrogate_predictions['total_oil_production'],
            'oil_error_percent': oil_error * 100,
            'opm_water_total': opm_water_total,
            'surrogate_water_total': surrogate_predictions['total_water_production'],
            'water_error_percent': water_error * 100,
            'opm_water_cut': opm_water_cut,
            'surrogate_water_cut': surrogate_water_cut,
            'water_cut_error': abs(opm_water_cut - surrogate_water_cut) * 100
        }

        print("\nComparison Results:")
        print("-" * 40)
        print(f"Oil Production:")
        print(f"  OPM:       {opm_oil_total:,.0f} bbl")
        print(f"  Surrogate: {surrogate_predictions['total_oil_production']:,.0f} bbl")
        print(f"  Error:     {oil_error:.1%}")
        print(f"\nWater Production:")
        print(f"  OPM:       {opm_water_total:,.0f} bbl")
        print(f"  Surrogate: {surrogate_predictions['total_water_production']:,.0f} bbl")
        print(f"  Error:     {water_error:.1%}")
        print(f"\nWater Cut:")
        print(f"  OPM:       {opm_water_cut:.1%}")
        print(f"  Surrogate: {surrogate_water_cut:.1%}")
        print(f"  Error:     {abs(opm_water_cut - surrogate_water_cut):.1%}")

        return comparison

    def visualize_validation_results(self,
                                    opm_results: Dict,
                                    surrogate_predictions: Dict,
                                    comparison: Dict,
                                    save_path: Optional[str] = None):
        """
        Visualize validation results
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))

        # 1. Field oil rate comparison
        ax = axes[0, 0]
        if opm_results['field_oil_rate'] is not None:
            ax.plot(opm_results['time_days'], opm_results['field_oil_rate'],
                   'b-', linewidth=2, label='OPM')
            # Note: We'd need time-series surrogate predictions for direct comparison
            ax.set_xlabel('Time (days)')
            ax.set_ylabel('Oil Rate (m³/day)')
            ax.set_title('Field Oil Production Rate')
            ax.legend()
            ax.grid(True, alpha=0.3)

        # 2. Field water rate comparison
        ax = axes[0, 1]
        if opm_results['field_water_rate'] is not None:
            ax.plot(opm_results['time_days'], opm_results['field_water_rate'],
                   'b-', linewidth=2, label='OPM')
            ax.set_xlabel('Time (days)')
            ax.set_ylabel('Water Rate (m³/day)')
            ax.set_title('Field Water Production Rate')
            ax.legend()
            ax.grid(True, alpha=0.3)

        # 3. Water cut evolution
        ax = axes[0, 2]
        if opm_results['field_oil_rate'] is not None and opm_results['field_water_rate'] is not None:
            water_cut = opm_results['field_water_rate'] / \
                       (opm_results['field_oil_rate'] + opm_results['field_water_rate'] + 1e-8)
            ax.plot(opm_results['time_days'], water_cut, 'r-', linewidth=2)
            ax.axhline(y=comparison['surrogate_water_cut'], color='g', linestyle='--',
                      label=f'Surrogate Avg: {comparison["surrogate_water_cut"]:.1%}')
            ax.set_xlabel('Time (days)')
            ax.set_ylabel('Water Cut')
            ax.set_title('Water Cut Evolution')
            ax.legend()
            ax.grid(True, alpha=0.3)

        # 4. Cumulative oil production
        ax = axes[1, 0]
        if opm_results['cumulative_oil'] is not None:
            ax.plot(opm_results['time_days'], opm_results['cumulative_oil'],
                   'g-', linewidth=2, label='OPM')
            ax.axhline(y=surrogate_predictions['total_oil_production'],
                      color='r', linestyle='--', label='Surrogate Prediction')
            ax.set_xlabel('Time (days)')
            ax.set_ylabel('Cumulative Oil (m³)')
            ax.set_title('Cumulative Oil Production')
            ax.legend()
            ax.grid(True, alpha=0.3)

        # 5. Cumulative water production
        ax = axes[1, 1]
        if opm_results['cumulative_water'] is not None:
            ax.plot(opm_results['time_days'], opm_results['cumulative_water'],
                   'b-', linewidth=2, label='OPM')
            ax.axhline(y=surrogate_predictions['total_water_production'],
                      color='r', linestyle='--', label='Surrogate Prediction')
            ax.set_xlabel('Time (days)')
            ax.set_ylabel('Cumulative Water (m³)')
            ax.set_title('Cumulative Water Production')
            ax.legend()
            ax.grid(True, alpha=0.3)

        # 6. Error summary
        ax = axes[1, 2]
        categories = ['Oil\nProduction', 'Water\nProduction', 'Water Cut']
        errors = [comparison['oil_error_percent'],
                 comparison['water_error_percent'],
                 comparison['water_cut_error']]
        colors = ['green' if e < 10 else 'orange' if e < 20 else 'red' for e in errors]

        bars = ax.bar(categories, errors, color=colors)
        ax.set_ylabel('Error (%)')
        ax.set_title('Prediction Error Summary')
        ax.axhline(y=10, color='g', linestyle='--', alpha=0.5, label='10% threshold')
        ax.axhline(y=20, color='orange', linestyle='--', alpha=0.5, label='20% threshold')

        # Add value labels on bars
        for bar, error in zip(bars, errors):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{error:.1f}%', ha='center', va='bottom')

        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.suptitle('OPM Validation Results', fontsize=16, fontweight='bold')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def run_complete_validation(self, optimal_controls_file: str) -> Dict:
        """
        Run complete validation workflow

        Args:
            optimal_controls_file: Path to JSON file with optimal controls

        Returns:
            Validation results
        """
        print("\n" + "="*80)
        print("COMPLETE VALIDATION WORKFLOW")
        print("="*80)

        # Load optimal controls
        with open(optimal_controls_file, 'r') as f:
            optimal_controls = json.load(f)

        # Create optimized deck
        deck_path = self.create_optimized_deck(optimal_controls)

        # Run OPM simulation
        opm_results = self.run_opm_simulation(deck_path)

        if opm_results is None:
            print("✗ OPM simulation failed")
            return None

        # Compare with surrogate predictions
        comparison = self.compare_with_surrogate(opm_results, optimal_controls)

        # Visualize results
        self.visualize_validation_results(
            opm_results,
            optimal_controls,
            comparison,
            os.path.join(self.output_dir, 'validation_plots.png')
        )

        # Save validation results
        validation_results = {
            'optimal_controls': optimal_controls,
            'comparison': comparison,
            'validation_date': datetime.now().isoformat()
        }

        with open(os.path.join(self.output_dir, 'validation_results.json'), 'w') as f:
            json.dump(validation_results, f, indent=2)

        print(f"\n✓ Validation complete. Results saved to {self.output_dir}/")

        # Overall assessment
        print("\n" + "="*60)
        print("VALIDATION ASSESSMENT")
        print("="*60)

        if comparison['oil_error_percent'] < 10 and comparison['water_error_percent'] < 15:
            print("✓ EXCELLENT: Surrogate predictions are highly accurate!")
            print("  The optimization results can be trusted for field implementation.")
        elif comparison['oil_error_percent'] < 15 and comparison['water_error_percent'] < 20:
            print("✓ GOOD: Surrogate predictions are reasonably accurate.")
            print("  Consider fine-tuning the model for better water prediction.")
        else:
            print("⚠ NEEDS IMPROVEMENT: Significant discrepancies detected.")
            print("  Consider retraining the surrogate model with more data.")

        return validation_results


if __name__ == "__main__":
    # Example usage
    validator = OPMValidator()

    # Assume we have optimal controls saved from optimization
    # validator.run_complete_validation('optimal_controls.json')