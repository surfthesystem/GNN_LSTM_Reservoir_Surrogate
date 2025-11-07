"""
Scenario Generator for Reservoir Simulation Training Data

Generates 400 scenarios in 3 stages:
- Stage 1 (150): Coarse sampling with stratification by VRR and strategy
- Stage 2 (150): Refinement targeting under-represented regions
- Stage 3 (100): Edge cases including shut-ins, rapid changes, constraints

Author: Generated for Neural Network Training
Date: 2025-10-31
"""

import numpy as np
import json
import yaml
from pathlib import Path
from typing import Dict, List
import argparse

from control_parameterization import ControlParameterization


class ScenarioGenerator:
    """
    Generate training scenarios for neural network proxy model
    """

    def __init__(self, config_path: str, output_dir: str, seed: int = 42):
        """
        Initialize scenario generator

        Args:
            config_path: Path to well_groups_config.yaml
            output_dir: Directory to save scenarios
            seed: Random seed for reproducibility
        """
        self.config_path = config_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.seed = seed
        np.random.seed(seed)

        # Initialize control parameterization
        self.param = ControlParameterization(config_path)

        # Load configuration for scenario counts
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)

        scenario_config = config['scenario_generation']
        self.n_stage1 = scenario_config['stage_1_coarse']
        self.n_stage2 = scenario_config['stage_2_refinement']
        self.n_stage3 = scenario_config['stage_3_edge_cases']
        self.total_scenarios = scenario_config['total_scenarios']

        print(f"\n{'='*70}")
        print("SCENARIO GENERATOR INITIALIZED")
        print(f"{'='*70}")
        print(f"Configuration:")
        print(f"  Stage 1 (Coarse): {self.n_stage1} scenarios")
        print(f"  Stage 2 (Refinement): {self.n_stage2} scenarios")
        print(f"  Stage 3 (Edge cases): {self.n_stage3} scenarios")
        print(f"  Total: {self.total_scenarios} scenarios")
        print(f"  Output directory: {self.output_dir}")

    def generate_stage1_coarse(self) -> List[Dict]:
        """
        Stage 1: Coarse sampling with stratification

        Stratify by:
        - VRR: Low (1.0-1.1), Medium (1.1-1.2), High (1.2-1.3)
        - Strategy: Aggressive early, Moderate, Conservative early
        """
        print(f"\n{'='*70}")
        print("STAGE 1: COARSE SAMPLING")
        print(f"{'='*70}")

        scenarios = []

        # VRR stratification
        vrr_bins = [
            ('low', 1.0, 1.1, self.n_stage1 // 3),
            ('medium', 1.1, 1.2, self.n_stage1 // 3),
            ('high', 1.2, 1.3, self.n_stage1 - 2 * (self.n_stage1 // 3))
        ]

        scenario_id = 1

        for vrr_category, vrr_min, vrr_max, n_scenarios in vrr_bins:
            print(f"\n  Generating {n_scenarios} scenarios with {vrr_category.upper()} VRR ({vrr_min:.1f}-{vrr_max:.1f})...")

            # Sample parameters using LHS
            samples = self.param.sample_parameters(
                n_samples=n_scenarios,
                method='lhs',
                seed=self.seed + scenario_id
            )

            # Generate scenarios
            for i in range(n_scenarios):
                vrr = np.random.uniform(vrr_min, vrr_max)

                scenario = self.param.create_scenario(
                    params=samples[i],
                    scenario_id=scenario_id,
                    vrr=vrr,
                    apply_vrr=True
                )

                # Add metadata
                scenario['stage'] = 1
                scenario['vrr_category'] = vrr_category
                scenario['strategy'] = self._assign_strategy(scenario_id, n_scenarios)

                scenarios.append(scenario)

                if scenario_id % 50 == 0:
                    print(f"    Generated {scenario_id}/{self.n_stage1} scenarios...")

                scenario_id += 1

        print(f"\n  ✓ Stage 1 complete: {len(scenarios)} scenarios generated")
        return scenarios

    def _assign_strategy(self, scenario_id: int, total: int) -> str:
        """
        Assign operational strategy for diversity

        Args:
            scenario_id: Current scenario ID
            total: Total scenarios in this batch

        Returns:
            Strategy string: 'aggressive', 'moderate', or 'conservative'
        """
        # Distribute evenly
        if (scenario_id % 3) == 0:
            return 'aggressive_early'
        elif (scenario_id % 3) == 1:
            return 'moderate'
        else:
            return 'conservative_early'

    def generate_stage2_refinement(self, stage1_scenarios: List[Dict]) -> List[Dict]:
        """
        Stage 2: Refinement sampling

        Add scenarios in under-represented regions and boundary conditions
        """
        print(f"\n{'='*70}")
        print("STAGE 2: REFINEMENT SAMPLING")
        print(f"{'='*70}")

        scenarios = []
        scenario_id = self.n_stage1 + 1

        # Split into sub-strategies
        n_boundary = int(self.n_stage2 * 0.4)  # 40% near boundaries
        n_uniform = self.n_stage2 - n_boundary  # 60% uniform refinement

        print(f"\n  Generating {n_uniform} uniform refinement scenarios...")

        # Uniform refinement using LHS
        samples = self.param.sample_parameters(
            n_samples=n_uniform,
            method='lhs',
            seed=self.seed + scenario_id
        )

        for i in range(n_uniform):
            vrr = np.random.uniform(1.0, 1.3)

            scenario = self.param.create_scenario(
                params=samples[i],
                scenario_id=scenario_id,
                vrr=vrr,
                apply_vrr=True
            )

            scenario['stage'] = 2
            scenario['substage'] = 'uniform_refinement'

            scenarios.append(scenario)

            if scenario_id % 50 == 0:
                print(f"    Generated {scenario_id - self.n_stage1}/{self.n_stage2} scenarios...")

            scenario_id += 1

        # Boundary scenarios
        print(f"\n  Generating {n_boundary} boundary scenarios...")

        for i in range(n_boundary):
            # Sample near constraint boundaries
            scenario = self._generate_boundary_scenario(scenario_id)
            scenarios.append(scenario)

            if scenario_id % 50 == 0:
                print(f"    Generated {scenario_id - self.n_stage1}/{self.n_stage2} scenarios...")

            scenario_id += 1

        print(f"\n  ✓ Stage 2 complete: {len(scenarios)} scenarios generated")
        return scenarios

    def _generate_boundary_scenario(self, scenario_id: int) -> Dict:
        """
        Generate scenario near constraint boundaries

        Focuses on:
        - BHP near minimum (185 bara)
        - Injection rates near maximum
        - VRR at extremes (1.0 or 1.3)
        """
        lower, upper = self.param.get_parameter_bounds()

        # Sample uniformly first
        params = np.random.uniform(lower, upper)

        # Push some parameters to boundaries
        n_push = int(len(params) * 0.3)  # Push 30% of parameters
        push_indices = np.random.choice(len(params), n_push, replace=False)

        for idx in push_indices:
            if np.random.rand() < 0.5:
                # Push to lower bound
                params[idx] = lower[idx] + (upper[idx] - lower[idx]) * 0.05
            else:
                # Push to upper bound
                params[idx] = upper[idx] - (upper[idx] - lower[idx]) * 0.05

        # VRR at extremes
        vrr = 1.0 if np.random.rand() < 0.5 else 1.3

        scenario = self.param.create_scenario(
            params=params,
            scenario_id=scenario_id,
            vrr=vrr,
            apply_vrr=True
        )

        scenario['stage'] = 2
        scenario['substage'] = 'boundary'

        return scenario

    def generate_stage3_edge_cases(self) -> List[Dict]:
        """
        Stage 3: Edge cases and constraint violations

        Includes:
        - Well shut-ins (5%)
        - Rapid rate changes (5%)
        - Early breakthrough scenarios (aggressive BHP)
        - Constraint violations (10%)
        - Cyclic injection (20%)
        """
        print(f"\n{'='*70}")
        print("STAGE 3: EDGE CASES")
        print(f"{'='*70}")

        scenarios = []
        scenario_id = self.n_stage1 + self.n_stage2 + 1

        # Define edge case distribution
        n_shutins = int(self.n_stage3 * 0.05)
        n_rapid = int(self.n_stage3 * 0.05)
        n_aggressive = int(self.n_stage3 * 0.10)
        n_violations = int(self.n_stage3 * 0.10)
        n_cyclic = int(self.n_stage3 * 0.20)
        n_normal = self.n_stage3 - (n_shutins + n_rapid + n_aggressive + n_violations + n_cyclic)

        print(f"\n  Distribution:")
        print(f"    Well shut-ins: {n_shutins}")
        print(f"    Rapid changes: {n_rapid}")
        print(f"    Aggressive early: {n_aggressive}")
        print(f"    Constraint violations: {n_violations}")
        print(f"    Cyclic injection: {n_cyclic}")
        print(f"    Normal edge cases: {n_normal}")

        # Well shut-ins
        print(f"\n  Generating {n_shutins} well shut-in scenarios...")
        for i in range(n_shutins):
            scenario = self._generate_shutin_scenario(scenario_id)
            scenarios.append(scenario)
            scenario_id += 1

        # Rapid changes
        print(f"  Generating {n_rapid} rapid change scenarios...")
        for i in range(n_rapid):
            scenario = self._generate_rapid_change_scenario(scenario_id)
            scenarios.append(scenario)
            scenario_id += 1

        # Aggressive early production
        print(f"  Generating {n_aggressive} aggressive early scenarios...")
        for i in range(n_aggressive):
            scenario = self._generate_aggressive_scenario(scenario_id)
            scenarios.append(scenario)
            scenario_id += 1

        # Constraint violations
        print(f"  Generating {n_violations} constraint violation scenarios...")
        for i in range(n_violations):
            scenario = self._generate_violation_scenario(scenario_id)
            scenarios.append(scenario)
            scenario_id += 1

        # Cyclic injection
        print(f"  Generating {n_cyclic} cyclic injection scenarios...")
        for i in range(n_cyclic):
            scenario = self._generate_cyclic_scenario(scenario_id)
            scenarios.append(scenario)
            scenario_id += 1

        # Normal edge cases
        print(f"  Generating {n_normal} normal edge case scenarios...")
        samples = self.param.sample_parameters(n_samples=n_normal, method='lhs', seed=self.seed + scenario_id)

        for i in range(n_normal):
            vrr = np.random.uniform(1.0, 1.3)

            scenario = self.param.create_scenario(
                params=samples[i],
                scenario_id=scenario_id,
                vrr=vrr,
                apply_vrr=True
            )

            scenario['stage'] = 3
            scenario['edge_case'] = 'normal'

            scenarios.append(scenario)
            scenario_id += 1

        print(f"\n  ✓ Stage 3 complete: {len(scenarios)} scenarios generated")
        return scenarios

    def _generate_shutin_scenario(self, scenario_id: int) -> Dict:
        """Generate scenario with well shut-ins"""
        lower, upper = self.param.get_parameter_bounds()
        params = np.random.uniform(lower, upper)

        vrr = np.random.uniform(1.0, 1.3)
        scenario = self.param.create_scenario(params, scenario_id, vrr, apply_vrr=True)

        # Randomly shut in 1-3 producers for periods 3-10 (months 9-30)
        n_shutins = np.random.randint(1, 4)
        shutin_wells = np.random.choice(self.param.n_producers, n_shutins, replace=False)
        shutin_start = np.random.randint(3, 8)
        shutin_duration = np.random.randint(2, 5)

        # Apply shut-ins
        prod_bhps = np.array(scenario['producer_bhps'])
        for well in shutin_wells:
            prod_bhps[shutin_start:shutin_start+shutin_duration, well] = 999.0  # Very high BHP = shut-in

        scenario['producer_bhps'] = prod_bhps.tolist()
        scenario['stage'] = 3
        scenario['edge_case'] = 'well_shutin'
        scenario['shutin_wells'] = shutin_wells.tolist()

        return scenario

    def _generate_rapid_change_scenario(self, scenario_id: int) -> Dict:
        """Generate scenario with rapid rate/pressure changes"""
        lower, upper = self.param.get_parameter_bounds()
        params = np.random.uniform(lower, upper)

        vrr = np.random.uniform(1.0, 1.3)
        scenario = self.param.create_scenario(params, scenario_id, vrr, apply_vrr=True)

        # Apply step change at random period
        change_period = np.random.randint(5, 15)

        inj_rates = np.array(scenario['injector_rates'])
        prod_bhps = np.array(scenario['producer_bhps'])

        # ±30% step change in injection
        inj_rates[change_period:, :] *= np.random.uniform(0.7, 1.3)

        # ±10 bar step change in BHP
        prod_bhps[change_period:, :] += np.random.uniform(-10, 10)

        scenario['injector_rates'] = inj_rates.tolist()
        scenario['producer_bhps'] = prod_bhps.tolist()
        scenario['stage'] = 3
        scenario['edge_case'] = 'rapid_change'

        return scenario

    def _generate_aggressive_scenario(self, scenario_id: int) -> Dict:
        """Generate aggressive early production scenario (high drawdown)"""
        lower, upper = self.param.get_parameter_bounds()
        params = np.random.uniform(lower, upper)

        # Low VRR for aggressive depletion
        vrr = np.random.uniform(1.0, 1.05)

        scenario = self.param.create_scenario(params, scenario_id, vrr, apply_vrr=True)

        # Force low BHP in first 6 periods (18 months)
        prod_bhps = np.array(scenario['producer_bhps'])
        prod_bhps[:6, :] = np.random.uniform(185, 190)  # Very low (near bubble point)

        scenario['producer_bhps'] = prod_bhps.tolist()
        scenario['stage'] = 3
        scenario['edge_case'] = 'aggressive_early'

        return scenario

    def _generate_violation_scenario(self, scenario_id: int) -> Dict:
        """Generate scenario that violates constraints"""
        lower, upper = self.param.get_parameter_bounds()
        params = np.random.uniform(lower, upper)

        vrr = np.random.uniform(1.0, 1.3)
        scenario = self.param.create_scenario(params, scenario_id, vrr, apply_vrr=True)

        # Violate BHP constraint (below bubble point) for 2-3 periods
        prod_bhps = np.array(scenario['producer_bhps'])
        violation_period = np.random.randint(5, 15)
        prod_bhps[violation_period:violation_period+2, :] = np.random.uniform(175, 182)  # Below min (185)

        scenario['producer_bhps'] = prod_bhps.tolist()
        scenario['stage'] = 3
        scenario['edge_case'] = 'constraint_violation'

        return scenario

    def _generate_cyclic_scenario(self, scenario_id: int) -> Dict:
        """Generate cyclic injection scenario"""
        lower, upper = self.param.get_parameter_bounds()
        params = np.random.uniform(lower, upper)

        vrr = np.random.uniform(1.1, 1.25)
        scenario = self.param.create_scenario(params, scenario_id, vrr, apply_vrr=True)

        # Apply sinusoidal modulation to injection rates
        inj_rates = np.array(scenario['injector_rates'])
        times = np.array(scenario['period_times'])

        # Cycle period: 6-12 months
        cycle_period = np.random.uniform(0.5, 1.0)  # years
        amplitude = 0.20  # ±20% variation

        for i in range(inj_rates.shape[1]):
            modulation = 1.0 + amplitude * np.sin(2 * np.pi * times / cycle_period)
            inj_rates[:, i] *= modulation

        scenario['injector_rates'] = inj_rates.tolist()
        scenario['stage'] = 3
        scenario['edge_case'] = 'cyclic_injection'

        return scenario

    def save_scenarios(self, scenarios: List[Dict]):
        """
        Save scenarios to JSON files

        Args:
            scenarios: List of scenario dictionaries
        """
        print(f"\n{'='*70}")
        print("SAVING SCENARIOS")
        print(f"{'='*70}")

        # Create subdirectories for each stage
        stage_dirs = {
            1: self.output_dir / 'stage1_coarse',
            2: self.output_dir / 'stage2_refinement',
            3: self.output_dir / 'stage3_edge_cases'
        }

        for stage_dir in stage_dirs.values():
            stage_dir.mkdir(exist_ok=True)

        # Save individual scenarios
        for scenario in scenarios:
            stage = scenario['stage']
            scenario_file = stage_dirs[stage] / f'scenario_{scenario["scenario_id"]:04d}.json'

            with open(scenario_file, 'w') as f:
                json.dump(scenario, f, indent=2)

        # Save master index
        index = {
            'total_scenarios': len(scenarios),
            'stages': {
                1: {'count': self.n_stage1, 'description': 'Coarse sampling with VRR stratification'},
                2: {'count': self.n_stage2, 'description': 'Refinement and boundary scenarios'},
                3: {'count': self.n_stage3, 'description': 'Edge cases and constraint violations'}
            },
            'scenario_ids': [s['scenario_id'] for s in scenarios],
            'dimensionality': self.param.total_params,
            'seed': self.seed
        }

        index_file = self.output_dir / 'scenario_index.json'
        with open(index_file, 'w') as f:
            json.dump(index, f, indent=2)

        print(f"\n  Saved {len(scenarios)} scenarios")
        print(f"  Stage 1: {self.n_stage1} scenarios in {stage_dirs[1]}")
        print(f"  Stage 2: {self.n_stage2} scenarios in {stage_dirs[2]}")
        print(f"  Stage 3: {self.n_stage3} scenarios in {stage_dirs[3]}")
        print(f"  Master index: {index_file}")

    def generate_all(self) -> List[Dict]:
        """
        Generate all scenarios (all 3 stages)

        Returns:
            List of all scenario dictionaries
        """
        print(f"\n{'='*70}")
        print("GENERATING ALL SCENARIOS")
        print(f"{'='*70}")

        all_scenarios = []

        # Stage 1
        stage1 = self.generate_stage1_coarse()
        all_scenarios.extend(stage1)

        # Stage 2
        stage2 = self.generate_stage2_refinement(stage1)
        all_scenarios.extend(stage2)

        # Stage 3
        stage3 = self.generate_stage3_edge_cases()
        all_scenarios.extend(stage3)

        print(f"\n{'='*70}")
        print(f"✓ ALL SCENARIOS GENERATED")
        print(f"{'='*70}")
        print(f"  Total: {len(all_scenarios)} scenarios")
        print(f"  Stage 1: {len(stage1)} scenarios")
        print(f"  Stage 2: {len(stage2)} scenarios")
        print(f"  Stage 3: {len(stage3)} scenarios")

        return all_scenarios


def main():
    """Main execution"""
    parser = argparse.ArgumentParser(description='Generate reservoir simulation scenarios')
    parser.add_argument('--config', type=str, default='well_groups_config.yaml',
                       help='Path to well groups configuration')
    parser.add_argument('--output-dir', type=str, default='scenarios',
                       help='Output directory for scenarios')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    parser.add_argument('--visualize', action='store_true',
                       help='Create visualizations for sample scenarios')

    args = parser.parse_args()

    # Initialize generator
    generator = ScenarioGenerator(
        config_path=args.config,
        output_dir=args.output_dir,
        seed=args.seed
    )

    # Generate all scenarios
    scenarios = generator.generate_all()

    # Save scenarios
    generator.save_scenarios(scenarios)

    # Visualize samples
    if args.visualize:
        print(f"\n{'='*70}")
        print("CREATING VISUALIZATIONS")
        print(f"{'='*70}")

        viz_dir = Path(args.output_dir) / 'visualizations'
        viz_dir.mkdir(exist_ok=True)

        # Visualize 6 scenarios (2 per stage)
        sample_ids = [1, 75, 151, 225, 301, 375]

        for sid in sample_ids:
            scenario = scenarios[sid-1]
            viz_file = viz_dir / f'scenario_{sid:04d}_controls.png'
            generator.param.visualize_scenario(scenario, viz_file)

        print(f"  Created {len(sample_ids)} visualizations in {viz_dir}")

    print(f"\n{'='*70}")
    print("✓ SCENARIO GENERATION COMPLETE")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
