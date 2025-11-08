"""
Production Optimization Module using GNN-LSTM Surrogate Model
==============================================================

This module implements state-of-the-art optimization algorithms to find optimal well control
strategies that maximize Net Present Value (NPV) by balancing oil revenue against water
handling costs. The optimization leverages the fast GNN-LSTM surrogate model to evaluate
thousands of control scenarios efficiently.

Key Features:
------------
1. **Multi-Algorithm Support**:
   - Particle Swarm Optimization (PSO): Swarm intelligence for global optimization
   - Genetic Algorithm (GA): Evolution-inspired optimization
   - Differential Evolution (DE): Advanced evolutionary algorithm
   - Extensible to other methods (Bayesian optimization, gradient-based)

2. **Dual Objective Function**:
   - Maximize: Oil production revenue
   - Minimize: Water handling and disposal costs
   - NPV = Σ(Oil_Revenue - Water_Cost) × Discount_Factor

3. **Operational Constraints**:
   - BHP limits (100-250 bar)
   - Injection rate limits (200-500 m³/day)
   - Maximum water cut (95%)
   - Minimum oil production rates
   - Field-wide water handling capacity

4. **Time-Varying Controls**:
   - Dynamic BHP and injection schedules
   - Multiple control periods over field life
   - Smooth control transitions

Usage Example:
-------------
```python
from optimization.scripts.production_optimizer import ProductionOptimizer, OptimizationConfig

# Configure optimization
config = OptimizationConfig(
    oil_price=80.0,  # $/bbl
    water_handling_cost=5.0,  # $/bbl
    num_control_periods=20,
    max_iterations=100
)

# Initialize optimizer
optimizer = ProductionOptimizer(evaluator, config)

# Run optimization
pso_result = optimizer.optimize_pso()
ga_result = optimizer.optimize_genetic()
de_result = optimizer.optimize_differential_evolution()

# Compare and visualize results
results = [pso_result, ga_result, de_result]
best = optimizer.visualize_optimization_results(results)

# Save optimal controls for OPM validation
optimizer.save_optimal_controls(best, 'optimal_controls.json')
```

Technical Details:
-----------------
- Uses normalized control space [0,1] for algorithm stability
- Implements penalty functions for constraint handling
- Supports parallel evaluation on multiple CPU cores
- Includes convergence monitoring and early stopping

Author: Reservoir ML Team
Date: November 2024
Version: 1.0
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional, Callable, Union
import json
import os
from tqdm import tqdm
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')


@dataclass
class OptimizationConfig:
    """
    Configuration parameters for production optimization.

    This dataclass encapsulates all optimization settings including economic
    parameters, operational constraints, and algorithm hyperparameters.

    Attributes:
        Well Control Bounds:
            bhp_min: Minimum bottom-hole pressure (bar)
            bhp_max: Maximum bottom-hole pressure (bar)
            inj_rate_min: Minimum injection rate (m³/day)
            inj_rate_max: Maximum injection rate (m³/day)

        Economic Parameters:
            oil_price: Oil selling price ($/bbl)
            water_handling_cost: Cost to handle/dispose water ($/bbl)
            discount_rate: Annual discount rate for NPV calculation

        Optimization Settings:
            num_control_periods: Number of control timesteps
            time_horizon: Total optimization period (days)
            population_size: Population/swarm size for algorithms
            max_iterations: Maximum optimization iterations
            convergence_tol: Convergence tolerance

        Operational Constraints:
            max_water_cut: Maximum allowed water cut fraction
            min_oil_rate: Minimum oil rate per well (bbl/day)
            max_field_water_rate: Field water handling capacity (bbl/day)
    """
    # Well control bounds
    bhp_min: float = 100.0  # bar - Minimum safe operating pressure
    bhp_max: float = 250.0  # bar - Maximum safe operating pressure
    inj_rate_min: float = 200.0  # m³/day - Minimum effective injection
    inj_rate_max: float = 500.0  # m³/day - Maximum pump capacity

    # Economic parameters
    oil_price: float = 80.0  # $/bbl - Market oil price
    water_handling_cost: float = 5.0  # $/bbl - Treatment/disposal cost
    discount_rate: float = 0.10  # Annual discount rate (10%)

    # Optimization parameters
    num_control_periods: int = 20  # Control changes every 6 months
    time_horizon: int = 3650  # days (10 years field life)

    # Algorithm parameters
    population_size: int = 50  # Population/swarm size
    max_iterations: int = 100  # Maximum generations/iterations
    convergence_tol: float = 1e-6  # Stop if improvement < tolerance

    # Operational constraints
    max_water_cut: float = 0.95  # 95% water cut limit
    min_oil_rate: float = 10.0  # Minimum economic oil rate (bbl/day)
    max_field_water_rate: float = 5000.0  # Water handling capacity (bbl/day)


class SurrogateEvaluator:
    """
    Wrapper class for evaluating production using the trained surrogate model.

    This class handles the interface between optimization algorithms and the
    GNN-LSTM surrogate model. It prepares input features, runs inference,
    and returns production predictions.

    Attributes:
        model: Trained GNN-LSTM surrogate model
        graph_data: Graph connectivity (P2P and I2P edges)
        normalization_stats: Feature normalization statistics
        device: Computation device (CPU/GPU)
    """

    def __init__(self,
                model: nn.Module,
                graph_data: Dict,
                normalization_stats: Dict,
                device: str = 'cpu'):
        """
        Initialize the surrogate evaluator.

        Args:
            model: Trained GNN-LSTM surrogate model
            graph_data: Dictionary containing graph edge indices
            normalization_stats: Dictionary with mean/std for normalization
            device: Torch device ('cpu' or 'cuda')
        """
        self.model = model.to(device)
        self.model.eval()  # Set to evaluation mode
        self.graph_data = graph_data
        self.normalization_stats = normalization_stats
        self.device = device

        # Network dimensions
        self.num_producers = 24
        self.num_injectors = 6
        self.num_timesteps = 31  # Model temporal resolution

    def evaluate_controls(self,
                         producer_bhps: np.ndarray,
                         injector_rates: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Evaluate production for given well control settings.

        This method takes control schedules and returns predicted oil and water
        production rates for all wells over time.

        Args:
            producer_bhps: BHP for each producer at each control period
                          Shape: (24, num_control_periods)
            injector_rates: Injection rates for each injector
                           Shape: (6, num_control_periods)

        Returns:
            Tuple containing:
                - oil_production: Array of shape (31, 24) with oil rates (m³/day)
                - water_production: Array of shape (31, 24) with water rates (m³/day)

        Example:
            >>> bhps = np.random.uniform(100, 250, (24, 20))
            >>> rates = np.random.uniform(200, 500, (6, 20))
            >>> oil, water = evaluator.evaluate_controls(bhps, rates)
        """
        # Interpolate controls to match model's temporal resolution
        # This ensures smooth transitions between control periods
        producer_bhps_interp = self._interpolate_controls(
            producer_bhps, self.num_timesteps
        )
        injector_rates_interp = self._interpolate_controls(
            injector_rates, self.num_timesteps
        )

        # Prepare input batch for the model
        batch = self._prepare_batch(producer_bhps_interp, injector_rates_interp)

        # Run surrogate model inference
        with torch.no_grad():
            oil_pred, water_pred = self.model(batch)

        # Return numpy arrays (remove batch dimension)
        return oil_pred.cpu().numpy()[0], water_pred.cpu().numpy()[0]

    def _interpolate_controls(self,
                             controls: np.ndarray,
                             target_timesteps: int) -> np.ndarray:
        """
        Interpolate control values to target temporal resolution.

        Uses linear interpolation to create smooth control trajectories
        between discrete control periods.

        Args:
            controls: Control values of shape (num_wells, num_control_periods)
            target_timesteps: Target number of timesteps

        Returns:
            Interpolated controls of shape (num_wells, target_timesteps)
        """
        num_wells, num_controls = controls.shape
        interpolated = np.zeros((num_wells, target_timesteps))

        for well in range(num_wells):
            # Create interpolation points
            x_orig = np.linspace(0, 1, num_controls)
            x_new = np.linspace(0, 1, target_timesteps)

            # Linear interpolation for smooth transitions
            interpolated[well] = np.interp(x_new, x_orig, controls[well])

        return interpolated

    def _prepare_batch(self,
                      producer_bhps: np.ndarray,
                      injector_rates: np.ndarray) -> Dict[str, torch.Tensor]:
        """
        Prepare input batch for surrogate model.

        Constructs the full feature tensors including static reservoir properties,
        dynamic well controls, and graph connectivity.

        Args:
            producer_bhps: Interpolated producer BHPs (24, 31)
            injector_rates: Interpolated injection rates (6, 31)

        Returns:
            Dictionary with model input tensors
        """
        batch_size = 1
        T = self.num_timesteps

        # Initialize feature arrays
        producer_features = np.zeros((batch_size, T, self.num_producers, 10))
        injector_features = np.zeros((batch_size, T, self.num_injectors, 8))

        # Populate features for each timestep
        for t in range(T):
            # Dynamic controls
            producer_features[0, t, :, 0] = producer_bhps[:, t]  # BHP
            injector_features[0, t, :, 0] = injector_rates[:, t]  # Rate

            # Static reservoir properties (simplified for optimization)
            # In practice, these would come from the actual reservoir model
            producer_features[0, t, :, 1] = 100.0  # Permeability (mD)
            producer_features[0, t, :, 2] = 0.25   # Porosity
            producer_features[0, t, :, 3] = 0.0    # Initial oil cumulative
            producer_features[0, t, :, 4] = 0.0    # Initial water cumulative

            injector_features[0, t, :, 1] = 100.0  # Permeability
            injector_features[0, t, :, 2] = 0.25   # Porosity
            injector_features[0, t, :, 3] = 0.0    # Water injected cumulative

        # Normalize features using training statistics
        producer_features = self._normalize(producer_features, 'producer')
        injector_features = self._normalize(injector_features, 'injector')

        # Create edge features (simplified - using random for demonstration)
        # In practice, these would be computed from reservoir properties
        n_edges_p2p = self.graph_data['edge_index_p2p'].shape[1] if self.graph_data['edge_index_p2p'] is not None else 0
        n_edges_i2p = self.graph_data['edge_index_i2p'].shape[1] if self.graph_data['edge_index_i2p'] is not None else 0

        # Convert to tensors and move to device
        batch = {
            'producer_features': torch.FloatTensor(producer_features).to(self.device),
            'injector_features': torch.FloatTensor(injector_features).to(self.device),
            'edge_index_p2p': self.graph_data['edge_index_p2p'].to(self.device)
                if self.graph_data['edge_index_p2p'] is not None else None,
            'edge_features_p2p': torch.FloatTensor(
                np.random.randn(batch_size, T, n_edges_p2p, 10)
            ).to(self.device) if n_edges_p2p > 0 else None,
            'edge_index_i2p': self.graph_data['edge_index_i2p'].to(self.device)
                if self.graph_data['edge_index_i2p'] is not None else None,
            'edge_features_i2p': torch.FloatTensor(
                np.random.randn(batch_size, T, n_edges_i2p, 10)
            ).to(self.device) if n_edges_i2p > 0 else None,
        }

        return batch

    def _normalize(self,
                  features: np.ndarray,
                  feature_type: str) -> np.ndarray:
        """
        Normalize features using training statistics.

        Applies z-score normalization: (x - mean) / std

        Args:
            features: Input features array
            feature_type: Type of features ('producer' or 'injector')

        Returns:
            Normalized features array
        """
        if feature_type in self.normalization_stats:
            mean = self.normalization_stats[feature_type]['mean']
            std = self.normalization_stats[feature_type]['std']
            return (features - mean) / (std + 1e-8)  # Avoid division by zero
        return features


class ProductionOptimizer:
    """
    Main optimization class implementing various algorithms for production optimization.

    This class provides multiple optimization algorithms to find optimal well control
    strategies that maximize NPV. It handles the interface between optimization
    algorithms and the surrogate evaluator, manages constraints, and provides
    visualization tools.

    Attributes:
        evaluator: SurrogateEvaluator instance
        config: OptimizationConfig with all settings
        m3_to_bbl: Conversion factor from cubic meters to barrels
    """

    def __init__(self,
                evaluator: SurrogateEvaluator,
                config: OptimizationConfig):
        """
        Initialize the production optimizer.

        Args:
            evaluator: Surrogate model evaluator for production predictions
            config: Optimization configuration with all parameters
        """
        self.evaluator = evaluator
        self.config = config

        # Unit conversion
        self.m3_to_bbl = 6.28981  # cubic meters to barrels

        print("Production Optimizer Initialized")
        print(f"  Wells: {evaluator.num_producers} producers, {evaluator.num_injectors} injectors")
        print(f"  Control periods: {config.num_control_periods}")
        print(f"  Time horizon: {config.time_horizon} days")
        print(f"  Economic: ${config.oil_price}/bbl oil, ${config.water_handling_cost}/bbl water")

    def objective_function(self,
                          controls: np.ndarray,
                          return_components: bool = False) -> Union[float, Tuple[float, float, float]]:
        """
        Calculate the objective function (Net Present Value).

        This is the main function that optimization algorithms seek to maximize.
        It evaluates production for given controls and calculates NPV including
        all economic factors and constraints.

        NPV Formula:
        NPV = Σ[(Oil_Revenue - Water_Cost) × Discount_Factor] - Penalties

        Args:
            controls: Flattened control vector containing all BHPs and injection rates
                     Shape: (num_producers × num_control_periods +
                            num_injectors × num_control_periods,)
            return_components: If True, also return oil and water totals

        Returns:
            If return_components=False: NPV value (float)
            If return_components=True: Tuple of (NPV, total_oil, total_water)

        Constraints are handled through penalty functions:
        - Water cut > max: Large penalty proportional to violation
        - Oil rate < min: Penalty for uneconomic production
        - Field water > capacity: Penalty for exceeding handling capacity
        """
        # Reshape flattened control vector into separate arrays
        n_prod_controls = self.evaluator.num_producers * self.config.num_control_periods

        # Extract and reshape producer BHPs
        producer_bhps = controls[:n_prod_controls]
        producer_bhps = producer_bhps.reshape(
            self.evaluator.num_producers, self.config.num_control_periods
        )

        # Extract and reshape injector rates
        injector_rates = controls[n_prod_controls:]
        injector_rates = injector_rates.reshape(
            self.evaluator.num_injectors, self.config.num_control_periods
        )

        # Evaluate production using surrogate model
        oil_prod, water_prod = self.evaluator.evaluate_controls(
            producer_bhps, injector_rates
        )

        # Convert from m³/day to barrels/day
        oil_prod_bbl = oil_prod * self.m3_to_bbl
        water_prod_bbl = water_prod * self.m3_to_bbl

        # Calculate cumulative production
        total_oil = np.sum(oil_prod_bbl)
        total_water = np.sum(water_prod_bbl)

        # Apply time value of money discounting
        days_per_timestep = self.config.time_horizon / oil_prod.shape[0]
        time_points = np.arange(oil_prod.shape[0]) * days_per_timestep / 365.0  # Years
        discount_factors = np.exp(-self.config.discount_rate * time_points)

        # Calculate discounted production
        discounted_oil = np.sum(
            oil_prod_bbl * discount_factors[:, np.newaxis]
        )
        discounted_water = np.sum(
            water_prod_bbl * discount_factors[:, np.newaxis]
        )

        # Calculate Net Present Value
        npv = (discounted_oil * self.config.oil_price -
               discounted_water * self.config.water_handling_cost)

        # Apply constraint violations as penalties
        penalty = 0

        # 1. Water cut constraint
        # Penalize excessive water production
        water_cut = water_prod_bbl / (oil_prod_bbl + water_prod_bbl + 1e-8)
        water_cut_violation = np.maximum(0, water_cut - self.config.max_water_cut)
        if np.any(water_cut_violation > 0):
            penalty += 1e6 * np.sum(water_cut_violation)

        # 2. Minimum oil rate constraint
        # Penalize uneconomic low production
        oil_rate_violation = np.maximum(0, self.config.min_oil_rate - oil_prod_bbl)
        if np.any(oil_rate_violation > 0):
            penalty += 1e5 * np.sum(oil_rate_violation)

        # 3. Field water handling capacity
        # Penalize exceeding water treatment capacity
        field_water = np.sum(water_prod_bbl, axis=1)  # Total field water at each time
        water_capacity_violation = np.maximum(0, field_water - self.config.max_field_water_rate)
        if np.any(water_capacity_violation > 0):
            penalty += 1e5 * np.sum(water_capacity_violation)

        if return_components:
            return npv - penalty, total_oil, total_water
        return npv - penalty

    def optimize_pso(self) -> Dict:
        """
        Particle Swarm Optimization for production optimization.

        PSO is a swarm intelligence algorithm inspired by bird flocking behavior.
        Particles explore the search space, sharing information about good solutions.

        Algorithm:
        1. Initialize particle positions and velocities randomly
        2. Evaluate fitness for each particle
        3. Update personal best and global best positions
        4. Update velocities based on personal and global bests
        5. Update positions and repeat until convergence

        PSO Parameters:
        - w: Inertia weight (0.729) - balances exploration vs exploitation
        - c1: Cognitive parameter (1.494) - attraction to personal best
        - c2: Social parameter (1.494) - attraction to global best

        Returns:
            Dictionary containing:
                - 'method': Algorithm name
                - 'best_controls': Optimal control vector
                - 'best_npv': Maximum NPV achieved
                - 'total_oil_production': Total oil produced
                - 'total_water_production': Total water produced
                - 'history': Convergence history
                - 'iterations': Number of iterations to converge
        """
        print("\n" + "="*60)
        print("Running Particle Swarm Optimization")
        print("="*60)

        # Problem dimensions
        n_vars = (self.evaluator.num_producers + self.evaluator.num_injectors) * \
                 self.config.num_control_periods

        # Initialize swarm in normalized space [0,1]
        particles = np.random.uniform(0, 1, (self.config.population_size, n_vars))
        velocities = np.random.uniform(-0.1, 0.1, (self.config.population_size, n_vars))

        # Scale particles to actual control bounds
        particles_scaled = self._scale_controls(particles)

        # Initialize best positions
        personal_best_pos = particles.copy()
        personal_best_val = np.array([
            self.objective_function(p) for p in particles_scaled
        ])

        global_best_idx = np.argmax(personal_best_val)
        global_best_pos = personal_best_pos[global_best_idx].copy()
        global_best_val = personal_best_val[global_best_idx]

        # PSO hyperparameters (Clerc & Kennedy, 2002)
        w = 0.729   # Inertia weight
        c1 = 1.494  # Cognitive (personal) weight
        c2 = 1.494  # Social (global) weight

        # Track convergence history
        history = {
            'best_values': [],
            'mean_values': [],
            'std_values': []
        }

        # Main PSO loop
        for iteration in tqdm(range(self.config.max_iterations), desc="PSO Progress"):
            # Update each particle
            for i in range(self.config.population_size):
                # Generate random weights for stochastic behavior
                r1, r2 = np.random.random(2)

                # Update velocity using PSO equation
                # v = w×v + c1×r1×(pbest - x) + c2×r2×(gbest - x)
                velocities[i] = (
                    w * velocities[i] +
                    c1 * r1 * (personal_best_pos[i] - particles[i]) +
                    c2 * r2 * (global_best_pos - particles[i])
                )

                # Update position
                particles[i] += velocities[i]

                # Keep particles in valid bounds [0,1]
                particles[i] = np.clip(particles[i], 0, 1)

                # Evaluate new position
                scaled_particle = self._scale_controls(particles[i:i+1])[0]
                fitness = self.objective_function(scaled_particle)

                # Update personal best if improved
                if fitness > personal_best_val[i]:
                    personal_best_val[i] = fitness
                    personal_best_pos[i] = particles[i].copy()

                    # Update global best if needed
                    if fitness > global_best_val:
                        global_best_val = fitness
                        global_best_pos = particles[i].copy()

            # Record history
            history['best_values'].append(global_best_val)
            history['mean_values'].append(np.mean(personal_best_val))
            history['std_values'].append(np.std(personal_best_val))

            # Check convergence
            if iteration > 10:
                recent_improvement = abs(
                    history['best_values'][-1] - history['best_values'][-10]
                )
                if recent_improvement < self.config.convergence_tol:
                    print(f"Converged at iteration {iteration}")
                    break

        # Get final solution details
        best_controls = self._scale_controls(global_best_pos.reshape(1, -1))[0]
        npv, oil_total, water_total = self.objective_function(
            best_controls, return_components=True
        )

        # Prepare results dictionary
        result = {
            'method': 'PSO',
            'best_controls': best_controls,
            'best_npv': npv,
            'total_oil_production': oil_total,
            'total_water_production': water_total,
            'water_cut': water_total / (oil_total + water_total),
            'history': history,
            'iterations': iteration + 1
        }

        # Print summary
        print(f"\nOptimization Results:")
        print(f"  Best NPV: ${npv:,.2f}")
        print(f"  Total Oil: {oil_total:,.0f} bbl")
        print(f"  Total Water: {water_total:,.0f} bbl")
        print(f"  Average Water Cut: {result['water_cut']:.2%}")

        return result

    def optimize_genetic(self) -> Dict:
        """
        Genetic Algorithm optimization for production control.

        GA is an evolutionary algorithm that mimics natural selection.
        Solutions evolve through selection, crossover, and mutation.

        Algorithm:
        1. Initialize random population
        2. Evaluate fitness of all individuals
        3. Select parents using tournament selection
        4. Create offspring through crossover
        5. Apply mutations
        6. Replace population and repeat

        GA Operators:
        - Selection: Tournament selection with size 5
        - Crossover: Uniform crossover with rate 0.8
        - Mutation: Random reset with rate 0.01
        - Elitism: Top 10% preserved

        Returns:
            Dictionary with optimization results
        """
        print("\n" + "="*60)
        print("Running Genetic Algorithm")
        print("="*60)

        # Problem dimensions
        n_vars = (self.evaluator.num_producers + self.evaluator.num_injectors) * \
                 self.config.num_control_periods

        # Initialize population randomly in [0,1]
        population = np.random.uniform(0, 1, (self.config.population_size, n_vars))

        # GA parameters
        mutation_rate = 0.01  # Probability of mutation per individual
        crossover_rate = 0.8  # Probability of crossover
        elite_size = int(0.1 * self.config.population_size)  # Elite preservation
        tournament_size = 5   # Tournament selection pressure

        # Track convergence
        history = {
            'best_values': [],
            'mean_values': [],
            'diversity': []  # Population diversity metric
        }

        # Main GA loop
        for generation in tqdm(range(self.config.max_iterations), desc="GA Progress"):
            # Evaluate fitness of current population
            scaled_pop = np.array([
                self._scale_controls(p.reshape(1, -1))[0] for p in population
            ])
            fitness = np.array([
                self.objective_function(ind) for ind in scaled_pop
            ])

            # Record statistics
            history['best_values'].append(np.max(fitness))
            history['mean_values'].append(np.mean(fitness))
            history['diversity'].append(np.std(population))

            # Create new population
            new_population = []

            # Elitism: Keep best individuals
            elite_indices = np.argsort(fitness)[-elite_size:]
            for idx in elite_indices:
                new_population.append(population[idx])

            # Fill rest of population through selection and variation
            while len(new_population) < self.config.population_size:
                # Tournament selection for first parent
                tournament_indices = np.random.choice(
                    self.config.population_size, tournament_size
                )
                tournament_fitness = fitness[tournament_indices]
                winner_idx = tournament_indices[np.argmax(tournament_fitness)]
                parent1 = population[winner_idx]

                # Apply crossover with probability
                if np.random.random() < crossover_rate and \
                   len(new_population) < self.config.population_size - 1:
                    # Tournament selection for second parent
                    tournament_indices2 = np.random.choice(
                        self.config.population_size, tournament_size
                    )
                    tournament_fitness2 = fitness[tournament_indices2]
                    winner_idx2 = tournament_indices2[np.argmax(tournament_fitness2)]
                    parent2 = population[winner_idx2]

                    # Uniform crossover
                    child1 = parent1.copy()
                    child2 = parent2.copy()
                    mask = np.random.random(n_vars) < 0.5
                    child1[mask], child2[mask] = child2[mask], child1[mask]

                    new_population.append(child1)
                    if len(new_population) < self.config.population_size:
                        new_population.append(child2)
                else:
                    # No crossover, just copy parent
                    new_population.append(parent1.copy())

            # Update population
            population = np.array(new_population[:self.config.population_size])

            # Apply mutation (except to elite)
            for i in range(elite_size, self.config.population_size):
                if np.random.random() < mutation_rate:
                    # Random reset mutation
                    mutation_points = np.random.random(n_vars) < 0.1
                    population[i][mutation_points] = np.random.uniform(
                        0, 1, np.sum(mutation_points)
                    )

            # Check convergence
            if generation > 10:
                recent_improvement = abs(
                    history['best_values'][-1] - history['best_values'][-10]
                )
                if recent_improvement < self.config.convergence_tol:
                    print(f"Converged at generation {generation}")
                    break

        # Get best solution
        scaled_pop = np.array([
            self._scale_controls(p.reshape(1, -1))[0] for p in population
        ])
        fitness = np.array([self.objective_function(ind) for ind in scaled_pop])
        best_idx = np.argmax(fitness)
        best_controls = scaled_pop[best_idx]

        # Get detailed results
        npv, oil_total, water_total = self.objective_function(
            best_controls, return_components=True
        )

        result = {
            'method': 'Genetic Algorithm',
            'best_controls': best_controls,
            'best_npv': npv,
            'total_oil_production': oil_total,
            'total_water_production': water_total,
            'water_cut': water_total / (oil_total + water_total),
            'history': history,
            'generations': generation + 1
        }

        print(f"\nOptimization Results:")
        print(f"  Best NPV: ${npv:,.2f}")
        print(f"  Total Oil: {oil_total:,.0f} bbl")
        print(f"  Total Water: {water_total:,.0f} bbl")
        print(f"  Average Water Cut: {result['water_cut']:.2%}")

        return result

    def optimize_differential_evolution(self) -> Dict:
        """
        Differential Evolution optimization.

        DE is an advanced evolutionary algorithm that uses vector differences
        for mutation. It's particularly effective for continuous optimization.

        This method uses scipy's implementation of DE with:
        - Strategy: 'best1bin' (default)
        - Population size: 15 × dimensions
        - Parallel evaluation on all CPU cores

        Returns:
            Dictionary with optimization results
        """
        from scipy.optimize import differential_evolution

        print("\n" + "="*60)
        print("Running Differential Evolution")
        print("="*60)

        # Problem dimensions
        n_vars = (self.evaluator.num_producers + self.evaluator.num_injectors) * \
                 self.config.num_control_periods

        # Define variable bounds
        bounds = []

        # Producer BHP bounds
        for _ in range(self.evaluator.num_producers * self.config.num_control_periods):
            bounds.append((self.config.bhp_min, self.config.bhp_max))

        # Injector rate bounds
        for _ in range(self.evaluator.num_injectors * self.config.num_control_periods):
            bounds.append((self.config.inj_rate_min, self.config.inj_rate_max))

        # Run differential evolution
        result = differential_evolution(
            lambda x: -self.objective_function(x),  # Minimize negative NPV
            bounds,
            popsize=15,  # Population size multiplier
            maxiter=self.config.max_iterations,
            tol=self.config.convergence_tol,
            disp=True,  # Display progress
            workers=-1,  # Use all CPU cores for parallel evaluation
            updating='deferred'  # Better for parallel execution
        )

        # Extract results
        best_controls = result.x
        npv, oil_total, water_total = self.objective_function(
            best_controls, return_components=True
        )

        de_result = {
            'method': 'Differential Evolution',
            'best_controls': best_controls,
            'best_npv': npv,
            'total_oil_production': oil_total,
            'total_water_production': water_total,
            'water_cut': water_total / (oil_total + water_total),
            'convergence': result.success,
            'iterations': result.nit,
            'function_evaluations': result.nfev
        }

        print(f"\nOptimization Results:")
        print(f"  Best NPV: ${npv:,.2f}")
        print(f"  Total Oil: {oil_total:,.0f} bbl")
        print(f"  Total Water: {water_total:,.0f} bbl")
        print(f"  Average Water Cut: {de_result['water_cut']:.2%}")
        print(f"  Function Evaluations: {result.nfev}")

        return de_result

    def _scale_controls(self, controls: np.ndarray) -> np.ndarray:
        """
        Scale normalized controls [0,1] to actual physical bounds.

        Args:
            controls: Normalized control array (can be 2D for batch processing)

        Returns:
            Scaled controls with actual BHP and rate values
        """
        scaled = controls.copy()
        n_prod_controls = self.evaluator.num_producers * self.config.num_control_periods

        # Scale producer BHPs from [0,1] to [bhp_min, bhp_max]
        if len(scaled.shape) == 1:
            scaled = scaled.reshape(1, -1)

        scaled[:, :n_prod_controls] = (
            controls[:, :n_prod_controls] *
            (self.config.bhp_max - self.config.bhp_min) +
            self.config.bhp_min
        )

        # Scale injector rates from [0,1] to [rate_min, rate_max]
        scaled[:, n_prod_controls:] = (
            controls[:, n_prod_controls:] *
            (self.config.inj_rate_max - self.config.inj_rate_min) +
            self.config.inj_rate_min
        )

        return scaled if scaled.shape[0] > 1 else scaled[0]

    def visualize_optimization_results(self,
                                      results: List[Dict],
                                      save_path: Optional[str] = None) -> Dict:
        """
        Create comprehensive visualization of optimization results.

        Generates a 2×3 subplot figure showing:
        1. NPV comparison across methods
        2. Oil vs water production comparison
        3. Water cut comparison
        4. Convergence history
        5. Optimal BHP schedules
        6. Optimal injection schedules

        Args:
            results: List of result dictionaries from different algorithms
            save_path: Optional path to save the figure

        Returns:
            Dictionary with the best result across all methods
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))

        # 1. NPV Comparison
        ax = axes[0, 0]
        methods = [r['method'] for r in results]
        npvs = [r['best_npv'] for r in results]
        bars = ax.bar(methods, npvs, color='darkgreen')

        # Add value labels on bars
        for bar, npv in zip(bars, npvs):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                   f'${npv/1e6:.1f}M', ha='center', va='bottom')

        ax.set_ylabel('NPV ($)')
        ax.set_title('NPV Comparison Across Methods')
        ax.grid(True, alpha=0.3)
        ax.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda x, p: f'${x/1e6:.1f}M')
        )

        # 2. Oil vs Water Production
        ax = axes[0, 1]
        oil_prod = [r['total_oil_production'] for r in results]
        water_prod = [r['total_water_production'] for r in results]

        x = np.arange(len(methods))
        width = 0.35
        ax.bar(x - width/2, oil_prod, width, label='Oil', color='darkgreen')
        ax.bar(x + width/2, water_prod, width, label='Water', color='darkblue')

        ax.set_ylabel('Production (bbl)')
        ax.set_title('Total Production Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda x, p: f'{x/1e6:.1f}M')
        )

        # 3. Water Cut Comparison
        ax = axes[0, 2]
        water_cuts = [r['water_cut'] for r in results]
        bars = ax.bar(methods, water_cuts, color='darkblue')

        # Add percentage labels
        for bar, wc in zip(bars, water_cuts):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                   f'{wc:.1%}', ha='center', va='bottom')

        ax.set_ylabel('Water Cut')
        ax.set_title('Water Cut Comparison')
        ax.axhline(y=self.config.max_water_cut, color='r', linestyle='--',
                  label=f'Max Allowed ({self.config.max_water_cut:.0%})')
        ax.set_ylim([0, 1])
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 4. Convergence History
        ax = axes[1, 0]
        for r in results:
            if 'history' in r and 'best_values' in r['history']:
                ax.plot(r['history']['best_values'],
                       label=r['method'], linewidth=2)

        ax.set_xlabel('Iteration/Generation')
        ax.set_ylabel('Best NPV ($)')
        ax.set_title('Convergence History')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Find best result for control visualization
        best_result = max(results, key=lambda x: x['best_npv'])
        controls = best_result['best_controls']

        # 5. Optimal Producer BHP Controls
        ax = axes[1, 1]
        n_prod_controls = self.evaluator.num_producers * self.config.num_control_periods
        prod_bhps = controls[:n_prod_controls].reshape(
            self.evaluator.num_producers, self.config.num_control_periods
        )

        # Show subset of producers for clarity
        for i in range(0, self.evaluator.num_producers, 4):
            ax.plot(prod_bhps[i], label=f'P-{i}', alpha=0.7, linewidth=2)

        ax.set_xlabel('Control Period')
        ax.set_ylabel('BHP (bar)')
        ax.set_title(f'Optimal Producer BHPs ({best_result["method"]})')
        ax.legend(fontsize=8, ncol=2)
        ax.grid(True, alpha=0.3)

        # 6. Optimal Injector Rate Controls
        ax = axes[1, 2]
        inj_rates = controls[n_prod_controls:].reshape(
            self.evaluator.num_injectors, self.config.num_control_periods
        )

        for i in range(self.evaluator.num_injectors):
            ax.plot(inj_rates[i], label=f'INJ-{i}', linewidth=2, marker='o')

        ax.set_xlabel('Control Period')
        ax.set_ylabel('Injection Rate (m³/day)')
        ax.set_title(f'Optimal Injection Rates ({best_result["method"]})')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.suptitle('Production Optimization Results Comparison',
                    fontsize=16, fontweight='bold')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

        return best_result

    def save_optimal_controls(self,
                             result: Dict,
                             filename: str = 'optimal_controls.json'):
        """
        Save optimal control strategy to JSON file for OPM validation.

        Creates a structured JSON file containing:
        - Optimization method and performance metrics
        - Producer BHP schedules
        - Injector rate schedules
        - Economic parameters used

        Args:
            result: Optimization result dictionary
            filename: Output filename

        Returns:
            Dictionary with saved data
        """
        # Reshape controls for better readability
        controls = result['best_controls']
        n_prod_controls = self.evaluator.num_producers * self.config.num_control_periods

        producer_bhps = controls[:n_prod_controls].reshape(
            self.evaluator.num_producers, self.config.num_control_periods
        ).tolist()

        injector_rates = controls[n_prod_controls:].reshape(
            self.evaluator.num_injectors, self.config.num_control_periods
        ).tolist()

        # Prepare output dictionary
        output = {
            'optimization_method': result['method'],
            'performance_metrics': {
                'npv': result['best_npv'],
                'total_oil_production_bbl': result['total_oil_production'],
                'total_water_production_bbl': result['total_water_production'],
                'average_water_cut': result['water_cut']
            },
            'well_controls': {
                'producer_bhp_schedules': producer_bhps,
                'injector_rate_schedules': injector_rates,
                'num_control_periods': self.config.num_control_periods,
                'time_horizon_days': self.config.time_horizon
            },
            'economic_parameters': {
                'oil_price_usd_per_bbl': self.config.oil_price,
                'water_handling_cost_usd_per_bbl': self.config.water_handling_cost,
                'annual_discount_rate': self.config.discount_rate
            },
            'constraints': {
                'bhp_range_bar': [self.config.bhp_min, self.config.bhp_max],
                'injection_rate_range_m3_per_day': [self.config.inj_rate_min,
                                                    self.config.inj_rate_max],
                'max_water_cut': self.config.max_water_cut,
                'min_oil_rate_bbl_per_day': self.config.min_oil_rate,
                'max_field_water_rate_bbl_per_day': self.config.max_field_water_rate
            }
        }

        # Save to file
        with open(filename, 'w') as f:
            json.dump(output, f, indent=2)

        print(f"\n✅ Optimal controls saved to {filename}")
        print(f"   Ready for OPM validation")

        return output