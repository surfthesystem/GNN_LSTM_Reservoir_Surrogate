"""
Carbonate Geostatistics Module

Implements geostatistical algorithms for generating realistic carbonate reservoir models:
- Truncated Gaussian Simulation (TGS) for facies
- Sequential Gaussian Simulation (SGS) for porosity
- Log-normal SGS for permeability
- Stochastic fracture network generation

Mathematical Foundation:
- Variogram models (spherical)
- Kriging equations (simple kriging)
- Conditional simulation
- Facies-dependent property distributions

Author: Generated for surrogate-modelling-1 project
Date: 2025-11-08
"""

import numpy as np
from scipy.stats import norm
from scipy.spatial.distance import cdist
from typing import Tuple, Dict, List, Optional
import warnings


class CarbonateGeostatistics:
    """
    Geostatistical generator for carbonate reservoir properties.

    Generates spatially correlated fields for:
    - Facies (categorical, using TGS)
    - Porosity (continuous, facies-conditioned)
    - Permeability (log-normal, facies-conditioned)
    - Fractures (discrete network)
    """

    def __init__(self, nx: int, ny: int, dx: float, dy: float, seed: int = 42):
        """
        Initialize geostatistics generator.

        Args:
            nx: Number of grid cells in X direction
            ny: Number of grid cells in Y direction
            dx: Cell size in X direction (meters)
            dy: Cell size in Y direction (meters)
            seed: Random seed for reproducibility
        """
        self.nx = nx
        self.ny = ny
        self.dx = dx
        self.dy = dy
        self.seed = seed

        np.random.seed(seed)

        # Create coordinate grids
        self.x = np.arange(nx) * dx + dx/2
        self.y = np.arange(ny) * dy + dy/2
        self.xx, self.yy = np.meshgrid(self.x, self.y, indexing='ij')

        # Storage for generated fields
        self.facies_field = None
        self.porosity_field = None
        self.perm_fields = None

    def spherical_variogram(self, h: np.ndarray, range_param: float,
                           sill: float, nugget: float = 0.0001) -> np.ndarray:
        """
        Spherical variogram model.

        γ(h) = nugget + sill * [1.5(h/a) - 0.5(h/a)³]  for h ≤ a
        γ(h) = nugget + sill                           for h > a

        Args:
            h: Lag distance (array)
            range_param: Range parameter (correlation length)
            sill: Sill (maximum variance)
            nugget: Nugget effect (small-scale variability)

        Returns:
            Variogram values
        """
        gamma = np.zeros_like(h)

        # Points within range
        mask_within = h <= range_param
        h_normalized = h[mask_within] / range_param
        gamma[mask_within] = nugget + sill * (1.5 * h_normalized - 0.5 * h_normalized**3)

        # Points beyond range
        gamma[~mask_within] = nugget + sill

        return gamma

    def simple_kriging(self, target_loc: Tuple[float, float],
                      data_locs: np.ndarray, data_values: np.ndarray,
                      mean: float, variance: float, range_param: float,
                      max_neighbors: int = 12) -> Tuple[float, float]:
        """
        Simple kriging interpolation.

        Estimates value at target location using nearby data points.

        Args:
            target_loc: (x, y) coordinate of target point
            data_locs: (N, 2) array of data point coordinates
            data_values: (N,) array of data values
            mean: Global mean
            variance: Global variance (sill)
            range_param: Correlation length
            max_neighbors: Maximum number of neighbors to use

        Returns:
            estimate: Kriged estimate
            variance: Kriging variance
        """
        if len(data_locs) == 0:
            return mean, variance

        # Find nearest neighbors
        distances = np.sqrt(np.sum((data_locs - target_loc)**2, axis=1))
        neighbor_idx = np.argsort(distances)[:max_neighbors]

        neighbor_locs = data_locs[neighbor_idx]
        neighbor_values = data_values[neighbor_idx]
        n = len(neighbor_idx)

        # Build kriging system
        # Covariance matrix C[i,j] = cov(xi, xj)
        C_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                h = np.sqrt(np.sum((neighbor_locs[i] - neighbor_locs[j])**2))
                gamma = self.spherical_variogram(h, range_param, variance)
                C_matrix[i, j] = variance - gamma

        # Covariance vector c0[i] = cov(xi, x0)
        c0_vector = np.zeros(n)
        for i in range(n):
            h = np.sqrt(np.sum((neighbor_locs[i] - target_loc)**2))
            gamma = self.spherical_variogram(h, range_param, variance)
            c0_vector[i] = variance - gamma

        # Solve for kriging weights
        try:
            lambda_weights = np.linalg.solve(C_matrix + 1e-6 * np.eye(n), c0_vector)
        except np.linalg.LinAlgError:
            # Fallback to inverse distance weighting
            weights = 1.0 / (distances[neighbor_idx] + 1e-6)
            lambda_weights = weights / np.sum(weights)

        # Kriging estimate
        estimate = mean + np.sum(lambda_weights * (neighbor_values - mean))

        # Kriging variance
        krig_variance = max(variance - np.sum(lambda_weights * c0_vector), 1e-6)

        return estimate, krig_variance

    def generate_facies_field(self, facies_proportions: Dict[str, float],
                             correlation_length: float) -> np.ndarray:
        """
        Generate facies field using Truncated Gaussian Simulation (TGS).

        Algorithm:
        1. Generate Gaussian random field with spherical variogram
        2. Compute thresholds from cumulative proportions
        3. Truncate Gaussian field to assign facies codes

        Args:
            facies_proportions: Dict with keys 'grainstone', 'packstone',
                               'wackestone', 'mudstone' and proportion values
            correlation_length: Spatial correlation length (meters)

        Returns:
            facies: (nx, ny) array with integer codes:
                    1 = Grainstone (high quality)
                    2 = Packstone (good quality)
                    3 = Wackestone (moderate quality)
                    4 = Mudstone (poor quality)
        """
        print(f"Generating facies field (TGS, correlation={correlation_length}m)...")

        # Generate unconditional Gaussian random field
        gaussian_field = np.zeros((self.nx, self.ny))

        # Create random path
        path_indices = [(i, j) for i in range(self.nx) for j in range(self.ny)]
        np.random.shuffle(path_indices)

        # Sequential simulation
        data_locs = []
        data_values = []

        for idx, (i, j) in enumerate(path_indices):
            target_loc = (self.x[i], self.y[j])

            if len(data_locs) > 0:
                # Kriging with conditioning data
                estimate, krig_var = self.simple_kriging(
                    target_loc, np.array(data_locs), np.array(data_values),
                    mean=0.0, variance=1.0, range_param=correlation_length,
                    max_neighbors=12
                )
            else:
                estimate, krig_var = 0.0, 1.0

            # Sample from conditional distribution
            gaussian_field[i, j] = np.random.normal(estimate, np.sqrt(krig_var))

            # Add to conditioning dataset
            data_locs.append(target_loc)
            data_values.append(gaussian_field[i, j])

            # Progress indicator
            if (idx + 1) % 1000 == 0:
                print(f"  Simulated {idx + 1}/{self.nx * self.ny} cells")

        # Compute thresholds from cumulative proportions
        cumulative = 0
        thresholds = []
        facies_order = ['grainstone', 'packstone', 'wackestone', 'mudstone']

        for facies_name in facies_order[:-1]:  # Exclude last (it's the remainder)
            cumulative += facies_proportions[facies_name]
            threshold = norm.ppf(cumulative)
            thresholds.append(threshold)

        thresholds.append(np.inf)  # Last threshold

        # Truncate Gaussian field to assign facies
        facies_field = np.zeros((self.nx, self.ny), dtype=int)

        facies_field[gaussian_field < thresholds[0]] = 1  # Grainstone
        facies_field[(gaussian_field >= thresholds[0]) & (gaussian_field < thresholds[1])] = 2  # Packstone
        facies_field[(gaussian_field >= thresholds[1]) & (gaussian_field < thresholds[2])] = 3  # Wackestone
        facies_field[gaussian_field >= thresholds[2]] = 4  # Mudstone

        # Store for conditioning other properties
        self.facies_field = facies_field

        # Print statistics
        for code in [1, 2, 3, 4]:
            count = np.sum(facies_field == code)
            pct = count / (self.nx * self.ny) * 100
            print(f"  Facies {code}: {count} cells ({pct:.1f}%)")

        return facies_field

    def generate_porosity_field(self, use_facies: bool = True,
                                correlation_length: float = 300.0) -> np.ndarray:
        """
        Generate porosity field using Sequential Gaussian Simulation.

        If use_facies=True, conditions porosity on facies distribution.

        Args:
            use_facies: Whether to condition on facies
            correlation_length: Spatial correlation length (meters)

        Returns:
            porosity: (nx, ny) array of porosity values (0.05 to 0.30)
        """
        print(f"Generating porosity field (SGS, correlation={correlation_length}m)...")

        if use_facies and self.facies_field is None:
            raise ValueError("Must generate facies field first if use_facies=True")

        # Facies-dependent porosity parameters
        facies_params = {
            1: {'mean': 0.25, 'std': 0.03, 'min': 0.20, 'max': 0.30},  # Grainstone
            2: {'mean': 0.20, 'std': 0.03, 'min': 0.15, 'max': 0.25},  # Packstone
            3: {'mean': 0.15, 'std': 0.03, 'min': 0.10, 'max': 0.20},  # Wackestone
            4: {'mean': 0.10, 'std': 0.03, 'min': 0.05, 'max': 0.15},  # Mudstone
        }

        porosity_field = np.zeros((self.nx, self.ny))

        # Create random path
        path_indices = [(i, j) for i in range(self.nx) for j in range(self.ny)]
        np.random.shuffle(path_indices)

        # Sequential simulation
        data_locs = []
        data_values = []

        for idx, (i, j) in enumerate(path_indices):
            target_loc = (self.x[i], self.y[j])

            # Get facies-specific parameters
            if use_facies:
                facies_code = self.facies_field[i, j]
                params = facies_params[facies_code]
                mean = params['mean']
                variance = params['std']**2
                phi_min = params['min']
                phi_max = params['max']
            else:
                mean = 0.20
                variance = 0.03**2
                phi_min = 0.05
                phi_max = 0.30

            if len(data_locs) > 0:
                # Kriging
                estimate, krig_var = self.simple_kriging(
                    target_loc, np.array(data_locs), np.array(data_values),
                    mean=mean, variance=variance, range_param=correlation_length,
                    max_neighbors=12
                )
            else:
                estimate, krig_var = mean, variance

            # Sample from conditional distribution
            value = np.random.normal(estimate, np.sqrt(krig_var))

            # Truncate to physical bounds
            value = np.clip(value, phi_min, phi_max)

            porosity_field[i, j] = value

            # Add to conditioning dataset
            data_locs.append(target_loc)
            data_values.append(value)

            # Progress
            if (idx + 1) % 1000 == 0:
                print(f"  Simulated {idx + 1}/{self.nx * self.ny} cells")

        self.porosity_field = porosity_field

        print(f"  Porosity: mean={porosity_field.mean():.3f}, "
              f"range=[{porosity_field.min():.3f}, {porosity_field.max():.3f}]")

        return porosity_field

    def generate_permeability_field(self, anisotropy_ratio: float = 0.05,
                                   correlation_length: float = 400.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate permeability field using log-normal Sequential Gaussian Simulation.

        Permeability is log-normally distributed and conditioned on facies.

        Args:
            anisotropy_ratio: Kz/Kx ratio (vertical/horizontal)
            correlation_length: Spatial correlation length (meters)

        Returns:
            perm_x: (nx, ny) horizontal permeability X in mD
            perm_y: (nx, ny) horizontal permeability Y in mD
            perm_z: (nx, ny) vertical permeability in mD
        """
        print(f"Generating permeability field (log-normal SGS, correlation={correlation_length}m)...")

        if self.facies_field is None:
            raise ValueError("Must generate facies field first")

        # Facies-dependent log-permeability parameters
        facies_params = {
            1: {'ln_mean': np.log(500), 'ln_std': 0.8},   # Grainstone: 100-2000 mD
            2: {'ln_mean': np.log(100), 'ln_std': 0.7},   # Packstone: 10-500 mD
            3: {'ln_mean': np.log(20),  'ln_std': 0.7},   # Wackestone: 1-100 mD
            4: {'ln_mean': np.log(5),   'ln_std': 0.8},   # Mudstone: 0.1-20 mD
        }

        ln_perm_field = np.zeros((self.nx, self.ny))

        # Create random path
        path_indices = [(i, j) for i in range(self.nx) for j in range(self.ny)]
        np.random.shuffle(path_indices)

        # Sequential simulation in log-space
        data_locs = []
        data_values = []

        for idx, (i, j) in enumerate(path_indices):
            target_loc = (self.x[i], self.y[j])

            # Get facies-specific parameters
            facies_code = self.facies_field[i, j]
            params = facies_params[facies_code]
            mean = params['ln_mean']
            variance = params['ln_std']**2

            if len(data_locs) > 0:
                # Kriging in log-space
                estimate, krig_var = self.simple_kriging(
                    target_loc, np.array(data_locs), np.array(data_values),
                    mean=mean, variance=variance, range_param=correlation_length,
                    max_neighbors=12
                )
            else:
                estimate, krig_var = mean, variance

            # Sample from conditional distribution
            value = np.random.normal(estimate, np.sqrt(krig_var))

            ln_perm_field[i, j] = value

            # Add to conditioning dataset
            data_locs.append(target_loc)
            data_values.append(value)

            # Progress
            if (idx + 1) % 1000 == 0:
                print(f"  Simulated {idx + 1}/{self.nx * self.ny} cells")

        # Transform to real space
        perm_x = np.exp(ln_perm_field)
        perm_y = perm_x.copy()  # Horizontal isotropy
        perm_z = anisotropy_ratio * perm_x  # Vertical anisotropy

        self.perm_fields = (perm_x, perm_y, perm_z)

        print(f"  Perm X: mean={perm_x.mean():.1f} mD, range=[{perm_x.min():.1f}, {perm_x.max():.1f}] mD")
        print(f"  Perm Z: mean={perm_z.mean():.1f} mD (anisotropy={anisotropy_ratio:.3f})")

        return perm_x, perm_y, perm_z

    def generate_fracture_network(self, fracture_density: float,
                                  orientation_mean: float,
                                  orientation_std: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate discrete fracture network with preferential orientation.

        Creates fracture corridors oriented along a preferred direction.
        Returns anisotropic permeability enhancement based on fracture orientation.

        Args:
            fracture_density: Target fraction of fractured cells (e.g., 0.021 = 2.1%)
            orientation_mean: Mean fracture strike in degrees from North (e.g., 45°)
            orientation_std: Standard deviation of orientation (e.g., 20°)

        Returns:
            fracture_intensity: (nx, ny) array of fracture intensity
                               (0 = no fractures, >0 = fractured)
            fracture_enhancement_x: (nx, ny) array of X-direction permeability multiplier
                                   (1 = no enhancement, >1 = fractured)
            fracture_enhancement_y: (nx, ny) array of Y-direction permeability multiplier
                                   (1 = no enhancement, >1 = fractured)
        """
        print(f"Generating fracture network (density={fracture_density:.3f}, "
              f"orientation={orientation_mean}° ± {orientation_std}°)...")

        fracture_intensity = np.zeros((self.nx, self.ny))
        fracture_enhancement_x = np.ones((self.nx, self.ny))
        fracture_enhancement_y = np.ones((self.nx, self.ny))

        # Target number of fractured cells
        target_cells = int(self.nx * self.ny * fracture_density)

        # Generate fracture corridor seeds
        n_corridors = max(int(target_cells / 10), 1)  # ~10 cells per corridor

        fractured_count = 0

        for _ in range(n_corridors):
            # Random seed location
            seed_i = np.random.randint(0, self.nx)
            seed_j = np.random.randint(0, self.ny)

            # Random orientation (degrees from North)
            theta = np.random.normal(orientation_mean, orientation_std)
            theta_rad = np.radians(theta)

            # Random corridor length (cells)
            length = np.random.randint(5, 20)

            # Random base enhancement factor
            base_enhancement = np.random.uniform(10, 100)

            # Calculate anisotropic enhancement based on fracture orientation
            # Fractures enhance flow parallel to their strike direction
            # X-direction (E-W) is 90° from North, Y-direction (N-S) is 0° from North

            # Convert theta to angle from East (X-axis)
            angle_from_east = 90 - theta  # N45°E becomes 45° from East
            angle_rad = np.radians(angle_from_east)

            # Calculate directional components using cos² and sin² weighting
            # High enhancement parallel to fracture, reduced perpendicular
            cos_sq = np.cos(angle_rad) ** 2
            sin_sq = np.sin(angle_rad) ** 2

            # Enhancement in X: high when fracture is E-W aligned
            # Enhancement in Y: high when fracture is N-S aligned
            # Use 0.1 as minimum multiplier for perpendicular direction
            min_multiplier = 0.1
            enhancement_x = base_enhancement * (cos_sq + min_multiplier * sin_sq)
            enhancement_y = base_enhancement * (sin_sq + min_multiplier * cos_sq)

            # Grow corridor along orientation
            for step in range(length):
                di = int(step * np.cos(theta_rad))
                dj = int(step * np.sin(theta_rad))

                i = seed_i + di
                j = seed_j + dj

                # Check bounds
                if 0 <= i < self.nx and 0 <= j < self.ny:
                    if fracture_intensity[i, j] == 0:  # Not already fractured
                        fracture_intensity[i, j] = 1.0
                        fracture_enhancement_x[i, j] = enhancement_x
                        fracture_enhancement_y[i, j] = enhancement_y
                        fractured_count += 1

            # Stop if we've reached target
            if fractured_count >= target_cells:
                break

        actual_density = fractured_count / (self.nx * self.ny)
        print(f"  Fractured cells: {fractured_count} ({actual_density:.3f})")
        print(f"  Enhancement X range: [{fracture_enhancement_x[fracture_intensity > 0].min():.1f}, "
              f"{fracture_enhancement_x[fracture_intensity > 0].max():.1f}]x")
        print(f"  Enhancement Y range: [{fracture_enhancement_y[fracture_intensity > 0].min():.1f}, "
              f"{fracture_enhancement_y[fracture_intensity > 0].max():.1f}]x")
        print(f"  Anisotropy ratio (Kx/Ky): {fracture_enhancement_x[fracture_intensity > 0].mean() / fracture_enhancement_y[fracture_intensity > 0].mean():.2f}")

        return fracture_intensity, fracture_enhancement_x, fracture_enhancement_y


class CarbonateRockType:
    """
    Helper class for carbonate facies properties.

    Defines Dunham classification and associated rock properties.
    """

    FACIES_PROPERTIES = {
        1: {
            'name': 'GRAINSTONE',
            'description': 'Grain-supported, high energy, excellent reservoir quality',
            'porosity_mean': 0.25,
            'porosity_std': 0.03,
            'porosity_range': (0.20, 0.30),
            'perm_mean': 500,
            'perm_range': (100, 2000),
        },
        2: {
            'name': 'PACKSTONE',
            'description': 'Grain-supported with matrix, moderate energy, good quality',
            'porosity_mean': 0.20,
            'porosity_std': 0.03,
            'porosity_range': (0.15, 0.25),
            'perm_mean': 100,
            'perm_range': (10, 500),
        },
        3: {
            'name': 'WACKESTONE',
            'description': 'Matrix-supported, low energy, moderate quality',
            'porosity_mean': 0.15,
            'porosity_std': 0.03,
            'porosity_range': (0.10, 0.20),
            'perm_mean': 20,
            'perm_range': (1, 100),
        },
        4: {
            'name': 'MUDSTONE',
            'description': 'Mud-dominated, very low energy, poor quality',
            'porosity_mean': 0.10,
            'porosity_std': 0.03,
            'porosity_range': (0.05, 0.15),
            'perm_mean': 5,
            'perm_range': (0.1, 20),
        },
    }

    @staticmethod
    def get_facies_properties(facies_code: int) -> Tuple[str, Dict]:
        """
        Return facies name and properties for a given code.

        Args:
            facies_code: Integer 1-4

        Returns:
            facies_name: String name ('GRAINSTONE', 'PACKSTONE', etc.)
            properties: Dict with porosity/permeability properties
        """
        if facies_code not in CarbonateRockType.FACIES_PROPERTIES:
            raise ValueError(f"Invalid facies code: {facies_code}. Must be 1-4.")

        props = CarbonateRockType.FACIES_PROPERTIES[facies_code]
        return props['name'], props

    @staticmethod
    def get_all_facies():
        """Return list of all facies codes and names."""
        return [(code, props['name'])
                for code, props in CarbonateRockType.FACIES_PROPERTIES.items()]


if __name__ == "__main__":
    """
    Example usage and validation.
    """
    print("=" * 80)
    print("CARBONATE GEOSTATISTICS MODULE TEST")
    print("=" * 80)

    # Create small test grid
    geo = CarbonateGeostatistics(nx=50, ny=50, dx=100.0, dy=100.0, seed=42)

    # Generate facies
    facies_proportions = {
        'grainstone': 0.25,
        'packstone': 0.40,
        'wackestone': 0.25,
        'mudstone': 0.10,
    }
    facies = geo.generate_facies_field(facies_proportions, correlation_length=500.0)

    # Generate porosity
    porosity = geo.generate_porosity_field(use_facies=True, correlation_length=300.0)

    # Generate permeability
    perm_x, perm_y, perm_z = geo.generate_permeability_field(
        anisotropy_ratio=0.05, correlation_length=400.0
    )

    # Generate fractures
    frac_intensity, frac_enhancement_x, frac_enhancement_y = geo.generate_fracture_network(
        fracture_density=0.02, orientation_mean=45, orientation_std=20
    )

    print("\n" + "=" * 80)
    print("TEST COMPLETED SUCCESSFULLY")
    print("=" * 80)
