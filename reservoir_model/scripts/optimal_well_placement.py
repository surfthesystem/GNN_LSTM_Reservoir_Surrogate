"""
Optimal Well Placement Algorithms for Carbonate Reservoir

Implements two well placement strategies:
1. Symmetric Pattern: 2x3 inverted five-spot pattern (industry standard)
2. Geology-Optimized: Places wells based on reservoir quality and sweep efficiency

Author: Generated for OPM Flow Integration
Date: 2025-10-31
"""

import numpy as np
from typing import Tuple, List, Dict
from scipy.spatial import Voronoi, distance_matrix


class OptimalWellPlacement:
    """
    Well placement optimizer for waterflooding operations

    Implements both geometric and geology-based placement strategies
    """

    def __init__(self, nx: int, ny: int, dx: float, dy: float, seed: int = 42):
        """
        Initialize well placement optimizer

        Args:
            nx: Number of grid cells in X
            ny: Number of grid cells in Y
            dx: Cell size in X (meters)
            dy: Cell size in Y (meters)
            seed: Random seed for reproducibility
        """
        self.nx = nx
        self.ny = ny
        self.dx = dx
        self.dy = dy
        self.domain_x = nx * dx
        self.domain_y = ny * dy
        self.seed = seed

        np.random.seed(seed)

        print(f"\n{'='*70}")
        print("OPTIMAL WELL PLACEMENT INITIALIZER")
        print(f"{'='*70}")
        print(f"Domain: {self.domain_x:.0f}m × {self.domain_y:.0f}m")
        print(f"Grid: {nx} × {ny} cells")
        print(f"Cell size: {dx:.1f}m × {dy:.1f}m")

    def symmetric_pattern(self, n_producers: int = 24, n_injectors: int = 6,
                         min_spacing: float = 500.0) -> Tuple[np.ndarray, np.ndarray, List, List]:
        """
        Generate symmetric 2x3 inverted five-spot pattern

        Pattern: 6 injectors in a 2×3 grid, with 4 producers surrounding each injector
        This creates a classic inverted five-spot pattern (industry standard)

        Args:
            n_producers: Number of producer wells (should be 24)
            n_injectors: Number of injector wells (should be 6)
            min_spacing: Minimum well spacing in meters

        Returns:
            producer_coords: (N, 2) array of (x, y) coordinates in meters
            injector_coords: (M, 2) array of (x, y) coordinates in meters
            producer_grid: List of (i, j) grid indices
            injector_grid: List of (i, j) grid indices
        """
        print(f"\n{'='*70}")
        print("SYMMETRIC PATTERN: 2×3 INVERTED FIVE-SPOT")
        print(f"{'='*70}")
        print(f"Configuration: {n_injectors} injectors, {n_producers} producers")
        print(f"P/I Ratio: {n_producers/n_injectors:.1f}:1 (Industry Standard)")
        print(f"Minimum spacing: {min_spacing:.0f}m")

        # Calculate optimal spacing for 2×3 injector grid
        # Leave buffer zones at domain edges
        buffer = 600.0  # meters from edge

        effective_x = self.domain_x - 2 * buffer
        effective_y = self.domain_y - 2 * buffer

        # Injector spacing (2 columns, 3 rows)
        inj_spacing_x = effective_x / 1  # 2 injectors in X, so 1 spacing
        inj_spacing_y = effective_y / 2  # 3 injectors in Y, so 2 spacings

        print(f"\nInjector spacing: {inj_spacing_x:.0f}m (X) × {inj_spacing_y:.0f}m (Y)")

        # Generate injector locations (2×3 grid)
        injector_coords = []
        injector_grid = []

        for row in range(3):  # 3 rows
            for col in range(2):  # 2 columns
                x = buffer + col * inj_spacing_x
                y = buffer + row * inj_spacing_y

                # Convert to grid indices (1-indexed for OPM)
                grid_i = int(x / self.dx) + 1
                grid_j = int(y / self.dy) + 1

                injector_coords.append([x, y])
                injector_grid.append((grid_i, grid_j))

                print(f"  INJ{len(injector_coords)-1:02d}: ({x:6.1f}, {y:6.1f}) m  ->  Grid ({grid_i:3d}, {grid_j:3d})")

        injector_coords = np.array(injector_coords)

        # Generate producer locations (4 producers around each injector)
        producer_coords = []
        producer_grid = []

        # Distance from injector to producer (diagonal spacing)
        prod_offset = min(inj_spacing_x, inj_spacing_y) / 2.0

        print(f"\nProducer offset from injectors: {prod_offset:.0f}m")
        print(f"\nProducer locations (4 per injector):")

        for idx, (inj_x, inj_y) in enumerate(injector_coords):
            # Four producers at corners around injector (NE, NW, SE, SW)
            offsets = [
                (prod_offset, prod_offset),    # NE
                (-prod_offset, prod_offset),   # NW
                (prod_offset, -prod_offset),   # SE
                (-prod_offset, -prod_offset)   # SW
            ]

            for direction, (dx_offset, dy_offset) in enumerate(offsets):
                x = inj_x + dx_offset
                y = inj_y + dy_offset

                # Ensure within domain
                x = np.clip(x, self.dx, self.domain_x - self.dx)
                y = np.clip(y, self.dy, self.domain_y - self.dy)

                # Convert to grid indices
                grid_i = int(x / self.dx) + 1
                grid_j = int(y / self.dy) + 1

                producer_coords.append([x, y])
                producer_grid.append((grid_i, grid_j))

                direction_names = ['NE', 'NW', 'SE', 'SW']
                print(f"  PROD{len(producer_coords)-1:02d} ({direction_names[direction]} of INJ{idx:02d}): "
                      f"({x:6.1f}, {y:6.1f}) m  ->  Grid ({grid_i:3d}, {grid_j:3d})")

        producer_coords = np.array(producer_coords)

        # Validate spacing
        self._validate_spacing(producer_coords, injector_coords, min_spacing)

        # Calculate pattern metrics
        self._calculate_pattern_metrics(producer_coords, injector_coords)

        return producer_coords, injector_coords, producer_grid, injector_grid

    def geology_optimized_pattern(self, n_producers: int = 24, n_injectors: int = 6,
                                  facies_field: np.ndarray = None,
                                  porosity_field: np.ndarray = None,
                                  permeability_field: np.ndarray = None,
                                  min_spacing: float = 500.0) -> Tuple[np.ndarray, np.ndarray, List, List]:
        """
        Generate geology-optimized well pattern

        Places wells based on:
        1. Injectors in high-quality zones (good injectivity)
        2. Producers in high-quality zones (good productivity)
        3. Maximizes sweep efficiency based on permeability pathways
        4. Maintains 4:1 P/I ratio in local regions

        Args:
            n_producers: Number of producer wells
            n_injectors: Number of injector wells
            facies_field: (nx, ny) array of facies codes
            porosity_field: (nx, ny) array of porosity
            permeability_field: (nx, ny) array of permeability
            min_spacing: Minimum well spacing in meters

        Returns:
            producer_coords: (N, 2) array of (x, y) coordinates in meters
            injector_coords: (M, 2) array of (x, y) coordinates in meters
            producer_grid: List of (i, j) grid indices
            injector_grid: List of (i, j) grid indices
        """
        print(f"\n{'='*70}")
        print("GEOLOGY-OPTIMIZED PATTERN")
        print(f"{'='*70}")
        print(f"Configuration: {n_injectors} injectors, {n_producers} producers")
        print(f"P/I Ratio: {n_producers/n_injectors:.1f}:1")
        print(f"Minimum spacing: {min_spacing:.0f}m")

        # If no geological data provided, use uniform quality
        if permeability_field is None:
            print("\nWarning: No geological data provided. Using uniform quality field.")
            quality_field = np.ones((self.nx, self.ny))
        else:
            # Calculate reservoir quality index
            quality_field = self._calculate_quality_index(facies_field, porosity_field, permeability_field)

        # Step 1: Place injectors in high-quality zones
        print("\n--- STEP 1: Placing Injectors in High-Quality Zones ---")
        injector_coords, injector_grid = self._place_injectors_optimized(
            n_injectors, quality_field, min_spacing
        )

        # Step 2: Place producers around injectors
        print("\n--- STEP 2: Placing Producers for Optimal Sweep ---")
        producer_coords, producer_grid = self._place_producers_optimized(
            n_producers, injector_coords, quality_field, min_spacing
        )

        # Validate spacing
        self._validate_spacing(producer_coords, injector_coords, min_spacing)

        # Calculate pattern metrics
        self._calculate_pattern_metrics(producer_coords, injector_coords)

        return producer_coords, injector_coords, producer_grid, injector_grid

    def _calculate_quality_index(self, facies_field: np.ndarray,
                                 porosity_field: np.ndarray,
                                 permeability_field: np.ndarray) -> np.ndarray:
        """
        Calculate reservoir quality index combining facies, porosity, and permeability

        QI = w1 * facies_quality + w2 * normalized_porosity + w3 * normalized_log_perm

        Higher values = better reservoir quality
        """
        print("\nCalculating reservoir quality index...")

        # Facies quality scores (Grainstone=1.0, Packstone=0.7, Wackestone=0.4, Mudstone=0.1)
        facies_quality_map = {1: 1.0, 2: 0.7, 3: 0.4, 4: 0.1}
        facies_quality = np.zeros_like(facies_field, dtype=float)

        if facies_field is not None:
            for code, quality in facies_quality_map.items():
                facies_quality[facies_field == code] = quality
        else:
            facies_quality = np.ones_like(porosity_field)

        # Normalize porosity (0 to 1)
        if porosity_field is not None:
            phi_norm = (porosity_field - porosity_field.min()) / (porosity_field.max() - porosity_field.min() + 1e-10)
        else:
            phi_norm = np.ones_like(facies_quality)

        # Normalize log permeability (0 to 1)
        if permeability_field is not None:
            log_k = np.log10(permeability_field + 1e-3)
            k_norm = (log_k - log_k.min()) / (log_k.max() - log_k.min() + 1e-10)
        else:
            k_norm = np.ones_like(facies_quality)

        # Weighted combination
        w1, w2, w3 = 0.3, 0.3, 0.4  # Weights (permeability most important)
        quality_index = w1 * facies_quality + w2 * phi_norm + w3 * k_norm

        print(f"  Quality index range: [{quality_index.min():.3f}, {quality_index.max():.3f}]")
        print(f"  Mean quality: {quality_index.mean():.3f}")

        return quality_index

    def _place_injectors_optimized(self, n_injectors: int, quality_field: np.ndarray,
                                   min_spacing: float) -> Tuple[np.ndarray, List]:
        """
        Place injectors in high-quality zones with good spacing
        """
        injector_coords = []
        injector_grid = []

        # Create candidate locations on a coarse grid
        buffer = 600.0
        candidates_per_dim = 10

        x_candidates = np.linspace(buffer, self.domain_x - buffer, candidates_per_dim)
        y_candidates = np.linspace(buffer, self.domain_y - buffer, candidates_per_dim)

        # Evaluate quality at each candidate
        candidate_quality = []
        candidate_positions = []

        for x in x_candidates:
            for y in y_candidates:
                # Convert to grid indices
                i = min(int(x / self.dx), self.nx - 1)
                j = min(int(y / self.dy), self.ny - 1)

                # Get local quality (average over 5x5 neighborhood)
                i_start = max(0, i - 2)
                i_end = min(self.nx, i + 3)
                j_start = max(0, j - 2)
                j_end = min(self.ny, j + 3)

                local_quality = quality_field[i_start:i_end, j_start:j_end].mean()

                candidate_quality.append(local_quality)
                candidate_positions.append((x, y))

        candidate_quality = np.array(candidate_quality)
        candidate_positions = np.array(candidate_positions)

        # Greedy selection: pick highest quality with spacing constraint
        for inj_idx in range(n_injectors):
            if inj_idx == 0:
                # First injector: pick absolute best location
                best_idx = np.argmax(candidate_quality)
            else:
                # Subsequent injectors: pick best location far from existing injectors
                # Penalize locations close to existing injectors
                penalty = np.zeros_like(candidate_quality)

                for existing_coord in injector_coords:
                    distances = np.sqrt(
                        (candidate_positions[:, 0] - existing_coord[0])**2 +
                        (candidate_positions[:, 1] - existing_coord[1])**2
                    )
                    # Heavy penalty if closer than min_spacing
                    penalty += np.where(distances < min_spacing, 1e6, 0)
                    # Gradual penalty for distances up to 2× min_spacing
                    penalty += np.where(
                        (distances >= min_spacing) & (distances < 2*min_spacing),
                        (2*min_spacing - distances) / min_spacing * 0.5,
                        0
                    )

                # Find best quality location with acceptable spacing
                quality_with_penalty = candidate_quality - penalty
                best_idx = np.argmax(quality_with_penalty)

            x, y = candidate_positions[best_idx]

            # Convert to grid indices
            grid_i = int(x / self.dx) + 1
            grid_j = int(y / self.dy) + 1

            injector_coords.append([x, y])
            injector_grid.append((grid_i, grid_j))

            print(f"  INJ{inj_idx:02d}: ({x:6.1f}, {y:6.1f}) m  ->  Grid ({grid_i:3d}, {grid_j:3d})  "
                  f"[Quality: {candidate_quality[best_idx]:.3f}]")

            # Remove this location from future consideration
            candidate_quality[best_idx] = -1e10

        return np.array(injector_coords), injector_grid

    def _place_producers_optimized(self, n_producers: int, injector_coords: np.ndarray,
                                   quality_field: np.ndarray, min_spacing: float) -> Tuple[np.ndarray, List]:
        """
        Place producers around injectors to maximize sweep efficiency
        """
        producer_coords = []
        producer_grid = []

        producers_per_injector = n_producers // len(injector_coords)

        print(f"  Placing {producers_per_injector} producers per injector")

        # For each injector, place producers around it
        for inj_idx, (inj_x, inj_y) in enumerate(injector_coords):
            print(f"\n  Placing producers around INJ{inj_idx:02d}:")

            # Generate candidate positions in a ring around injector
            n_angles = 12  # More candidates for better optimization
            angles = np.linspace(0, 2*np.pi, n_angles, endpoint=False)

            # Variable radius based on spacing (1.0× to 1.5× min_spacing)
            radii = np.linspace(min_spacing * 1.0, min_spacing * 1.5, 3)

            candidate_positions = []
            candidate_quality = []

            for radius in radii:
                for angle in angles:
                    x = inj_x + radius * np.cos(angle)
                    y = inj_y + radius * np.sin(angle)

                    # Check if within domain
                    if x < self.dx or x > self.domain_x - self.dx:
                        continue
                    if y < self.dy or y > self.domain_y - self.dy:
                        continue

                    # Convert to grid indices
                    i = min(int(x / self.dx), self.nx - 1)
                    j = min(int(y / self.dy), self.ny - 1)

                    # Get local quality
                    i_start = max(0, i - 2)
                    i_end = min(self.nx, i + 3)
                    j_start = max(0, j - 2)
                    j_end = min(self.ny, j + 3)

                    local_quality = quality_field[i_start:i_end, j_start:j_end].mean()

                    candidate_positions.append((x, y))
                    candidate_quality.append(local_quality)

            candidate_positions = np.array(candidate_positions)
            candidate_quality = np.array(candidate_quality)

            # Select best producers with spacing constraint
            for _ in range(producers_per_injector):
                if len(producer_coords) >= n_producers:
                    break

                # Penalize locations close to existing producers or injectors
                penalty = np.zeros_like(candidate_quality)

                for existing_coord in producer_coords:
                    distances = np.sqrt(
                        (candidate_positions[:, 0] - existing_coord[0])**2 +
                        (candidate_positions[:, 1] - existing_coord[1])**2
                    )
                    penalty += np.where(distances < min_spacing * 0.8, 1e6, 0)

                # Find best location
                quality_with_penalty = candidate_quality - penalty
                best_idx = np.argmax(quality_with_penalty)

                x, y = candidate_positions[best_idx]
                grid_i = int(x / self.dx) + 1
                grid_j = int(y / self.dy) + 1

                producer_coords.append([x, y])
                producer_grid.append((grid_i, grid_j))

                print(f"    PROD{len(producer_coords)-1:02d}: ({x:6.1f}, {y:6.1f}) m  ->  Grid ({grid_i:3d}, {grid_j:3d})  "
                      f"[Quality: {candidate_quality[best_idx]:.3f}]")

                # Remove this location
                candidate_quality[best_idx] = -1e10

        return np.array(producer_coords), producer_grid

    def _validate_spacing(self, producer_coords: np.ndarray, injector_coords: np.ndarray,
                         min_spacing: float):
        """
        Validate that all wells meet minimum spacing requirements
        """
        print(f"\n{'='*70}")
        print("WELL SPACING VALIDATION")
        print(f"{'='*70}")

        all_coords = np.vstack([producer_coords, injector_coords])
        n_wells = len(all_coords)

        # Calculate distance matrix
        dist_matrix = distance_matrix(all_coords, all_coords)

        # Set diagonal to infinity
        np.fill_diagonal(dist_matrix, np.inf)

        # Find minimum distance for each well
        min_distances = dist_matrix.min(axis=1)

        # Check if any wells violate spacing
        violations = min_distances < min_spacing

        if violations.any():
            print(f"⚠️  WARNING: {violations.sum()} wells violate minimum spacing of {min_spacing:.0f}m")
            for i in np.where(violations)[0]:
                print(f"  Well {i}: minimum distance = {min_distances[i]:.1f}m")
        else:
            print(f"✓ All wells meet minimum spacing requirement of {min_spacing:.0f}m")

        print(f"\nSpacing statistics:")
        print(f"  Minimum distance: {min_distances.min():.1f}m")
        print(f"  Mean distance: {min_distances.mean():.1f}m")
        print(f"  Maximum distance: {min_distances.max():.1f}m")

    def _calculate_pattern_metrics(self, producer_coords: np.ndarray, injector_coords: np.ndarray):
        """
        Calculate pattern quality metrics
        """
        print(f"\n{'='*70}")
        print("PATTERN QUALITY METRICS")
        print(f"{'='*70}")

        n_producers = len(producer_coords)
        n_injectors = len(injector_coords)

        # P/I ratio
        pi_ratio = n_producers / n_injectors
        print(f"Producer/Injector Ratio: {pi_ratio:.1f}:1")

        # Calculate drainage area per producer
        total_area = self.domain_x * self.domain_y / 1e6  # km²
        drainage_area = total_area / n_producers
        drainage_radius = np.sqrt(drainage_area * 1e6 / np.pi)  # meters

        print(f"\nDrainage Area per Producer:")
        print(f"  Area: {drainage_area:.3f} km² ({drainage_area * 1e6:.0f} m²)")
        print(f"  Equivalent radius: {drainage_radius:.0f}m")

        # Well density
        well_density = (n_producers + n_injectors) / total_area
        print(f"\nWell Density: {well_density:.2f} wells/km²")

        # Average producer-injector distance
        dist_prod_inj = distance_matrix(producer_coords, injector_coords)
        mean_dist = dist_prod_inj.mean()
        print(f"\nProducer-Injector Distances:")
        print(f"  Mean: {mean_dist:.1f}m")
        print(f"  Min: {dist_prod_inj.min():.1f}m")
        print(f"  Max: {dist_prod_inj.max():.1f}m")

        # Pattern efficiency indicator
        # Ideal five-spot has uniform P-I distances
        dist_std = dist_prod_inj.std()
        uniformity = 1.0 - min(dist_std / mean_dist, 1.0)  # Higher = more uniform

        print(f"\nPattern Uniformity Index: {uniformity:.3f} (1.0 = perfectly uniform)")

        print(f"\n{'='*70}")


def main():
    """Test function"""
    import matplotlib.pyplot as plt

    # Create placer
    placer = OptimalWellPlacement(nx=100, ny=100, dx=50.0, dy=50.0, seed=42)

    # Generate symmetric pattern
    prod_sym, inj_sym, prod_grid_sym, inj_grid_sym = placer.symmetric_pattern(
        n_producers=24, n_injectors=6, min_spacing=500.0
    )

    # Generate geology-optimized pattern (with synthetic quality field)
    synthetic_quality = np.random.rand(100, 100)
    prod_opt, inj_opt, prod_grid_opt, inj_grid_opt = placer.geology_optimized_pattern(
        n_producers=24, n_injectors=6, permeability_field=synthetic_quality * 1000, min_spacing=500.0
    )

    # Plot both patterns
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    # Symmetric pattern
    axes[0].scatter(prod_sym[:, 0], prod_sym[:, 1], c='green', s=100, marker='o',
                   label='Producers', edgecolors='black', linewidths=1.5, alpha=0.7)
    axes[0].scatter(inj_sym[:, 0], inj_sym[:, 1], c='blue', s=150, marker='s',
                   label='Injectors', edgecolors='black', linewidths=1.5, alpha=0.7)
    axes[0].set_xlim(0, placer.domain_x)
    axes[0].set_ylim(0, placer.domain_y)
    axes[0].set_xlabel('X (m)', fontsize=12)
    axes[0].set_ylabel('Y (m)', fontsize=12)
    axes[0].set_title('Symmetric 2×3 Inverted Five-Spot Pattern', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_aspect('equal')

    # Geology-optimized pattern
    axes[1].scatter(prod_opt[:, 0], prod_opt[:, 1], c='green', s=100, marker='o',
                   label='Producers', edgecolors='black', linewidths=1.5, alpha=0.7)
    axes[1].scatter(inj_opt[:, 0], inj_opt[:, 1], c='blue', s=150, marker='s',
                   label='Injectors', edgecolors='black', linewidths=1.5, alpha=0.7)
    axes[1].set_xlim(0, placer.domain_x)
    axes[1].set_ylim(0, placer.domain_y)
    axes[1].set_xlabel('X (m)', fontsize=12)
    axes[1].set_ylabel('Y (m)', fontsize=12)
    axes[1].set_title('Geology-Optimized Pattern', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_aspect('equal')

    plt.tight_layout()
    plt.savefig('well_pattern_comparison.png', dpi=300, bbox_inches='tight')
    print(f"\nSaved comparison plot: well_pattern_comparison.png")


if __name__ == "__main__":
    main()
