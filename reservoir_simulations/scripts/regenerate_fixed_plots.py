#!/usr/bin/env python3
"""
Regenerate scenario_distributions and parameter_coverage plots with fixed BHP axis scaling
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from analyze_scenarios import ScenarioAnalyzer

def main():
    # Initialize analyzer
    analyzer = ScenarioAnalyzer('opm_simulator/scenarios')

    output_dir = Path('opm_simulator/scenarios/analysis')
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Regenerating plots with fixed BHP axis scaling...")

    # Extract statistics
    print("\nExtracting statistics...")
    stats = analyzer.extract_statistics()

    # Regenerate distribution plot with fixed BHP axis
    print("\nRegenerating scenario_distributions.png with fixed BHP axis...")
    analyzer.plot_distributions(stats, output_dir)

    # Regenerate parameter coverage plot with fixed BHP axis
    print("\nRegenerating parameter_coverage.png with fixed BHP axis...")
    analyzer.plot_parameter_coverage(output_dir)

    print("\nDone! Fixed plots saved to:", output_dir)


if __name__ == "__main__":
    main()
