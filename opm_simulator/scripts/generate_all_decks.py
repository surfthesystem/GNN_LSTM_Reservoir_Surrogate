"""
Batch OPM Deck Generation for All Scenarios

Generates .DATA files for all 400 scenarios in parallel

Author: Generated for Batch Processing
Date: 2025-10-31
"""

import argparse
from pathlib import Path
import json
from multiprocessing import Pool, cpu_count
from opm_deck_generator_scenarios import ScenarioOPMDeckGenerator
import time


def generate_single_deck(args_tuple):
    """
    Generate deck for a single scenario (for parallel processing)

    Args:
        args_tuple: (scenario_path, output_path, static_model, config)
    """
    scenario_path, output_path, static_model, config = args_tuple

    try:
        # Initialize generator
        generator = ScenarioOPMDeckGenerator(static_model, config)

        # Generate deck
        generator.generate_deck_from_scenario(scenario_path, output_path)

        return (scenario_path, True, None)

    except Exception as e:
        return (scenario_path, False, str(e))


def main():
    """Main batch generation"""
    parser = argparse.ArgumentParser(description='Batch generate OPM decks for all scenarios')
    parser.add_argument('--static-model', type=str,
                       default='enhanced_carbonate_model_optimized/static_model.npz',
                       help='Path to static model NPZ')
    parser.add_argument('--config', type=str,
                       default='well_groups_config.yaml',
                       help='Path to well groups config')
    parser.add_argument('--scenarios-dir', type=str,
                       default='scenarios',
                       help='Directory containing scenario JSON files')
    parser.add_argument('--output-dir', type=str,
                       default='opm_decks',
                       help='Output directory for .DATA files')
    parser.add_argument('--n-workers', type=int, default=None,
                       help='Number of parallel workers (default: CPU count)')
    parser.add_argument('--test-run', action='store_true',
                       help='Generate only first 10 scenarios for testing')

    args = parser.parse_args()

    print(f"\n{'='*70}")
    print("BATCH OPM DECK GENERATION")
    print(f"{'='*70}\n")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find all scenario files
    scenarios_dir = Path(args.scenarios_dir)
    scenario_files = []

    for stage in ['stage1_coarse', 'stage2_refinement', 'stage3_edge_cases']:
        stage_dir = scenarios_dir / stage
        if stage_dir.exists():
            scenario_files.extend(sorted(stage_dir.glob('scenario_*.json')))

    print(f"Found {len(scenario_files)} scenario files")

    if args.test_run:
        scenario_files = scenario_files[:10]
        print(f"TEST RUN: Processing only first {len(scenario_files)} scenarios")

    # Prepare arguments for parallel processing
    task_args = []
    for scenario_path in scenario_files:
        # Load scenario to get ID
        with open(scenario_path, 'r') as f:
            scenario = json.load(f)

        scenario_id = scenario['scenario_id']
        output_path = output_dir / f'SCENARIO_{scenario_id:04d}.DATA'

        task_args.append((
            str(scenario_path),
            str(output_path),
            args.static_model,
            args.config
        ))

    # Determine number of workers
    n_workers = args.n_workers if args.n_workers else min(cpu_count(), 8)
    print(f"\nUsing {n_workers} parallel workers")
    print(f"Output directory: {output_dir}")

    # Process in parallel
    print(f"\nGenerating {len(task_args)} OPM decks...")
    start_time = time.time()

    with Pool(processes=n_workers) as pool:
        results = []
        for i, result in enumerate(pool.imap_unordered(generate_single_deck, task_args)):
            results.append(result)

            if (i + 1) % 50 == 0 or (i + 1) == len(task_args):
                elapsed = time.time() - start_time
                rate = (i + 1) / elapsed
                remaining = (len(task_args) - i - 1) / rate if rate > 0 else 0

                print(f"  Progress: {i+1}/{len(task_args)} ({100*(i+1)/len(task_args):.1f}%) | "
                      f"Rate: {rate:.1f} decks/s | "
                      f"Elapsed: {elapsed:.0f}s | "
                      f"Remaining: {remaining:.0f}s")

    end_time = time.time()
    total_time = end_time - start_time

    # Summary
    print(f"\n{'='*70}")
    print("BATCH GENERATION COMPLETE")
    print(f"{'='*70}")

    successful = sum(1 for _, success, _ in results if success)
    failed = len(results) - successful

    print(f"\nGeneration Summary:")
    print(f"  Total scenarios: {len(results)}")
    print(f"  Successful: {successful}")
    print(f"  Failed: {failed}")
    print(f"  Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"  Average time per deck: {total_time/len(results):.2f}s")

    # Report failures
    if failed > 0:
        print(f"\nFailed scenarios:")
        for scenario_path, success, error in results:
            if not success:
                print(f"  {Path(scenario_path).name}: {error}")

    # Calculate total size
    total_size = sum(Path(args_tuple[1]).stat().st_size
                    for args_tuple in task_args
                    if Path(args_tuple[1]).exists())
    total_size_mb = total_size / (1024 * 1024)

    print(f"\nOutput Statistics:")
    print(f"  Directory: {output_dir}")
    print(f"  Total size: {total_size_mb:.1f} MB")
    print(f"  Average deck size: {total_size_mb/successful:.2f} MB")

    print(f"\n{'='*70}")
    print("✓ READY FOR SIMULATION")
    print(f"{'='*70}")
    print(f"\nNext steps:")
    print(f"  1. Run simulations: bash run_opm_simulations.sh")
    print(f"  2. Or submit to cluster job scheduler")
    print(f"  3. Monitor simulation progress and convergence")


if __name__ == "__main__":
    main()
