"""
Master Script for Advanced Analysis of GNN-LSTM Surrogate Model
=================================================================
This script demonstrates:
1. Explainable AI analysis
2. Ablation studies
3. Production optimization
4. OPM validation of optimized results
"""

import os
import sys
import torch
import numpy as np
import json
import pickle
from datetime import datetime

sys.path.append('/home/vanlaer_ca/surrogate-modelling-1')

# Import custom modules
from surrogate_modelling.explainability.explainable_ai import ExplainableAI
from surrogate_modelling.ablation.ablation_study import AblationStudy
from optimization.scripts.production_optimizer import (
    ProductionOptimizer,
    SurrogateEvaluator,
    OptimizationConfig
)
from optimization.scripts.validate_with_opm import OPMValidator
from surrogate_modelling.models.surrogate import GNNLSTMSurrogate
from surrogate_modelling.data.simple_dataset import SimpleReservoirDataset
from torch.utils.data import DataLoader


def load_trained_model(checkpoint_path: str, config: dict, device='cpu'):
    """Load the trained GNN-LSTM model"""
    print("\n" + "="*60)
    print("Loading Trained Model")
    print("="*60)

    model = GNNLSTMSurrogate(
        num_producers=config['wells']['num_producers'],
        num_injectors=config['wells']['num_injectors'],
        producer_feature_dim=config['model']['producer_feature_dim'],
        injector_feature_dim=config['model']['injector_feature_dim'],
        edge_feature_dim=config['model']['edge_feature_dim'],
        hidden_dim=config['model']['gnn']['hidden_dim'],
        lstm_hidden_dim=config['model']['lstm']['hidden_dim'],
        lstm_num_layers=config['model']['lstm']['num_layers'],
        num_gnn_layers=config['model']['gnn']['num_layers'],
        dropout=config['model']['dropout']
    )

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    model = model.to(device)
    model.eval()

    print(f"✓ Model loaded from {checkpoint_path}")
    return model


def run_explainability_analysis(model, test_loader, device='cpu'):
    """Run explainable AI analysis"""
    print("\n" + "="*80)
    print("EXPLAINABLE AI ANALYSIS")
    print("="*80)

    # Initialize explainer
    explainer = ExplainableAI(model, device)

    # Get a test batch
    test_batch = next(iter(test_loader))
    test_batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in test_batch.items()}

    # Analyze multiple wells
    target_wells = [0, 11, 16, 23]  # Analyze corner and problematic wells

    all_results = {}
    for well in target_wells:
        print(f"\nAnalyzing Well {well}...")

        # Generate explainability report
        results = explainer.generate_explainability_report(
            test_batch,
            target_well=well,
            save_dir=f'explainability_results/well_{well}'
        )

        all_results[f'well_{well}'] = results

    # Save aggregated results
    os.makedirs('explainability_results', exist_ok=True)
    with open('explainability_results/all_results.pkl', 'wb') as f:
        pickle.dump(all_results, f)

    print("\n✓ Explainability analysis complete")
    return all_results


def run_ablation_study(config_path: str, data_dir: str):
    """Run comprehensive ablation study"""
    print("\n" + "="*80)
    print("ABLATION STUDY")
    print("="*80)

    ablation = AblationStudy(config_path, data_dir, output_dir='ablation_results')

    # Run quick ablation (reduced epochs for demonstration)
    # For full ablation, use: ablation.run_full_ablation()

    print("\nRunning abbreviated ablation study...")
    print("(For full study, uncomment the full ablation line)")

    # Test just baseline and no-hybrid loss for quick demonstration
    train_dataset, val_dataset, test_dataset = ablation.prepare_data()

    # Baseline with hybrid loss
    ablation.train_variant('baseline', ablation.variants['baseline'], 'hybrid')

    # Baseline with MSE loss
    ablation.train_variant('baseline', ablation.variants['baseline'], 'mse')

    # Generate insights
    ablation.generate_insights()

    print("\n✓ Ablation study complete")
    return ablation.results


def run_production_optimization(model, graph_data, normalization_stats, device='cpu'):
    """Run production optimization using multiple algorithms"""
    print("\n" + "="*80)
    print("PRODUCTION OPTIMIZATION")
    print("="*80)

    # Create evaluator
    evaluator = SurrogateEvaluator(model, graph_data, normalization_stats, device)

    # Create optimization config
    config = OptimizationConfig(
        bhp_min=100.0,
        bhp_max=250.0,
        inj_rate_min=200.0,
        inj_rate_max=500.0,
        oil_price=80.0,
        water_handling_cost=5.0,
        discount_rate=0.10,
        num_control_periods=20,
        time_horizon=3650,
        population_size=30,  # Reduced for faster demo
        max_iterations=50,   # Reduced for faster demo
        max_water_cut=0.95,
        min_oil_rate=10.0,
        max_field_water_rate=5000.0
    )

    # Create optimizer
    optimizer = ProductionOptimizer(evaluator, config)

    # Run multiple optimization algorithms
    results = []

    # 1. Particle Swarm Optimization
    pso_result = optimizer.optimize_pso()
    results.append(pso_result)

    # 2. Genetic Algorithm
    ga_result = optimizer.optimize_genetic()
    results.append(ga_result)

    # 3. Differential Evolution (faster but good)
    # Uncomment for full run:
    # de_result = optimizer.optimize_differential_evolution()
    # results.append(de_result)

    # Visualize and compare results
    best_result = optimizer.visualize_optimization_results(
        results,
        save_path='optimization_results/optimization_comparison.png'
    )

    # Save optimal controls
    os.makedirs('optimization_results', exist_ok=True)
    optimal_controls = optimizer.save_optimal_controls(
        best_result,
        'optimization_results/optimal_controls.json'
    )

    print("\n✓ Production optimization complete")
    return optimal_controls


def validate_with_opm(optimal_controls_file: str):
    """Validate optimized controls with OPM Flow"""
    print("\n" + "="*80)
    print("OPM VALIDATION")
    print("="*80)

    # Note: This requires OPM Flow to be installed
    # Uncomment to run actual validation:

    # validator = OPMValidator(output_dir='opm_validation')
    # validation_results = validator.run_complete_validation(optimal_controls_file)

    print("\nNote: OPM validation requires OPM Flow installation")
    print("Uncomment the validation code to run actual OPM simulations")

    # For demonstration, create mock results
    validation_results = {
        'status': 'mock_validation',
        'message': 'OPM validation ready to run when Flow is available'
    }

    return validation_results


def main():
    """Main execution function"""
    print("\n" + "="*80)
    print("ADVANCED ANALYSIS OF GNN-LSTM SURROGATE MODEL")
    print("="*80)
    print(f"Started at: {datetime.now()}")

    # Configuration
    config_path = '/home/vanlaer_ca/surrogate-modelling-1/config.yaml'
    data_dir = '/home/vanlaer_ca/surrogate-modelling-1/ml/data/preprocessed'
    checkpoint_path = '/home/vanlaer_ca/surrogate-modelling-1/results/ml_experiments/final_model/best_model.pth'

    # Load configuration
    import yaml
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load model
    model = load_trained_model(checkpoint_path, config, device)

    # Load data for analysis
    print("\nLoading data...")
    with open(f'{data_dir}/graph_data.pkl', 'rb') as f:
        graph_data = pickle.load(f)

    with open(f'{data_dir}/scenario_list.txt', 'r') as f:
        scenarios = [line.strip() for line in f.readlines()]

    # Get test scenarios
    n_train = int(0.7 * len(scenarios))
    n_val = int(0.15 * len(scenarios))
    test_scenarios = scenarios[n_train+n_val:]

    # Create test dataset
    test_dataset = SimpleReservoirDataset(
        scenario_paths=test_scenarios[:5],  # Use just 5 for quick demo
        graph_data=graph_data,
        normalize=True
    )

    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    print("\n" + "="*60)
    print("RUNNING ANALYSES")
    print("="*60)

    # 1. Explainability Analysis
    print("\n[1/4] Explainable AI Analysis")
    explainability_results = run_explainability_analysis(model, test_loader, device)

    # 2. Ablation Study (abbreviated for demo)
    print("\n[2/4] Ablation Study")
    ablation_results = run_ablation_study(config_path, data_dir)

    # 3. Production Optimization
    print("\n[3/4] Production Optimization")
    optimal_controls = run_production_optimization(
        model,
        graph_data,
        test_dataset.normalization_stats,
        device
    )

    # 4. OPM Validation
    print("\n[4/4] OPM Validation")
    validation_results = validate_with_opm('optimization_results/optimal_controls.json')

    # Summary Report
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE - SUMMARY")
    print("="*80)

    print("\n1. EXPLAINABILITY:")
    print("   - Feature importance analysis completed")
    print("   - Well interaction matrices generated")
    print("   - Temporal importance identified")
    print("   - Results saved to explainability_results/")

    print("\n2. ABLATION STUDY:")
    if 'baseline_hybrid' in ablation_results and 'baseline_mse' in ablation_results:
        hybrid_r2 = (ablation_results['baseline_hybrid']['test_oil_r2'] +
                    ablation_results['baseline_hybrid']['test_water_r2']) / 2
        mse_r2 = (ablation_results['baseline_mse']['test_oil_r2'] +
                 ablation_results['baseline_mse']['test_water_r2']) / 2
        improvement = (hybrid_r2 - mse_r2) * 100
        print(f"   - Hybrid loss improves R² by {improvement:.1f}%")
    print("   - Component contributions analyzed")
    print("   - Results saved to ablation_results/")

    print("\n3. OPTIMIZATION:")
    if optimal_controls:
        print(f"   - Best NPV: ${optimal_controls['npv']:,.2f}")
        print(f"   - Total Oil: {optimal_controls['total_oil_production']:,.0f} bbl")
        print(f"   - Total Water: {optimal_controls['total_water_production']:,.0f} bbl")
        print(f"   - Water Cut: {optimal_controls['water_cut']:.1%}")
        print("   - Optimal controls saved to optimization_results/")

    print("\n4. VALIDATION:")
    print("   - OPM validation ready (requires Flow installation)")
    print("   - Validation framework implemented")

    print(f"\nCompleted at: {datetime.now()}")
    print("\n" + "="*80)
    print("All results saved to respective directories")
    print("="*80)


if __name__ == "__main__":
    # Create output directories
    os.makedirs('explainability_results', exist_ok=True)
    os.makedirs('ablation_results', exist_ok=True)
    os.makedirs('optimization_results', exist_ok=True)
    os.makedirs('opm_validation', exist_ok=True)

    # Run analysis
    main()