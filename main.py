"""
Main entry point for Drone-Truck Resupply Optimization
Implements: Initial Solution + Tabu Search Optimization
"""

import os
import sys
import time
from pathlib import Path
from typing import List, Dict
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.config import get_config_summary, DEPOT, PROBLEM
from src.instance_loader import (
    load_instance, analyze_instance, get_instance_info, load_all_instances
)
from src.initial_solution import build_initial_solution
from src.tabu_search import run_tabu_search
from src.validator import validate_solution, get_validation_summary
from src.logger import create_solution_log


def test_single_instance(filepath: str, use_tabu: bool = True, 
                          max_iterations: int = 200, verbose: bool = True):
    """Test solution generation on a single instance"""
    print("\n" + "=" * 70)
    print(f"TESTING: {filepath}")
    print("=" * 70)
    
    # Load instance
    print("\n[1] Loading instance...")
    instance = load_instance(filepath)
    analyze_instance(instance)
    
    if verbose:
        print(get_instance_info(instance))
    
    # Build initial solution
    print("\n[2] Building initial solution (3-Phase Construction)...")
    start_time = time.time()
    initial_solution = build_initial_solution(instance)
    init_build_time = time.time() - start_time
    
    # Validate initial solution
    init_result = validate_solution(initial_solution, instance)
    print(f"    Build time: {init_build_time:.3f}s")
    print(f"    Initial makespan: {init_result.makespan:.2f} min")
    print(f"    Initial feasible: {init_result.is_feasible}")
    
    if use_tabu:
        # Run Tabu Search
        print(f"\n[3] Running Tabu Search (max {max_iterations} iterations)...")
        start_time = time.time()
        
        optimized_solution = run_tabu_search(
            instance=instance,
            initial_solution=initial_solution,
            max_iterations=max_iterations,
            verbose=verbose
        )
        
        tabu_time = time.time() - start_time
        
        # Validate optimized solution
        print("\n[4] Validating optimized solution...")
        result = validate_solution(optimized_solution, instance)
        
        if verbose:
            print(get_validation_summary(result))
        
        # Create log
        print("\n[5] Creating solution log...")
        log_path = create_solution_log(optimized_solution, instance, result)
        print(f"    Log saved to: {log_path}")
        
        # Summary
        improvement = (init_result.makespan - result.makespan) / init_result.makespan * 100
        print("\n" + "-" * 50)
        print("OPTIMIZATION SUMMARY")
        print("-" * 50)
        print(f"  Initial makespan:   {init_result.makespan:.2f} min")
        print(f"  Optimized makespan: {result.makespan:.2f} min")
        print(f"  Improvement:        {improvement:.1f}%")
        print(f"  Tabu Search time:   {tabu_time:.2f}s")
        print(f"  Feasible:           {result.is_feasible}")
        
        return {
            'instance': instance.name,
            'init_makespan': init_result.makespan,
            'opt_makespan': result.makespan,
            'improvement': improvement,
            'feasible': result.is_feasible,
            'init_time': init_build_time,
            'tabu_time': tabu_time,
            'total_distance': result.total_distance,
            'drone_trips': result.num_drone_trips
        }
    else:
        # Just use initial solution
        if verbose:
            print(get_validation_summary(init_result))
        
        log_path = create_solution_log(initial_solution, instance, init_result)
        print(f"    Log saved to: {log_path}")
        
        return {
            'instance': instance.name,
            'init_makespan': init_result.makespan,
            'opt_makespan': init_result.makespan,
            'improvement': 0.0,
            'feasible': init_result.is_feasible,
            'init_time': init_build_time,
            'tabu_time': 0,
            'total_distance': init_result.total_distance,
            'drone_trips': init_result.num_drone_trips
        }


def test_multiple_instances(instance_dir: str, max_instances: int = 10,
                            use_tabu: bool = True, max_iterations: int = 200):
    """Test on multiple instances and generate summary"""
    print("\n" + "=" * 70)
    print(f"TESTING MULTIPLE INSTANCES FROM: {instance_dir}")
    print(f"Tabu Search: {'Enabled' if use_tabu else 'Disabled'}")
    print("=" * 70)
    
    # Get instance files
    instance_files = sorted(Path(instance_dir).glob("*.txt"))[:max_instances]
    
    print(f"\nFound {len(instance_files)} instances (testing up to {max_instances})")
    
    all_results = []
    
    for filepath in instance_files:
        try:
            result = test_single_instance(
                str(filepath), 
                use_tabu=use_tabu,
                max_iterations=max_iterations,
                verbose=False
            )
            all_results.append(result)
        except Exception as e:
            print(f"  ERROR on {filepath.name}: {e}")
            import traceback
            traceback.print_exc()
    
    # Summary table
    print("\n" + "=" * 110)
    print("SUMMARY OF ALL INSTANCES")
    print("=" * 110)
    
    if use_tabu:
        print(f"{'Instance':<28} {'Feasible':>8} {'Init(min)':>10} {'Opt(min)':>10} {'Improve':>8} {'Distance':>10} {'Drones':>7} {'Time':>8}")
        print("-" * 110)
        
        for r in all_results:
            feasible_str = "Yes" if r['feasible'] else "No"
            print(f"{r['instance']:<28} {feasible_str:>8} {r['init_makespan']:>10.2f} {r['opt_makespan']:>10.2f} "
                  f"{r['improvement']:>7.1f}% {r['total_distance']:>10.2f} {r['drone_trips']:>7} {r['tabu_time']:>7.1f}s")
    else:
        print(f"{'Instance':<28} {'Feasible':>8} {'Makespan':>10} {'Distance':>10} {'Drones':>7} {'Time':>8}")
        print("-" * 110)
        
        for r in all_results:
            feasible_str = "Yes" if r['feasible'] else "No"
            print(f"{r['instance']:<28} {feasible_str:>8} {r['init_makespan']:>10.2f} "
                  f"{r['total_distance']:>10.2f} {r['drone_trips']:>7} {r['init_time']:>7.3f}s")
    
    # Statistics
    feasible_count = sum(1 for r in all_results if r['feasible'])
    total_count = len(all_results)
    
    if total_count > 0:
        avg_init = sum(r['init_makespan'] for r in all_results) / total_count
        avg_opt = sum(r['opt_makespan'] for r in all_results) / total_count
        avg_improve = sum(r['improvement'] for r in all_results) / total_count
        avg_drones = sum(r['drone_trips'] for r in all_results) / total_count
        
        print("-" * 110)
        print(f"Feasible: {feasible_count}/{total_count} ({100*feasible_count/total_count:.1f}%)")
        print(f"Average initial makespan: {avg_init:.2f} min")
        if use_tabu:
            print(f"Average optimized makespan: {avg_opt:.2f} min")
            print(f"Average improvement: {avg_improve:.1f}%")
        print(f"Average drone trips: {avg_drones:.1f}")
    
    return all_results


def main():
    """Main entry point"""
    print("=" * 70)
    print("DRONE-TRUCK RESUPPLY OPTIMIZATION")
    print("3-Phase Initial Solution + Tabu Search")
    print("=" * 70)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Print configuration
    print("\n" + get_config_summary())
    
    # Parse command line arguments
    import argparse
    parser = argparse.ArgumentParser(description='Drone-Truck Resupply Optimization')
    parser.add_argument('--instance', '-i', type=str, help='Path to single instance file')
    parser.add_argument('--dir', '-d', type=str, default='Instance', help='Directory with instances')
    parser.add_argument('--max', '-m', type=int, default=5, help='Max instances to test')
    parser.add_argument('--all', '-a', action='store_true', help='Test all instances')
    parser.add_argument('--no-tabu', action='store_true', help='Skip Tabu Search (only initial solution)')
    parser.add_argument('--iterations', type=int, default=200, help='Max Tabu Search iterations')
    parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    
    args = parser.parse_args()
    
    use_tabu = not args.no_tabu
    
    if args.instance:
        test_single_instance(args.instance, use_tabu=use_tabu, 
                            max_iterations=args.iterations, verbose=True)
    elif args.all:
        test_multiple_instances(args.dir, max_instances=500, 
                               use_tabu=use_tabu, max_iterations=args.iterations)
    else:
        test_multiple_instances(args.dir, max_instances=args.max,
                               use_tabu=use_tabu, max_iterations=args.iterations)
    
    print(f"\nEnd time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
