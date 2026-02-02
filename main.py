"""
Main Script: Complete Multilingual Sentiment Analysis Pipeline
Run all phases sequentially: Data Preprocessing → Monolingual → Multilingual → Zero-Shot → Comparison
"""

import os
import sys
import time
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Import all phases
from config import PATHS
from phase1_data_preprocessing import run_phase1
from phase2_monolingual_training import run_phase2
from phase3_multilingual_training import run_phase3
from phase4_zeroshot_learning import run_phase4
from phase5_comprehensive_comparison import run_phase5


def print_header():
    """Print project header"""
    print("\n" + "="*80)
    print(" "*20 + "MULTILINGUAL SENTIMENT ANALYSIS")
    print(" "*15 + "Comparative Study: Monolingual vs Multilingual vs Zero-Shot")
    print("="*80)
    print(f"\nStart Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Languages: English, Bangla, Hindi")
    print(f"Dataset: dhruv0808/indic_sentiment_analyzer")
    print("\nExperiments:")
    print("  1. Monolingual Models (3 models)")
    print("  2. Multilingual Models (2 models x 3 languages = 6 evaluations)")
    print("  3. Zero-Shot Learning (1 model x 3 languages = 3 evaluations)")
    print("  Total: 12 experiments")
    print("="*80)


def check_environment():
    """Check if environment is properly set up"""
    print("\n[ENVIRONMENT CHECK]")
    print("-" * 60)
    
    # Check Python version
    import sys
    print(f"Python Version: {sys.version.split()[0]}")
    
    # Check required libraries
    try:
        import torch
        print(f"PyTorch: {torch.__version__}")
        print(f"  CUDA Available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  CUDA Device: {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("PyTorch not installed")
    
    try:
        import transformers
        print(f"Transformers: {transformers.__version__}")
    except ImportError:
        print("Transformers not installed")
    
    try:
        import datasets
        print(f"Datasets: {datasets.__version__}")
    except ImportError:
        print("Datasets not installed")
    
    try:
        import sklearn
        print(f"Scikit-learn: {sklearn.__version__}")
    except ImportError:
        print("Scikit-learn not installed")
    
    # Create directories
    print(f"\n[DIRECTORY SETUP]")
    for path_name, path in PATHS.items():
        os.makedirs(path, exist_ok=True)
        print(f"{path_name}: {path}")
    
    print("-" * 60)


def run_complete_pipeline(skip_phases=None):
    """
    Run complete pipeline
    
    Args:
        skip_phases: List of phase numbers to skip (e.g., [1, 2] to skip phases 1 and 2)
    """
    if skip_phases is None:
        skip_phases = []
    
    total_start_time = time.time()
    
    # Print header
    print_header()
    
    # Check environment
    check_environment()
    
    # Phase 1: Data Preprocessing
    if 1 not in skip_phases:
        print("\n" + "="*80)
        print(" "*30 + "PHASE 1 OF 5")
        print("="*80)
        phase1_start = time.time()
        
        try:
            splits = run_phase1()
            phase1_time = time.time() - phase1_start
            print(f"\nPhase 1 Duration: {phase1_time:.2f} seconds ({phase1_time/60:.2f} minutes)")
        except Exception as e:
            print(f"\nPhase 1 Failed: {e}")
            import traceback
            traceback.print_exc()
            return
    else:
        print("\nSkipping Phase 1 (Data Preprocessing)")
        import pickle
        with open(f"{PATHS['data']}/data_splits.pkl", 'rb') as f:
            splits = pickle.load(f)
    
    # Phase 2: Monolingual Training
    if 2 not in skip_phases:
        print("\n" + "="*80)
        print(" "*30 + "PHASE 2 OF 5")
        print("="*80)
        phase2_start = time.time()
        
        try:
            mono_results = run_phase2(splits)
            phase2_time = time.time() - phase2_start
            print(f"\nPhase 2 Duration: {phase2_time:.2f} seconds ({phase2_time/60:.2f} minutes)")
        except Exception as e:
            print(f"\nPhase 2 Failed: {e}")
            import traceback
            traceback.print_exc()
            return
    else:
        print("\nSkipping Phase 2 (Monolingual Training)")
    
    # Phase 3: Multilingual Training
    if 3 not in skip_phases:
        print("\n" + "="*80)
        print(" "*30 + "PHASE 3 OF 5")
        print("="*80)
        phase3_start = time.time()
        
        try:
            multi_results = run_phase3(splits)
            phase3_time = time.time() - phase3_start
            print(f"\nPhase 3 Duration: {phase3_time:.2f} seconds ({phase3_time/60:.2f} minutes)")
        except Exception as e:
            print(f"\nPhase 3 Failed: {e}")
            import traceback
            traceback.print_exc()
            return
    else:
        print("\nSkipping Phase 3 (Multilingual Training)")
    
    # Phase 4: Zero-Shot Learning
    if 4 not in skip_phases:
        print("\n" + "="*80)
        print(" "*30 + "PHASE 4 OF 5")
        print("="*80)
        phase4_start = time.time()
        
        try:
            zeroshot_results = run_phase4(splits)
            phase4_time = time.time() - phase4_start
            print(f"\nPhase 4 Duration: {phase4_time:.2f} seconds ({phase4_time/60:.2f} minutes)")
        except Exception as e:
            print(f"\nPhase 4 Failed: {e}")
            import traceback
            traceback.print_exc()
            return
    else:
        print("\nSkipping Phase 4 (Zero-Shot Learning)")
    
    # Phase 5: Comprehensive Comparison
    if 5 not in skip_phases:
        print("\n" + "="*80)
        print(" "*30 + "PHASE 5 OF 5")
        print("="*80)
        phase5_start = time.time()
        
        try:
            results_df, all_results = run_phase5(splits)
            phase5_time = time.time() - phase5_start
            print(f"\nPhase 5 Duration: {phase5_time:.2f} seconds ({phase5_time/60:.2f} minutes)")
        except Exception as e:
            print(f"\nPhase 5 Failed: {e}")
            import traceback
            traceback.print_exc()
            return
    else:
        print("\nSkipping Phase 5 (Comprehensive Comparison)")
    
    # Final summary
    total_time = time.time() - total_start_time
    
    print("\n" + "="*80)
    print(" "*25 + "PIPELINE COMPLETED")
    print("="*80)
    
    print(f"\nTotal Execution Time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
    print(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    print("\nResults Summary:")
    print("-" * 60)
    print(f"All experiments completed successfully")
    print(f"Results saved in: {PATHS['results']}/")
    print(f"Figures saved in: {PATHS['figures']}/")
    print(f"Models saved in: {PATHS['models']}/")
    
    print("\nKey Output Files:")
    print(f"  - Master Results: {PATHS['results']}/master_results.csv")
    print(f"  - Visualizations: {PATHS['figures']}/comparison_*.png")
    print(f"  - Individual Results: {PATHS['results']}/[monolingual|multilingual|zeroshot]/")
    
    print("\nNext Steps:")
    print("  1. Review master_results.csv for performance metrics")
    print("  2. Examine visualizations in figures/ directory")
    print("  3. Analyze confusion matrices for error patterns")
    print("  4. Compare approach performance across languages")
    print("  5. Write thesis discussion based on findings")
    
    print("\n" + "="*80)


def run_single_phase(phase_number):
    """Run a single phase"""
    import pickle
    
    if phase_number == 1:
        run_phase1()
    else:
        # Load splits for other phases
        with open(f"{PATHS['data']}/data_splits.pkl", 'rb') as f:
            splits = pickle.load(f)
        
        if phase_number == 2:
            run_phase2(splits)
        elif phase_number == 3:
            run_phase3(splits)
        elif phase_number == 4:
            run_phase4(splits)
        elif phase_number == 5:
            run_phase5(splits)
        else:
            print(f"Invalid phase number: {phase_number}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Multilingual Sentiment Analysis Pipeline')
    parser.add_argument('--phase', type=int, choices=[1, 2, 3, 4, 5],
                       help='Run specific phase only (1-5)')
    parser.add_argument('--skip', type=int, nargs='+', choices=[1, 2, 3, 4, 5],
                       help='Skip specific phases (e.g., --skip 1 2)')
    
    args = parser.parse_args()
    
    if args.phase:
        # Run single phase
        print(f"\nRunning Phase {args.phase} only...")
        run_single_phase(args.phase)
    else:
        # Run complete pipeline
        skip_phases = args.skip if args.skip else []
        run_complete_pipeline(skip_phases)
