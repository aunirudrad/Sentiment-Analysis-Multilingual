"""
Validation Script - Test Implementation Before Full Run
Run this to verify everything is set up correctly
"""

import sys
import os


def print_section(title):
    """Print section header"""
    print("\n" + "="*60)
    print(f" {title}")
    print("="*60)


def check_python_version():
    """Check Python version"""
    print_section("1. CHECKING PYTHON VERSION")
    
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major >= 3 and version.minor >= 8:
        print("Python version is compatible (3.8+)")
        return True
    else:
        print("Python version too old. Need 3.8+")
        return False


def check_dependencies():
    """Check if all required packages are installed"""
    print_section("2. CHECKING DEPENDENCIES")
    
    required_packages = {
        'torch': 'PyTorch',
        'transformers': 'Transformers',
        'datasets': 'Datasets',
        'sklearn': 'Scikit-learn',
        'pandas': 'Pandas',
        'numpy': 'NumPy',
        'matplotlib': 'Matplotlib',
        'seaborn': 'Seaborn',
    }
    
    all_installed = True
    
    for package, name in required_packages.items():
        try:
            __import__(package)
            print(f"{name:15} - Installed")
        except ImportError:
            print(f"{name:15} - NOT INSTALLED")
            all_installed = False
    
    return all_installed


def check_cuda():
    """Check CUDA availability"""
    print_section("3. CHECKING GPU/CUDA")
    
    try:
        import torch
        
        print(f"PyTorch version: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        
        if torch.cuda.is_available():
            print(f"CUDA version: {torch.version.cuda}")
            print(f"CUDA device count: {torch.cuda.device_count()}")
            print(f"CUDA device name: {torch.cuda.get_device_name(0)}")
            print(f"CUDA device memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
            print("GPU is available and ready")
            return True
        else:
            print("WARNING: No GPU detected. Training will be VERY slow on CPU.")
            print("   Consider using Google Colab with GPU runtime.")
            return False
    except Exception as e:
        print(f"Error checking CUDA: {e}")
        return False


def check_project_files():
    """Check if all project files exist"""
    print_section("4. CHECKING PROJECT FILES")
    
    required_files = [
        'config.py',
        'phase1_data_preprocessing.py',
        'phase2_monolingual_training.py',
        'phase3_multilingual_training.py',
        'phase4_zeroshot_learning.py',
        'phase5_comprehensive_comparison.py',
        'main.py',
        'requirements.txt',
        'README.md',
    ]
    
    all_present = True
    
    for file in required_files:
        if os.path.exists(file):
            print(f"{file}")
        else:
            print(f"{file} - MISSING")
            all_present = False
    
    return all_present


def check_imports():
    """Check if project modules can be imported"""
    print_section("5. CHECKING MODULE IMPORTS")
    
    modules = [
        'config',
        'phase1_data_preprocessing',
        'phase2_monolingual_training',
        'phase3_multilingual_training',
        'phase4_zeroshot_learning',
        'phase5_comprehensive_comparison',
    ]
    
    all_imported = True
    
    for module in modules:
        try:
            __import__(module)
            print(f"{module}")
        except Exception as e:
            print(f"{module} - Error: {str(e)[:50]}")
            all_imported = False
    
    return all_imported


def check_directories():
    """Check if directories can be created"""
    print_section("6. CHECKING DIRECTORY CREATION")
    
    try:
        from config import PATHS
        
        for name, path in PATHS.items():
            try:
                os.makedirs(path, exist_ok=True)
                print(f"{name:10} - {path}")
            except Exception as e:
                print(f"{name:10} - Error: {e}")
                return False
        
        return True
    except Exception as e:
        print(f"Error importing config: {e}")
        return False


def test_dataset_access():
    """Test if dataset can be accessed"""
    print_section("7. TESTING DATASET ACCESS")
    
    try:
        from datasets import load_dataset
        
        print("Attempting to load dataset (this may take a moment)...")
        dataset = load_dataset('dhruv0808/indic_sentiment_analyzer', split='train', streaming=True)
        
        # Get first sample
        sample = next(iter(dataset))
        print(f"Dataset accessible")
        print(f"   Sample keys: {list(sample.keys())}")
        return True
    except Exception as e:
        print(f"Cannot access dataset: {e}")
        print("   Check internet connection")
        return False


def test_model_loading():
    """Test if a model can be loaded"""
    print_section("8. TESTING MODEL LOADING")
    
    try:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        
        print("Loading DistilBERT (small model for testing)...")
        tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')
        model = AutoModelForSequenceClassification.from_pretrained(
            'distilbert-base-uncased',
            num_labels=3
        )
        
        print(f"Model loaded successfully")
        print(f"   Parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        # Test tokenization
        text = "This is a test sentence."
        tokens = tokenizer(text, return_tensors='pt')
        print(f"Tokenization works")
        
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        return False


def estimate_requirements():
    """Estimate resource requirements"""
    print_section("9. RESOURCE REQUIREMENTS ESTIMATION")
    
    print("\nMinimum Requirements:")
    print("  RAM: 8GB")
    print("  GPU: Not required but HIGHLY recommended")
    print("  Storage: 5GB free space")
    print("  Time (CPU): 24-48 hours")
    
    print("\nRecommended Requirements:")
    print("  RAM: 16GB+")
    print("  GPU: NVIDIA T4 or better (10GB+ VRAM)")
    print("  Storage: 10GB free space")
    print("  Time (GPU): 4-6 hours")
    
    # Check current resources
    try:
        import psutil
        
        ram = psutil.virtual_memory()
        disk = psutil.disk_usage('.')
        
        print(f"\nYour System:")
        print(f"  RAM: {ram.total / 1e9:.1f} GB (Available: {ram.available / 1e9:.1f} GB)")
        print(f"  Disk: {disk.free / 1e9:.1f} GB free")
        
        if ram.available < 8e9:
            print("  WARNING: Low available RAM. Consider closing other programs.")
        if disk.free < 5e9:
            print("  WARNING: Low disk space. May need to free up space.")
    except:
        print("\n(Install psutil to see system resources: pip install psutil)")


def run_validation():
    """Run complete validation"""
    print("\n" + "="*60)
    print(" "*15 + "VALIDATION SCRIPT")
    print("="*60)
    print("\nThis script will check if your environment is ready")
    print("to run the Multilingual Sentiment Analysis pipeline.")
    
    results = []
    
    # Run all checks
    results.append(("Python Version", check_python_version()))
    results.append(("Dependencies", check_dependencies()))
    results.append(("GPU/CUDA", check_cuda()))
    results.append(("Project Files", check_project_files()))
    results.append(("Module Imports", check_imports()))
    results.append(("Directories", check_directories()))
    results.append(("Dataset Access", test_dataset_access()))
    results.append(("Model Loading", test_model_loading()))
    
    # Estimate requirements
    estimate_requirements()
    
    # Summary
    print_section("VALIDATION SUMMARY")
    
    print("\nResults:")
    for name, status in results:
        icon = "[OK]" if status else "[FAIL]"
        print(f"  {icon} {name}")
    
    passed = sum(1 for _, status in results if status)
    total = len(results)
    
    print(f"\nPassed: {passed}/{total}")
    
    # Recommendations
    print("\n" + "="*60)
    print(" RECOMMENDATIONS")
    print("="*60)
    
    critical_checks = results[:6]  # First 6 are critical
    optional_checks = results[6:]  # Last 2 are optional
    
    critical_passed = all(status for _, status in critical_checks)
    
    if critical_passed:
        print("\nYour environment is ready!")
        print("\nYou can now run the pipeline:")
        print("  python main.py")
        
        if not results[2][1]:  # No GPU
            print("\nWARNING: No GPU detected.")
            print("   Training will be very slow on CPU (~24-48 hours).")
            print("   Consider using Google Colab with GPU runtime.")
    else:
        print("\nYour environment is NOT ready.")
        print("\nPlease fix the following issues:")
        
        for name, status in critical_checks:
            if not status:
                print(f"  - {name}")
        
        print("\nAfter fixing, run this script again:")
        print("  python validate_setup.py")
    
    # Optional checks
    if not all(status for _, status in optional_checks):
        print("\nWARNING: Optional checks failed:")
        for name, status in optional_checks:
            if not status:
                print(f"  - {name}")
        print("\nThese are not critical but recommended to fix.")
    
    print("\n" + "="*60)
    
    return critical_passed


if __name__ == "__main__":
    try:
        success = run_validation()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\nValidation interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n\nUnexpected error during validation: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
