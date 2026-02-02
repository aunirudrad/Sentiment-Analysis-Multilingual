"""
Jupyter Notebook Runner
Interactive notebook-style execution with cell outputs
"""

import os
import sys
from IPython.display import display, HTML, Markdown
import warnings
warnings.filterwarnings('ignore')


class NotebookRunner:
    """Run pipeline in notebook environment with pretty outputs"""
    
    def __init__(self):
        self.results = {}
    
    def print_header(self, text, level=1):
        """Print formatted header"""
        if level == 1:
            display(HTML(f"<h1 style='color: #2E86AB;'>{text}</h1>"))
        elif level == 2:
            display(HTML(f"<h2 style='color: #A23B72;'>{text}</h2>"))
        else:
            display(HTML(f"<h3 style='color: #F18F01;'>{text}</h3>"))
    
    def print_info(self, text):
        """Print info message"""
        display(HTML(f"<p style='color: #06A77D;'><b>INFO:</b> {text}</p>"))
    
    def print_warning(self, text):
        """Print warning message"""
        display(HTML(f"<p style='color: #F77F00;'><b>WARNING:</b> {text}</p>"))
    
    def print_error(self, text):
        """Print error message"""
        display(HTML(f"<p style='color: #D62828;'><b>ERROR:</b> {text}</p>"))
    
    def run_phase1(self):
        """Run Phase 1: Data Preprocessing"""
        self.print_header("Phase 1: Data Preprocessing", level=1)
        
        try:
            from phase1_data_preprocessing import run_phase1
            splits = run_phase1()
            self.results['splits'] = splits
            self.print_info("Phase 1 completed successfully!")
            return splits
        except Exception as e:
            self.print_error(f"Phase 1 failed: {e}")
            raise
    
    def run_phase2(self, splits):
        """Run Phase 2: Monolingual Training"""
        self.print_header("Phase 2: Monolingual Training", level=1)
        
        try:
            from phase2_monolingual_training import run_phase2
            mono_results = run_phase2(splits)
            self.results['monolingual'] = mono_results
            self.print_info("Phase 2 completed successfully!")
            return mono_results
        except Exception as e:
            self.print_error(f"Phase 2 failed: {e}")
            raise
    
    def run_phase3(self, splits):
        """Run Phase 3: Multilingual Training"""
        self.print_header("Phase 3: Multilingual Training", level=1)
        
        try:
            from phase3_multilingual_training import run_phase3
            multi_results = run_phase3(splits)
            self.results['multilingual'] = multi_results
            self.print_info("Phase 3 completed successfully!")
            return multi_results
        except Exception as e:
            self.print_error(f"Phase 3 failed: {e}")
            raise
    
    def run_phase4(self, splits):
        """Run Phase 4: Zero-Shot Learning"""
        self.print_header("Phase 4: Zero-Shot Learning", level=1)
        
        try:
            from phase4_zeroshot_learning import run_phase4
            zeroshot_results = run_phase4(splits)
            self.results['zeroshot'] = zeroshot_results
            self.print_info("Phase 4 completed successfully!")
            return zeroshot_results
        except Exception as e:
            self.print_error(f"Phase 4 failed: {e}")
            raise
    
    def run_phase5(self, splits):
        """Run Phase 5: Comprehensive Comparison"""
        self.print_header("Phase 5: Comprehensive Comparison", level=1)
        
        try:
            from phase5_comprehensive_comparison import run_phase5
            results_df, all_results = run_phase5(splits)
            self.results['comparison'] = (results_df, all_results)
            self.print_info("Phase 5 completed successfully!")
            return results_df, all_results
        except Exception as e:
            self.print_error(f"Phase 5 failed: {e}")
            raise
    
    def run_all(self):
        """Run complete pipeline"""
        self.print_header("Multilingual Sentiment Analysis Pipeline", level=1)
        
        # Phase 1
        splits = self.run_phase1()
        
        # Phase 2
        mono_results = self.run_phase2(splits)
        
        # Phase 3
        multi_results = self.run_phase3(splits)
        
        # Phase 4
        zeroshot_results = self.run_phase4(splits)
        
        # Phase 5
        results_df, all_results = self.run_phase5(splits)
        
        self.print_header("Pipeline Completed!", level=1)
        self.print_info("All phases executed successfully!")
        
        return self.results


def create_notebook_cells():
    """Generate notebook cells as markdown"""
    cells = """
# Cell 1: Setup
```python
# Install required packages (run once)
!pip install transformers datasets scikit-learn matplotlib seaborn torch

# Import notebook runner
from notebook_runner import NotebookRunner
runner = NotebookRunner()
```

# Cell 2: Check Environment
```python
import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
```

# Cell 3: Run Phase 1 - Data Preprocessing
```python
splits = runner.run_phase1()
```

# Cell 4: Run Phase 2 - Monolingual Training
```python
mono_results = runner.run_phase2(splits)
```

# Cell 5: Run Phase 3 - Multilingual Training
```python
multi_results = runner.run_phase3(splits)
```

# Cell 6: Run Phase 4 - Zero-Shot Learning
```python
zeroshot_results = runner.run_phase4(splits)
```

# Cell 7: Run Phase 5 - Comprehensive Comparison
```python
results_df, all_results = runner.run_phase5(splits)
```

# Cell 8: View Results
```python
# Display master results
import pandas as pd
results = pd.read_csv('./results/master_results.csv')
display(results)

# Show best model per language
print("\\nBest Models by Language:")
for lang in ['english', 'bengali', 'hindi']:
    lang_results = results[results['Language'] == lang]
    best = lang_results.loc[lang_results['F1-Score'].idxmax()]
    print(f"{lang}: {best['Approach']} - {best['Model']} (F1: {best['F1-Score']:.4f})")
```

# Cell 9: View Visualizations
```python
from IPython.display import Image, display

# Show comparison plots
display(Image('./figures/comparison_overall_performance.png'))
display(Image('./figures/comparison_cross_language.png'))
display(Image('./figures/comparison_by_approach.png'))
```

# Or run everything at once:
```python
runner = NotebookRunner()
results = runner.run_all()
```
"""
    
    return cells


if __name__ == "__main__":
    print("Notebook Runner Module")
    print("=" * 60)
    print("\nThis module is designed for use in Jupyter notebooks.")
    print("\nUsage:")
    print("  from notebook_runner import NotebookRunner")
    print("  runner = NotebookRunner()")
    print("  results = runner.run_all()")
    print("\nOr run individual phases:")
    print("  splits = runner.run_phase1()")
    print("  mono_results = runner.run_phase2(splits)")
    print("  # etc...")
