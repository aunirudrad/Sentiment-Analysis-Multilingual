"""
Google Colab Utilities
Helper functions for running in Google Colab environment
"""

import os
import sys


def setup_colab_environment():
    """Set up Google Colab environment"""
    print("Setting up Google Colab environment...")
    
    # Check if running in Colab
    try:
        import google.colab
        IN_COLAB = True
        print("Running in Google Colab")
    except:
        IN_COLAB = False
        print("Not running in Google Colab")
        return False
    
    # Mount Google Drive
    print("\nMounting Google Drive...")
    from google.colab import drive
    drive.mount('/content/drive')
    
    # Set working directory
    work_dir = '/content/drive/MyDrive/MUF'
    if not os.path.exists(work_dir):
        os.makedirs(work_dir)
    os.chdir(work_dir)
    print(f"Working directory: {work_dir}")
    
    # Install required packages
    print("\nInstalling required packages...")
    os.system('pip install -q transformers datasets scikit-learn matplotlib seaborn')
    
    # Check GPU
    print("\nChecking GPU...")
    import torch
    if torch.cuda.is_available():
        print(f"GPU available: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        print("WARNING: No GPU available!")
        print("Go to Runtime > Change runtime type > Hardware accelerator > GPU")
    
    print("\nSetup complete!")
    return True


def download_results_from_colab():
    """Download results from Colab to local machine"""
    try:
        import google.colab
        from google.colab import files
        
        print("Downloading results...")
        
        # Download master results
        if os.path.exists('./results/master_results.csv'):
            files.download('./results/master_results.csv')
            print("Downloaded: master_results.csv")
        
        # Download key figures
        figure_files = [
            './figures/comparison_overall_performance.png',
            './figures/comparison_cross_language.png',
            './figures/comparison_by_approach.png',
        ]
        
        for fig_file in figure_files:
            if os.path.exists(fig_file):
                files.download(fig_file)
                print(f"Downloaded: {os.path.basename(fig_file)}")
        
        print("\nAll results downloaded!")
    except ImportError:
        print("Not running in Colab. Use regular file transfer.")


def create_colab_notebook_cell():
    """
    Generate code for Colab notebook cell
    Returns a string that can be copied to Colab
    """
    code = '''
# Multilingual Sentiment Analysis - Google Colab Setup

# Install and import
!pip install -q transformers datasets scikit-learn matplotlib seaborn

# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Set up working directory
import os
work_dir = '/content/drive/MyDrive/MUF'
os.makedirs(work_dir, exist_ok=True)
os.chdir(work_dir)

# Clone or upload your code files here
# Then run:
# !python main.py

# Check GPU
import torch
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Not available'}")

# Run pipeline
from main import run_complete_pipeline
run_complete_pipeline()
'''
    
    return code


if __name__ == "__main__":
    # If running this script directly in Colab
    setup_colab_environment()
    
    print("\nTo run the pipeline, execute:")
    print("python main.py")
