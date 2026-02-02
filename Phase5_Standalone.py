"""
=====================================================================
PHASE 5: COMPREHENSIVE COMPARISON AND VISUALIZATION
=====================================================================
Purpose: Load results from all previous phases, create comparison tables
         and visualizations showing performance across all approaches.

Prerequisites:
  - Phase 2, 3, and 4 must be completed
  - results.json files must exist in phase2/, phase3/, phase4/ directories

Outputs:
  - phase5/master_results.csv: Comprehensive results table
  - phase5/final_comparison.png: Bar charts and heatmaps
  - phase5/summary_report.txt: Text summary of findings

Estimated Time: 1-2 minutes
=====================================================================
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
import sys

# ============ CONFIGURATION ============
SHARED_PATH = '/content/drive/MyDrive/MUF_Results'

CONFIG = {
    'phases_to_check': ['phase2', 'phase3', 'phase4'],
    'languages': ['english', 'bangla', 'hindi'],
    'metrics': ['f1', 'accuracy', 'precision', 'recall'],
    'dpi': 300,
}

# ============ SETUP ============
print("="*70)
print("PHASE 5: COMPREHENSIVE COMPARISON")
print("="*70)

try:
    os.makedirs(f'{SHARED_PATH}/phase5', exist_ok=True)
    print(f"✓ Output directory ready: {SHARED_PATH}/phase5/")
except Exception as e:
    print(f"ERROR: Could not create output directory: {e}")
    sys.exit(1)

# Verify previous phases completed
print(f"\n[1/4] Verifying previous phases...")
for phase in CONFIG['phases_to_check']:
    results_file = f'{SHARED_PATH}/{phase}/results.json'
    if not os.path.exists(results_file):
        print(f"ERROR: {phase}/results.json not found!")
        print(f"  Please run Phase {phase[-1]} first.")
        sys.exit(1)
    print(f"  ✓ {phase} results found")

# ============ LOAD RESULTS ============
print(f"\n[2/4] Loading all results...")
try:
    with open(f'{SHARED_PATH}/phase2/results.json', 'r') as f:
        mono_results = json.load(f)
    print(f"  ✓ Monolingual results loaded")
    
    with open(f'{SHARED_PATH}/phase3/results.json', 'r') as f:
        multi_results = json.load(f)
    print(f"  ✓ Multilingual results loaded")
    
    with open(f'{SHARED_PATH}/phase4/results.json', 'r') as f:
        zeroshot_results = json.load(f)
    print(f"  ✓ Zero-shot results loaded")
except Exception as e:
    print(f"ERROR loading results: {e}")
    sys.exit(1)

# ============ COMPILE COMPARISON DATA ============
print(f"\n[3/4] Compiling comparison data...")
try:
    comparison_data = []

    for lang in CONFIG['languages']:
        # Monolingual
        if lang in mono_results and isinstance(mono_results[lang], dict):
            comparison_data.append({
                'Approach': 'Monolingual',
                'Language': lang.capitalize(),
                'F1-Score': mono_results[lang].get('f1', 0),
                'Accuracy': mono_results[lang].get('accuracy', 0),
                'Precision': mono_results[lang].get('precision', 0),
                'Recall': mono_results[lang].get('recall', 0),
            })
        
        # Multilingual (mBERT)
        if 'mbert' in multi_results and lang in multi_results['mbert']:
            comparison_data.append({
                'Approach': 'Multilingual (mBERT)',
                'Language': lang.capitalize(),
                'F1-Score': multi_results['mbert'][lang].get('f1', 0),
                'Accuracy': multi_results['mbert'][lang].get('accuracy', 0),
                'Precision': multi_results['mbert'][lang].get('precision', 0),
                'Recall': multi_results['mbert'][lang].get('recall', 0),
            })
        
        # Multilingual (XLM-R)
        if 'xlmr' in multi_results and lang in multi_results['xlmr']:
            comparison_data.append({
                'Approach': 'Multilingual (XLM-R)',
                'Language': lang.capitalize(),
                'F1-Score': multi_results['xlmr'][lang].get('f1', 0),
                'Accuracy': multi_results['xlmr'][lang].get('accuracy', 0),
                'Precision': multi_results['xlmr'][lang].get('precision', 0),
                'Recall': multi_results['xlmr'][lang].get('recall', 0),
            })
        
        # Zero-shot
        if lang in zeroshot_results and isinstance(zeroshot_results[lang], dict):
            comparison_data.append({
                'Approach': 'Zero-Shot (English→All)',
                'Language': lang.capitalize(),
                'F1-Score': zeroshot_results[lang].get('f1', 0),
                'Accuracy': zeroshot_results[lang].get('accuracy', 0),
                'Precision': zeroshot_results[lang].get('precision', 0),
                'Recall': zeroshot_results[lang].get('recall', 0),
            })

    df_comparison = pd.DataFrame(comparison_data)
    print(f"  ✓ Compiled {len(comparison_data)} result entries")
    
except Exception as e:
    print(f"ERROR compiling comparison data: {e}")
    sys.exit(1)

# ============ CREATE VISUALIZATIONS ============
print(f"\n[4/4] Creating visualizations...")
try:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # F1-Score comparison bar chart
    ax = axes[0]
    df_pivot = df_comparison.pivot(index='Language', columns='Approach', values='F1-Score')
    df_pivot.plot(kind='bar', ax=ax, width=0.8, alpha=0.8)
    ax.set_title('F1-Score Comparison Across Approaches', fontsize=14, fontweight='bold')
    ax.set_ylabel('F1-Score')
    ax.set_xlabel('Language')
    ax.legend(title='Approach', bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=0)

    # Performance heatmap
    ax = axes[1]
    heatmap_data = df_comparison.pivot(index='Approach', columns='Language', values='F1-Score')
    sns.heatmap(heatmap_data, annot=True, fmt='.4f', cmap='RdYlGn', ax=ax, 
                vmin=0.5, vmax=0.9, cbar_kws={'label': 'F1-Score'})
    ax.set_title('Performance Heatmap (F1-Score)', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig(f'{SHARED_PATH}/phase5/final_comparison.png', dpi=CONFIG['dpi'], bbox_inches='tight')
    print(f"  ✓ Saved visualization: final_comparison.png")
    plt.show()
    
except Exception as e:
    print(f"  Warning: Could not create visualizations: {e}")

# ============ SAVE RESULTS ============
try:
    # Save CSV
    df_comparison.to_csv(f'{SHARED_PATH}/phase5/master_results.csv', index=False)
    print(f"  ✓ Saved CSV: master_results.csv")
    
    # Create summary report
    with open(f'{SHARED_PATH}/phase5/summary_report.txt', 'w') as f:
        f.write("="*70 + "\n")
        f.write("COMPREHENSIVE RESULTS SUMMARY\n")
        f.write("="*70 + "\n\n")
        
        f.write("FULL RESULTS TABLE:\n")
        f.write("-"*70 + "\n")
        f.write(df_comparison.to_string(index=False))
        f.write("\n\n")
        
        # Best performing approach per language
        f.write("BEST PERFORMING APPROACH PER LANGUAGE:\n")
        f.write("-"*70 + "\n")
        for lang in CONFIG['languages']:
            lang_data = df_comparison[df_comparison['Language'] == lang.capitalize()]
            best_row = lang_data.loc[lang_data['F1-Score'].idxmax()]
            f.write(f"{lang.capitalize():8s}: {best_row['Approach']:30s} F1={best_row['F1-Score']:.4f}\n")
        
        f.write("\n")
        
        # Overall statistics
        f.write("OVERALL STATISTICS:\n")
        f.write("-"*70 + "\n")
        for approach in df_comparison['Approach'].unique():
            approach_data = df_comparison[df_comparison['Approach'] == approach]
            avg_f1 = approach_data['F1-Score'].mean()
            avg_acc = approach_data['Accuracy'].mean()
            f.write(f"{approach:30s}: Avg F1={avg_f1:.4f}, Avg Acc={avg_acc:.4f}\n")
    
    print(f"  ✓ Saved report: summary_report.txt")
    
except Exception as e:
    print(f"  Warning: Could not save all outputs: {e}")

# ============ DISPLAY RESULTS ============
print("\n" + "="*70)
print("FINAL RESULTS TABLE")
print("="*70)
print(df_comparison.to_string(index=False))

print("\n" + "="*70)
print("BEST PERFORMING APPROACH PER LANGUAGE")
print("="*70)
for lang in CONFIG['languages']:
    lang_data = df_comparison[df_comparison['Language'] == lang.capitalize()]
    if not lang_data.empty:
        best_row = lang_data.loc[lang_data['F1-Score'].idxmax()]
        print(f"{lang.capitalize():8s}: {best_row['Approach']:30s} F1={best_row['F1-Score']:.4f}")

print("\n" + "="*70)
print("PHASE 5 COMPLETE!")
print("="*70)
print(f"All results saved to: {SHARED_PATH}/phase5/")
print(f"\n✓ ALL 5 PHASES COMPLETED SUCCESSFULLY!")
print("="*70)
