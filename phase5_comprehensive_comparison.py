"""
Phase 5: Comprehensive Comparison and Analysis
Compare all approaches and create visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
from config import PATHS, LABEL_DECODING


class ResultsAnalyzer:
    """Analyze and compare all experimental results"""
    
    def __init__(self):
        self.all_results = {}
        self.load_all_results()
    
    def load_all_results(self):
        """Load results from all phases"""
        print("Loading results from all phases...")
        
        # Monolingual results
        mono_dir = f"{PATHS['results']}/monolingual"
        if os.path.exists(mono_dir):
            for language in ['english', 'bangla', 'hindi']:
                result_file = f"{mono_dir}/results_{language}.json"
                if os.path.exists(result_file):
                    with open(result_file, 'r') as f:
                        self.all_results[f'mono_{language}'] = json.load(f)
                        print(f"   Loaded: {language}")
        
        # Multilingual results
        multi_dir = f"{PATHS['results']}/multilingual"
        if os.path.exists(multi_dir):
            for model_type in ['mbert', 'xlmr']:
                result_file = f"{multi_dir}/results_{model_type}.json"
                if os.path.exists(result_file):
                    with open(result_file, 'r') as f:
                        self.all_results[f'multi_{model_type}'] = json.load(f)
                        print(f"   Loaded: {model_type}")
        
        # Zero-shot results
        zero_dir = f"{PATHS['results']}/zeroshot"
        zero_file = f"{zero_dir}/results_zeroshot.json"
        if os.path.exists(zero_file):
            with open(zero_file, 'r') as f:
                self.all_results['zeroshot'] = json.load(f)
                print(f"   Loaded: zero-shot")
        
        print(f"\nTotal experiments loaded: {len(self.all_results)}")
    
    def create_master_dataframe(self):
        """Create comprehensive results table"""
        print("\nCreating master results DataFrame...")
        
        rows = []
        
        # Monolingual results
        for key in ['mono_english', 'mono_bangla', 'mono_hindi']:
            if key in self.all_results:
                result = self.all_results[key]
                rows.append({
                    'Approach': 'Monolingual',
                    'Model': result.get('model', 'Unknown'),
                    'Language': result['language'].capitalize(),
                    'Accuracy': result['accuracy'],
                    'Precision': result['precision'],
                    'Recall': result['recall'],
                    'F1-Score': result['f1'],
                    'Training Time (s)': result.get('training_time', 0)
                })
        
        # Multilingual results
        for model_type in ['mbert', 'xlmr']:
            key = f'multi_{model_type}'
            if key in self.all_results:
                result = self.all_results[key]
                for language in ['english', 'bangla', 'hindi']:
                    if language in result['languages']:
                        lang_result = result['languages'][language]
                        rows.append({
                            'Approach': 'Multilingual',
                            'Model': model_type.upper(),
                            'Language': language.capitalize(),
                            'Accuracy': lang_result['accuracy'],
                            'Precision': lang_result['precision'],
                            'Recall': lang_result['recall'],
                            'F1-Score': lang_result['f1'],
                            'Training Time (s)': result.get('training_time', 0)
                        })
        
        # Zero-shot results
        if 'zeroshot' in self.all_results:
            result = self.all_results['zeroshot']
            for language in ['english', 'bangla', 'hindi']:
                if language in result['languages']:
                    lang_result = result['languages'][language]
                    rows.append({
                        'Approach': 'Zero-Shot',
                        'Model': 'XLM-R',
                        'Language': language.capitalize(),
                        'Accuracy': lang_result['accuracy'],
                        'Precision': lang_result['precision'],
                        'Recall': lang_result['recall'],
                        'F1-Score': lang_result['f1'],
                        'Training Time (s)': result.get('training_time', 0)
                    })
        
        df = pd.DataFrame(rows)
        print("\nMaster DataFrame created")
        print(df.to_string())
        
        return df
    
    def save_master_results(self, df):
        """Save master results to CSV"""
        csv_path = f"{PATHS['results']}/master_results.csv"
        df.to_csv(csv_path, index=False)
        print(f"\nSaved to: {csv_path}")


class Visualizer:
    """Create comprehensive visualizations"""
    
    def __init__(self, df, all_results):
        self.df = df
        self.all_results = all_results
        
        # Set style
        plt.style.use('seaborn-v0_8-whitegrid')
        sns.set_palette("husl")
    
    def create_all_visualizations(self):
        """Generate all comparison plots"""
        print("\nCreating visualizations...")
        
        self.plot_overall_performance()
        self.plot_cross_language_comparison()
        self.plot_by_approach()
        self.plot_metric_heatmap()
        self.plot_training_time()
        self.plot_zeroshot_analysis()
        
        print("\nAll visualizations created")
    
    def plot_overall_performance(self):
        """Plot overall performance comparison"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        
        for idx, metric in enumerate(metrics):
            ax = axes[idx // 2, idx % 2]
            
            # Create grouped bar plot
            pivot_df = self.df.pivot_table(
                values=metric,
                index='Language',
                columns='Approach',
                aggfunc='mean'
            )
            
            pivot_df.plot(kind='bar', ax=ax, width=0.8)
            ax.set_title(f'{metric} by Approach and Language', fontsize=12, fontweight='bold')
            ax.set_xlabel('Language')
            ax.set_ylabel(metric)
            ax.legend(title='Approach')
            ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
            ax.grid(axis='y', alpha=0.3)
            
            # Add value labels
            for container in ax.containers:
                ax.bar_label(container, fmt='%.3f', fontsize=8)
        
        plt.tight_layout()
        save_path = f"{PATHS['figures']}/comparison_overall_performance.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"   Saved: {save_path}")
        plt.close()
    
    def plot_cross_language_comparison(self):
        """Compare performance across languages"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        languages = ['English', 'Bangla', 'Hindi']
        
        for idx, language in enumerate(languages):
            ax = axes[idx]
            lang_df = self.df[self.df['Language'] == language]
            
            # Create grouped bar plot
            x = np.arange(len(lang_df))
            width = 0.2
            
            metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
            for i, metric in enumerate(metrics):
                values = lang_df[metric].values
                ax.bar(x + i * width, values, width, label=metric)
            
            ax.set_title(f'{language} Performance', fontsize=12, fontweight='bold')
            ax.set_xlabel('Model Configuration')
            ax.set_ylabel('Score')
            ax.set_xticks(x + width * 1.5)
            ax.set_xticklabels([f"{row['Approach']}\n{row['Model']}" 
                               for _, row in lang_df.iterrows()], 
                              rotation=45, ha='right', fontsize=8)
            ax.legend()
            ax.grid(axis='y', alpha=0.3)
            ax.set_ylim(0, 1.1)
        
        plt.tight_layout()
        save_path = f"{PATHS['figures']}/comparison_cross_language.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"   Saved: {save_path}")
        plt.close()
    
    def plot_by_approach(self):
        """Compare different approaches"""
        fig, ax = plt.subplots(figsize=(14, 8))
        
        # Create grouped box plot
        approaches = self.df['Approach'].unique()
        positions = []
        labels = []
        
        for i, approach in enumerate(approaches):
            approach_df = self.df[self.df['Approach'] == approach]
            
            for j, metric in enumerate(['Accuracy', 'Precision', 'Recall', 'F1-Score']):
                pos = i * 5 + j
                positions.append(pos)
                values = approach_df[metric].values
                
                bp = ax.boxplot([values], positions=[pos], widths=0.6,
                               patch_artist=True, showmeans=True)
                
                colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']
                bp['boxes'][0].set_facecolor(colors[j])
                bp['boxes'][0].set_alpha(0.7)
                
                if i == 0:
                    labels.append(metric)
                else:
                    labels.append('')
        
        ax.set_xticks([i * 5 + 1.5 for i in range(len(approaches))])
        ax.set_xticklabels(approaches)
        ax.set_ylabel('Score')
        ax.set_title('Performance Distribution by Approach', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        # Create custom legend
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor='#3498db', alpha=0.7, label='Accuracy'),
                          Patch(facecolor='#e74c3c', alpha=0.7, label='Precision'),
                          Patch(facecolor='#2ecc71', alpha=0.7, label='Recall'),
                          Patch(facecolor='#f39c12', alpha=0.7, label='F1-Score')]
        ax.legend(handles=legend_elements, loc='lower right')
        
        plt.tight_layout()
        save_path = f"{PATHS['figures']}/comparison_by_approach.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"   Saved: {save_path}")
        plt.close()
    
    def plot_metric_heatmap(self):
        """Create heatmap of all metrics"""
        fig, axes = plt.subplots(1, 2, figsize=(16, 8))
        
        # F1-Score heatmap
        ax = axes[0]
        pivot_f1 = self.df.pivot_table(
            values='F1-Score',
            index=['Approach', 'Model'],
            columns='Language',
            aggfunc='mean'
        )
        
        sns.heatmap(pivot_f1, annot=True, fmt='.3f', cmap='YlGnBu',
                   ax=ax, cbar_kws={'label': 'F1-Score'})
        ax.set_title('F1-Score Heatmap', fontsize=12, fontweight='bold')
        ax.set_xlabel('Language')
        ax.set_ylabel('Approach - Model')
        
        # Accuracy heatmap
        ax = axes[1]
        pivot_acc = self.df.pivot_table(
            values='Accuracy',
            index=['Approach', 'Model'],
            columns='Language',
            aggfunc='mean'
        )
        
        sns.heatmap(pivot_acc, annot=True, fmt='.3f', cmap='YlOrRd',
                   ax=ax, cbar_kws={'label': 'Accuracy'})
        ax.set_title('Accuracy Heatmap', fontsize=12, fontweight='bold')
        ax.set_xlabel('Language')
        ax.set_ylabel('Approach - Model')
        
        plt.tight_layout()
        save_path = f"{PATHS['figures']}/comparison_metric_heatmap.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"   Saved: {save_path}")
        plt.close()
    
    def plot_training_time(self):
        """Compare training times"""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Get unique training times
        time_df = self.df.drop_duplicates(subset=['Approach', 'Model'])
        
        x = np.arange(len(time_df))
        times = time_df['Training Time (s)'].values / 60  # Convert to minutes
        
        bars = ax.bar(x, times, color=['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6'][:len(time_df)])
        
        ax.set_xlabel('Model Configuration')
        ax.set_ylabel('Training Time (minutes)')
        ax.set_title('Training Time Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([f"{row['Approach']}\n{row['Model']}" 
                           for _, row in time_df.iterrows()], 
                          rotation=45, ha='right')
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}m',
                   ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        save_path = f"{PATHS['figures']}/comparison_training_time.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"   Saved: {save_path}")
        plt.close()
    
    def plot_zeroshot_analysis(self):
        """Analyze zero-shot transfer performance"""
        if 'zeroshot' not in self.all_results:
            print("   Skipping zero-shot analysis (no results)")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Get zero-shot data
        zero_df = self.df[self.df['Approach'] == 'Zero-Shot']
        
        if len(zero_df) == 0:
            print("   Skipping zero-shot analysis (no data)")
            return
        
        # Plot 1: Transfer performance
        ax = axes[0]
        languages = zero_df['Language'].values
        f1_scores = zero_df['F1-Score'].values
        
        colors = ['#2ecc71' if lang == 'English' else '#e74c3c' for lang in languages]
        bars = ax.bar(range(len(languages)), f1_scores, color=colors, alpha=0.7)
        
        ax.set_xlabel('Language')
        ax.set_ylabel('F1-Score')
        ax.set_title('Zero-Shot Transfer Performance', fontsize=12, fontweight='bold')
        ax.set_xticks(range(len(languages)))
        ax.set_xticklabels(languages)
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor='#2ecc71', alpha=0.7, label='Source Language'),
                          Patch(facecolor='#e74c3c', alpha=0.7, label='Target Language (Zero-Shot)')]
        ax.legend(handles=legend_elements)
        
        # Plot 2: Performance drop
        ax = axes[1]
        if len(zero_df) > 0:
            english_f1 = zero_df[zero_df['Language'] == 'English']['F1-Score'].values[0]
            target_langs = zero_df[zero_df['Language'] != 'English']
            
            if len(target_langs) > 0:
                drops = [(english_f1 - row['F1-Score']) * 100 for _, row in target_langs.iterrows()]
                lang_names = target_langs['Language'].values
                
                bars = ax.barh(range(len(lang_names)), drops, color='#e74c3c', alpha=0.7)
                
                ax.set_ylabel('Target Language')
                ax.set_xlabel('Performance Drop (%)')
                ax.set_title('Zero-Shot Performance Gap', fontsize=12, fontweight='bold')
                ax.set_yticks(range(len(lang_names)))
                ax.set_yticklabels(lang_names)
                ax.grid(axis='x', alpha=0.3)
                
                # Add value labels
                for i, bar in enumerate(bars):
                    width = bar.get_width()
                    ax.text(width, bar.get_y() + bar.get_height()/2.,
                           f'{width:.1f}%',
                           ha='left', va='center', fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        save_path = f"{PATHS['figures']}/comparison_zeroshot_analysis.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"   Saved: {save_path}")
        plt.close()


def generate_insights(df, all_results):
    """Generate key insights from results"""
    print("\nKey Findings:")
    print("="*60)
    
    # Best overall model
    best_overall = df.loc[df['F1-Score'].idxmax()]
    print(f"\n1. Best Overall Performance:")
    print(f"   {best_overall['Approach']} - {best_overall['Model']}")
    print(f"   Language: {best_overall['Language']}")
    print(f"   F1-Score: {best_overall['F1-Score']:.4f}")
    
    # Best per language
    print(f"\n2. Best Model per Language:")
    for language in ['English', 'Bangla', 'Hindi']:
        lang_df = df[df['Language'] == language]
        best_lang = lang_df.loc[lang_df['F1-Score'].idxmax()]
        print(f"   {language}: {best_lang['Approach']} - {best_lang['Model']} (F1: {best_lang['F1-Score']:.4f})")
    
    # Approach comparison
    print(f"\n3. Average Performance by Approach:")
    approach_avg = df.groupby('Approach')['F1-Score'].mean().sort_values(ascending=False)
    for approach, f1 in approach_avg.items():
        print(f"   {approach}: {f1:.4f}")
    
    # Cross-lingual insights
    print(f"\n4. Cross-Lingual Performance:")
    for approach in df['Approach'].unique():
        approach_df = df[df['Approach'] == approach]
        avg_f1 = approach_df['F1-Score'].mean()
        std_f1 = approach_df['F1-Score'].std()
        print(f"   {approach}: Mean={avg_f1:.4f}, Std={std_f1:.4f}")
    
    # Zero-shot specific
    if 'Zero-Shot' in df['Approach'].values:
        print(f"\n5. Zero-Shot Transfer Analysis:")
        zero_df = df[df['Approach'] == 'Zero-Shot']
        english_f1 = zero_df[zero_df['Language'] == 'English']['F1-Score'].values[0]
        
        for language in ['Bangla', 'Hindi']:
            lang_f1 = zero_df[zero_df['Language'] == language]['F1-Score'].values[0]
            drop = (english_f1 - lang_f1) * 100
            retention = (lang_f1 / english_f1) * 100
            print(f"   {language}:")
            print(f"     Performance drop: {drop:.2f}%")
            print(f"     Performance retention: {retention:.2f}%")


def run_phase5(splits):
    """Execute complete Phase 5 pipeline"""
    print("\n" + "="*70)
    print(" "*15 + "PHASE 5: COMPREHENSIVE COMPARISON")
    print("="*70)
    
    # Analyze results
    analyzer = ResultsAnalyzer()
    df = analyzer.create_master_dataframe()
    analyzer.save_master_results(df)
    
    # Create visualizations
    visualizer = Visualizer(df, analyzer.all_results)
    visualizer.create_all_visualizations()
    
    # Generate insights
    generate_insights(df, analyzer.all_results)
    
    # Final summary
    print("\n" + "="*70)
    print("PHASE 5 COMPLETED SUCCESSFULLY!")
    print("="*70)
    
    print("\nOutput Files Generated:")
    print(f"  Master Results: {PATHS['results']}/master_results.csv")
    print(f"  Figures Directory: {PATHS['figures']}/")
    print(f"    - Overall Performance Comparison")
    print(f"    - Cross-Language Analysis")
    print(f"    - Approach Comparison")
    print(f"    - Metric Heatmaps")
    print(f"    - Training Time Comparison")
    print(f"    - Zero-Shot Analysis")
    
    print("\nNext Steps:")
    print("  1. Review visualizations in figures/ directory")
    print("  2. Analyze master_results.csv for detailed metrics")
    print("  3. Examine confusion matrices for error patterns")
    print("  4. Use insights for thesis discussion")
    
    print("\n" + "="*70)
    
    return df, analyzer.all_results


if __name__ == "__main__":
    import pickle
    
    # Load splits (needed for reference)
    with open(f"{PATHS['data']}/data_splits.pkl", 'rb') as f:
        splits = pickle.load(f)
    
    # Run Phase 5
    df, all_results = run_phase5(splits)
