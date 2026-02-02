"""
Phase 1: Data Loading and Preprocessing
Implements dataset loading, EDA, preprocessing, and train/test splits
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset
from sklearn.model_selection import train_test_split
import re
import unicodedata
from collections import Counter
import os
import pickle
import json
from config import DATASET_CONFIG, LABEL_ENCODING, PATHS, OUTPUT_CONFIG

# Set visualization style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("Set2")

# Create organized output directories
def create_output_directories():
    """Create organized directory structure for outputs"""
    dirs_to_create = [
        PATHS['preprocessing'],
        f"{PATHS['preprocessing']}/figures",
        f"{PATHS['preprocessing']}/reports",
        f"{PATHS['preprocessing']}/data",
        PATHS['monolingual'],
        f"{PATHS['monolingual']}/figures",
        f"{PATHS['monolingual']}/reports",
        f"{PATHS['monolingual']}/checkpoints",
        PATHS['multilingual'],
        f"{PATHS['multilingual']}/figures",
        f"{PATHS['multilingual']}/reports",
        f"{PATHS['multilingual']}/checkpoints",
        PATHS['zeroshot'],
        f"{PATHS['zeroshot']}/figures",
        f"{PATHS['zeroshot']}/reports",
        f"{PATHS['zeroshot']}/checkpoints",
        PATHS['comparison'],
        f"{PATHS['comparison']}/figures",
        f"{PATHS['comparison']}/reports",
        f"{PATHS['comparison']}/tables",
    ]
    
    for dir_path in dirs_to_create:
        os.makedirs(dir_path, exist_ok=True)
    
    print("✓ Output directory structure created")

create_output_directories()


class DataLoader:
    """Load and prepare dataset from Hugging Face"""
    
    def __init__(self, dataset_name='dhruv0808/indic_sentiment_analyzer'):
        self.dataset_name = dataset_name
        self.df_english = None
        self.df_bangla = None
        self.df_hindi = None
        self.df_combined = None
        
    def load_data(self):
        """Load complete dataset from Hugging Face"""
        print("Loading dataset from Hugging Face...")
        print("Note: Dataset contains 131K samples across 12 Indian languages")
        print("We will filter for English, Bengali (Bangla), and Hindi")
        
        try:
            # Load the dataset (only has 'train' split)
            dataset = load_dataset(self.dataset_name, split='train')
            
            # Convert to pandas DataFrame
            df = pd.DataFrame(dataset)
            
            print(f"Dataset loaded successfully!")
            print(f"Total samples: {len(df)}")
            print(f"Columns: {df.columns.tolist()}")
            
            # Show sample
            if len(df) > 0:
                print(f"\nSample data:")
                print(df.head(2))
            
            return df
        except Exception as e:
            print(f"Error loading dataset: {e}")
            print("\nTrying alternative loading method...")
            try:
                # Alternative: load without specifying split
                dataset = load_dataset(self.dataset_name)
                if 'train' in dataset:
                    df = pd.DataFrame(dataset['train'])
                else:
                    df = pd.DataFrame(dataset)
                print(f"Dataset loaded successfully!")
                print(f"Total samples: {len(df)}")
                return df
            except Exception as e2:
                print(f"Alternative method also failed: {e2}")
                return None
    
    def filter_languages(self, df):
        """Filter and separate English, Bengali (Bangla), and Hindi subsets"""
        print("\nFiltering language subsets...")
        print("Note: Dataset includes 12 languages, we're filtering for 3")
        
        # Get text column name
        text_col = DATASET_CONFIG['text_column']
        
        # Detect languages by text characteristics
        print("Detecting languages from text...")
        self.df_english = df[df[text_col].apply(self._is_english)].copy()
        self.df_bangla = df[df[text_col].apply(self._is_bangla)].copy()
        self.df_hindi = df[df[text_col].apply(self._is_hindi)].copy()
        
        print(f"English samples: {len(self.df_english)}")
        print(f"Bengali/Bangla samples: {len(self.df_bangla)}")
        print(f"Hindi samples: {len(self.df_hindi)}")
        
        # Check if we got reasonable samples
        if len(self.df_english) < 1000:
            print(f"WARNING: Only {len(self.df_english)} English samples found")
        if len(self.df_bangla) < 1000:
            print(f"WARNING: Only {len(self.df_bangla)} Bengali samples found")
        if len(self.df_hindi) < 1000:
            print(f"WARNING: Only {len(self.df_hindi)} Hindi samples found")
        
        # Verify data structure
        self._verify_structure()
        
        return self.df_english, self.df_bangla, self.df_hindi
    
    def _is_english(self, text):
        """Simple heuristic to detect English text"""
        if not isinstance(text, str):
            return False
        return all(ord(char) < 128 or char.isspace() for char in text[:100])
    
    def _is_bangla(self, text):
        """Simple heuristic to detect Bangla text"""
        if not isinstance(text, str):
            return False
        bangla_chars = sum(1 for char in text if '\u0980' <= char <= '\u09FF')
        return bangla_chars > len(text) * 0.3
    
    def _is_hindi(self, text):
        """Simple heuristic to detect Hindi text"""
        if not isinstance(text, str):
            return False
        hindi_chars = sum(1 for char in text if '\u0900' <= char <= '\u097F')
        return hindi_chars > len(text) * 0.3
    
    def _verify_structure(self):
        """Verify data structure and check for anomalies"""
        print("\nVerifying data structure...")
        
        text_col = DATASET_CONFIG['text_column']
        label_col = DATASET_CONFIG['label_column']
        
        for lang_name, df in [('English', self.df_english), 
                               ('Bengali/Bangla', self.df_bangla), 
                               ('Hindi', self.df_hindi)]:
            if df is not None and len(df) > 0:
                print(f"\n{lang_name}:")
                print(f"  Columns: {df.columns.tolist()}")
                print(f"  Missing values: {df.isnull().sum().to_dict()}")
                if text_col in df.columns and label_col in df.columns:
                    print(f"  Sample text: {df[text_col].iloc[0][:100]}...")
                    print(f"  Sample label: {df[label_col].iloc[0]}")


class EDA:
    """Exploratory Data Analysis with comprehensive outputs"""
    
    def __init__(self, df_english, df_bangla, df_hindi):
        self.df_english = df_english
        self.df_bangla = df_bangla
        self.df_hindi = df_hindi
        
        # Create figures directory
        os.makedirs(f"{PATHS['preprocessing']}/figures", exist_ok=True)
        os.makedirs(f"{PATHS['preprocessing']}/reports", exist_ok=True)
        
        # Statistics dictionary
        self.stats = {}
    
    def analyze_all(self):
        """Perform complete EDA"""
        print("\n" + "="*60)
        print("EXPLORATORY DATA ANALYSIS")
        print("="*60)
        
        self.count_samples()
        self.check_class_distribution()
        self.display_sample_texts()
        self.analyze_text_lengths()
        self.check_data_quality()
        self.analyze_vocabulary()
        self.create_visualizations()
        self.save_comprehensive_report()
    
    def count_samples(self):
        """Count samples per language"""
        print("\n1. Sample Counts:")
        counts = {
            'English': len(self.df_english),
            'Bangla': len(self.df_bangla),
            'Hindi': len(self.df_hindi),
            'Total': len(self.df_english) + len(self.df_bangla) + len(self.df_hindi)
        }
        
        for lang, count in counts.items():
            print(f"   {lang}: {count}")
        
        self.stats['sample_counts'] = counts
    
    def check_class_distribution(self):
        """Check sentiment class distribution"""
        print("\n2. Sentiment Class Distribution:")
        
        label_col = DATASET_CONFIG['label_column']
        distributions = {}
        
        for lang_name, df in [('English', self.df_english), 
                               ('Bengali', self.df_bangla), 
                               ('Hindi', self.df_hindi)]:
            print(f"\n   {lang_name}:")
            dist = df[label_col].value_counts()
            dist_dict = {}
            
            for label, count in dist.items():
                percentage = (count / len(df)) * 100
                print(f"     {label}: {count} ({percentage:.2f}%)")
                dist_dict[label] = {'count': int(count), 'percentage': float(percentage)}
            
            distributions[lang_name] = dist_dict
        
        self.stats['class_distributions'] = distributions
    
    def display_sample_texts(self):
        """Display sample texts from each language"""
        print("\n3. Sample Texts:")
        
        text_col = DATASET_CONFIG['text_column']
        samples = {}
        
        for lang_name, df in [('English', self.df_english), 
                               ('Bengali', self.df_bangla), 
                               ('Hindi', self.df_hindi)]:
            print(f"\n   {lang_name} samples:")
            lang_samples = []
            for i, (idx, row) in enumerate(df.head(3).iterrows(), 1):
                text = row[text_col]
                label = row[DATASET_CONFIG['label_column']]
                print(f"     {i}. [{label}] {text[:100]}...")
                lang_samples.append({'text': text[:200], 'label': label})
            
            samples[lang_name] = lang_samples
        
        self.stats['sample_texts'] = samples
    
    def analyze_text_lengths(self):
        """Analyze text length statistics"""
        print("\n4. Text Length Statistics:")
        
        text_col = DATASET_CONFIG['text_column']
        length_stats = {}
        
        for lang_name, df in [('English', self.df_english), 
                               ('Bengali', self.df_bangla), 
                               ('Hindi', self.df_hindi)]:
            lengths = df[text_col].str.len()
            word_counts = df[text_col].str.split().str.len()
            
            stats = {
                'char_min': int(lengths.min()),
                'char_max': int(lengths.max()),
                'char_mean': float(lengths.mean()),
                'char_median': float(lengths.median()),
                'char_std': float(lengths.std()),
                'word_min': int(word_counts.min()),
                'word_max': int(word_counts.max()),
                'word_mean': float(word_counts.mean()),
                'word_median': float(word_counts.median()),
            }
            
            print(f"\n   {lang_name}:")
            print(f"     Characters - Min: {stats['char_min']}, Max: {stats['char_max']}, Mean: {stats['char_mean']:.2f}")
            print(f"     Words - Min: {stats['word_min']}, Max: {stats['word_max']}, Mean: {stats['word_mean']:.2f}")
            
            length_stats[lang_name] = stats
        
        self.stats['length_statistics'] = length_stats
    
    def check_data_quality(self):
        """Check for data quality issues"""
        print("\n5. Data Quality Check:")
        
        text_col = DATASET_CONFIG['text_column']
        quality_stats = {}
        
        for lang_name, df in [('English', self.df_english), 
                               ('Bengali', self.df_bangla), 
                               ('Hindi', self.df_hindi)]:
            missing = int(df[text_col].isnull().sum())
            empty = int((df[text_col].str.strip() == '').sum())
            duplicates = int(df[text_col].duplicated().sum())
            
            stats = {
                'missing_values': missing,
                'empty_strings': empty,
                'duplicates': duplicates,
                'total_samples': len(df)
            }
            
            print(f"\n   {lang_name}:")
            print(f"     Missing values: {missing}")
            print(f"     Empty strings: {empty}")
            print(f"     Duplicates: {duplicates}")
            
            quality_stats[lang_name] = stats
        
        self.stats['data_quality'] = quality_stats
    
    def analyze_vocabulary(self):
        """Analyze vocabulary size and diversity"""
        print("\n6. Vocabulary Analysis:")
        
        text_col = DATASET_CONFIG['text_column']
        vocab_stats = {}
        
        for lang_name, df in [('English', self.df_english), 
                               ('Bengali', self.df_bangla), 
                               ('Hindi', self.df_hindi)]:
            # Tokenize and count unique words
            all_words = ' '.join(df[text_col].astype(str)).split()
            unique_words = len(set(all_words))
            total_words = len(all_words)
            
            stats = {
                'unique_words': unique_words,
                'total_words': total_words,
                'vocabulary_richness': float(unique_words / total_words) if total_words > 0 else 0
            }
            
            print(f"\n   {lang_name}:")
            print(f"     Unique words: {unique_words:,}")
            print(f"     Total words: {total_words:,}")
            print(f"     Vocabulary richness: {stats['vocabulary_richness']:.4f}")
            
            vocab_stats[lang_name] = stats
        
        self.stats['vocabulary'] = vocab_stats
    
    def create_visualizations(self):
        """Create comprehensive visualizations"""
        print("\n7. Creating visualizations...")
        
        text_col = DATASET_CONFIG['text_column']
        label_col = DATASET_CONFIG['label_column']
        
        # Prepare data
        language_counts = {
            'English': len(self.df_english),
            'Bengali': len(self.df_bangla),
            'Hindi': len(self.df_hindi)
        }
        
        # Plot 1: Comprehensive overview (2x2 grid)
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Bar chart: samples per language
        ax = axes[0, 0]
        languages = list(language_counts.keys())
        counts = list(language_counts.values())
        bars = ax.bar(languages, counts, color=['#3498db', '#e74c3c', '#2ecc71'], alpha=0.8, edgecolor='black')
        ax.set_title('Samples per Language', fontsize=16, fontweight='bold', pad=20)
        ax.set_ylabel('Number of Samples', fontsize=12)
        ax.set_xlabel('Language', fontsize=12)
        ax.grid(axis='y', alpha=0.3)
        for i, v in enumerate(counts):
            ax.text(i, v + 50, f'{v:,}', ha='center', va='bottom', fontweight='bold', fontsize=11)
        
        # Stacked bar chart: sentiment distribution by language
        ax = axes[0, 1]
        sentiments_data = {}
        for lang_name, df in [('English', self.df_english), 
                               ('Bengali', self.df_bangla), 
                               ('Hindi', self.df_hindi)]:
            sentiment_counts = df[label_col].value_counts()
            sentiments_data[lang_name] = sentiment_counts
        
        sentiment_df = pd.DataFrame(sentiments_data).fillna(0)
        sentiment_df.plot(kind='bar', stacked=True, ax=ax, color=['#3498db', '#e74c3c', '#2ecc71'], alpha=0.8)
        ax.set_title('Sentiment Distribution by Language (Stacked)', fontsize=16, fontweight='bold', pad=20)
        ax.set_ylabel('Number of Samples', fontsize=12)
        ax.set_xlabel('Sentiment', fontsize=12)
        ax.legend(title='Language', fontsize=10)
        ax.grid(axis='y', alpha=0.3)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # Box plot: text length comparison
        ax = axes[1, 0]
        length_data = []
        length_labels = []
        for lang_name, df in [('English', self.df_english), 
                               ('Bengali', self.df_bangla), 
                               ('Hindi', self.df_hindi)]:
            lengths = df[text_col].str.len().values
            length_data.append(lengths)
            length_labels.append(lang_name)
        
        bp = ax.boxplot(length_data, labels=length_labels, patch_artist=True,
                        boxprops=dict(facecolor='lightblue', alpha=0.7),
                        medianprops=dict(color='red', linewidth=2))
        ax.set_title('Text Length Distribution (Characters)', fontsize=16, fontweight='bold', pad=20)
        ax.set_ylabel('Character Count', fontsize=12)
        ax.set_xlabel('Language', fontsize=12)
        ax.grid(axis='y', alpha=0.3)
        
        # Grouped bar chart: sentiment percentages
        ax = axes[1, 1]
        sentiment_pcts = {}
        for lang_name, df in [('English', self.df_english), 
                               ('Bengali', self.df_bangla), 
                               ('Hindi', self.df_hindi)]:
            sentiment_counts = df[label_col].value_counts()
            sentiment_pcts[lang_name] = (sentiment_counts / len(df) * 100).to_dict()
        
        pct_df = pd.DataFrame(sentiment_pcts).T
        pct_df.plot(kind='bar', ax=ax, color=['#e74c3c', '#95a5a6', '#2ecc71'], alpha=0.8, edgecolor='black')
        ax.set_title('Sentiment Distribution (Percentages)', fontsize=16, fontweight='bold', pad=20)
        ax.set_ylabel('Percentage (%)', fontsize=12)
        ax.set_xlabel('Language', fontsize=12)
        ax.legend(title='Sentiment', fontsize=10)
        ax.grid(axis='y', alpha=0.3)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        plt.tight_layout()
        save_path = f"{PATHS['preprocessing']}/figures/eda_overview.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"   ✓ Saved: {save_path}")
        
        # Plot 2: Detailed text length distributions (histograms)
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        
        for idx, (lang_name, df) in enumerate([('English', self.df_english), 
                                                 ('Bengali', self.df_bangla), 
                                                 ('Hindi', self.df_hindi)]):
            # Character length histogram
            ax = axes[0, idx]
            lengths = df[text_col].str.len()
            ax.hist(lengths, bins=50, color=['#3498db', '#e74c3c', '#2ecc71'][idx], alpha=0.7, edgecolor='black')
            ax.set_title(f'{lang_name} - Character Length', fontsize=14, fontweight='bold')
            ax.set_xlabel('Characters', fontsize=11)
            ax.set_ylabel('Frequency', fontsize=11)
            ax.axvline(lengths.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {lengths.mean():.0f}')
            ax.axvline(lengths.median(), color='green', linestyle=':', linewidth=2, label=f'Median: {lengths.median():.0f}')
            ax.legend(fontsize=9)
            ax.grid(alpha=0.3)
            
            # Word count histogram
            ax = axes[1, idx]
            word_counts = df[text_col].str.split().str.len()
            ax.hist(word_counts, bins=50, color=['#3498db', '#e74c3c', '#2ecc71'][idx], alpha=0.7, edgecolor='black')
            ax.set_title(f'{lang_name} - Word Count', fontsize=14, fontweight='bold')
            ax.set_xlabel('Words', fontsize=11)
            ax.set_ylabel('Frequency', fontsize=11)
            ax.axvline(word_counts.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {word_counts.mean():.1f}')
            ax.axvline(word_counts.median(), color='green', linestyle=':', linewidth=2, label=f'Median: {word_counts.median():.0f}')
            ax.legend(fontsize=9)
            ax.grid(alpha=0.3)
        
        plt.tight_layout()
        save_path = f"{PATHS['preprocessing']}/figures/text_length_distributions.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"   ✓ Saved: {save_path}")
        
        # Plot 3: Individual pie charts for each language
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        for idx, (lang_name, df) in enumerate([('English', self.df_english), 
                                                 ('Bengali', self.df_bangla), 
                                                 ('Hindi', self.df_hindi)]):
            ax = axes[idx]
            sentiment_counts = df[label_col].value_counts()
            colors = ['#e74c3c', '#95a5a6', '#2ecc71']  # Red, Gray, Green
            explode = (0.05, 0.05, 0.05)
            
            ax.pie(sentiment_counts.values, labels=sentiment_counts.index, 
                   autopct='%1.1f%%', startangle=90, colors=colors, explode=explode,
                   shadow=True, textprops={'fontsize': 11, 'fontweight': 'bold'})
            ax.set_title(f'{lang_name}\nSentiment Distribution', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        save_path = f"{PATHS['preprocessing']}/figures/sentiment_distributions.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"   ✓ Saved: {save_path}")
        
        plt.close('all')
    
    def save_comprehensive_report(self):
        """Save comprehensive EDA report"""
        print("\n8. Saving comprehensive report...")
        
        # Save statistics as JSON
        stats_path = f"{PATHS['preprocessing']}/reports/eda_statistics.json"
        with open(stats_path, 'w', encoding='utf-8') as f:
            json.dump(self.stats, f, indent=4, ensure_ascii=False)
        print(f"   ✓ Statistics saved: {stats_path}")
        
        # Create detailed text report
        report_path = f"{PATHS['preprocessing']}/reports/eda_report.txt"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write(" "*20 + "EXPLORATORY DATA ANALYSIS REPORT\n")
            f.write(" "*15 + "Multilingual Sentiment Analysis Project\n")
            f.write("="*80 + "\n\n")
            
            f.write("1. DATASET OVERVIEW\n")
            f.write("-"*80 + "\n")
            for lang, count in self.stats['sample_counts'].items():
                f.write(f"   {lang}: {count:,} samples\n")
            
            f.write("\n2. SENTIMENT CLASS DISTRIBUTION\n")
            f.write("-"*80 + "\n")
            for lang, dist in self.stats['class_distributions'].items():
                f.write(f"\n   {lang}:\n")
                for sentiment, data in dist.items():
                    f.write(f"      {sentiment}: {data['count']:,} ({data['percentage']:.2f}%)\n")
            
            f.write("\n3. TEXT LENGTH STATISTICS\n")
            f.write("-"*80 + "\n")
            for lang, stats in self.stats['length_statistics'].items():
                f.write(f"\n   {lang}:\n")
                f.write(f"      Characters: Min={stats['char_min']}, Max={stats['char_max']}, ")
                f.write(f"Mean={stats['char_mean']:.1f}, Median={stats['char_median']:.0f}, Std={stats['char_std']:.1f}\n")
                f.write(f"      Words: Min={stats['word_min']}, Max={stats['word_max']}, ")
                f.write(f"Mean={stats['word_mean']:.1f}, Median={stats['word_median']:.0f}\n")
            
            f.write("\n4. DATA QUALITY\n")
            f.write("-"*80 + "\n")
            for lang, quality in self.stats['data_quality'].items():
                f.write(f"\n   {lang}:\n")
                f.write(f"      Total samples: {quality['total_samples']:,}\n")
                f.write(f"      Missing values: {quality['missing_values']}\n")
                f.write(f"      Empty strings: {quality['empty_strings']}\n")
                f.write(f"      Duplicates: {quality['duplicates']}\n")
            
            f.write("\n5. VOCABULARY ANALYSIS\n")
            f.write("-"*80 + "\n")
            for lang, vocab in self.stats['vocabulary'].items():
                f.write(f"\n   {lang}:\n")
                f.write(f"      Unique words: {vocab['unique_words']:,}\n")
                f.write(f"      Total words: {vocab['total_words']:,}\n")
                f.write(f"      Vocabulary richness: {vocab['vocabulary_richness']:.4f}\n")
            
            f.write("\n" + "="*80 + "\n")
            f.write("END OF REPORT\n")
            f.write("="*80 + "\n")
        
        print(f"   ✓ Report saved: {report_path}")


class TextPreprocessor:
    """Preprocessing pipeline for transformer models"""
    
    def __init__(self):
        pass
    
    def preprocess_text(self, text, language='english'):
        """
        Apply minimal preprocessing for transformer models
        
        Args:
            text: Input text string
            language: Language of text (english/bangla/hindi)
        """
        if not isinstance(text, str):
            return ""
        
        # Remove URLs
        text = re.sub(r'http\S+|https\S+', '', text)
        
        # Remove extra whitespaces
        text = re.sub(r'\s+', ' ', text)
        
        # Strip leading/trailing spaces
        text = text.strip()
        
        # Unicode normalization (NFC form)
        text = unicodedata.normalize('NFC', text)
        
        # Language-specific handling
        if language == 'bangla':
            # Normalize Unicode combining characters for Bangla
            text = self._normalize_bangla(text)
        elif language == 'hindi':
            # Normalize Devanagari matras for Hindi
            text = self._normalize_hindi(text)
        
        return text
    
    def _normalize_bangla(self, text):
        """Normalize Bangla Unicode combining characters"""
        # Additional Bangla-specific normalization can be added here
        return text
    
    def _normalize_hindi(self, text):
        """Normalize Hindi Devanagari matras"""
        # Additional Hindi-specific normalization can be added here
        return text
    
    def preprocess_dataframe(self, df, language='english'):
        """Preprocess entire dataframe"""
        print(f"\nPreprocessing {language} text...")
        
        text_col = DATASET_CONFIG['text_column']
        
        # Apply preprocessing
        df['preprocessed_text'] = df[text_col].apply(
            lambda x: self.preprocess_text(x, language)
        )
        
        # Remove empty texts
        before_len = len(df)
        df = df[df['preprocessed_text'].str.len() > 0].copy()
        after_len = len(df)
        
        if before_len != after_len:
            print(f"   Removed {before_len - after_len} empty texts")
        
        print(f"   Preprocessed {len(df)} samples")
        
        return df


class LabelEncoder:
    """Encode sentiment labels to numeric values"""
    
    def __init__(self, label_mapping=LABEL_ENCODING):
        self.label_mapping = label_mapping
        self.reverse_mapping = {v: k for k, v in label_mapping.items()}
    
    def encode_labels(self, df):
        """Convert sentiment labels to numeric"""
        print("\nEncoding labels...")
        
        label_col = DATASET_CONFIG['label_column']
        
        # Convert to lowercase for matching
        df['label_text'] = df[label_col].astype(str).str.lower().str.strip()
        
        # Map labels (dataset uses 'Positive', 'Negative', 'Neutral')
        df['label_encoded'] = df['label_text'].map(self.label_mapping)
        
        # Check for unmapped labels
        unmapped = df[df['label_encoded'].isnull()]
        if len(unmapped) > 0:
            print(f"   Warning: {len(unmapped)} unmapped labels found")
            print(f"   Unique unmapped values: {unmapped['label_text'].unique()}")
            print("   Attempting to fix common variations...")
            
            # Try to fix common variations
            for idx in unmapped.index:
                label_text = df.at[idx, 'label_text']
                if 'pos' in label_text:
                    df.at[idx, 'label_encoded'] = 2
                elif 'neg' in label_text:
                    df.at[idx, 'label_encoded'] = 0
                elif 'neu' in label_text:
                    df.at[idx, 'label_encoded'] = 1
        
        # Remove remaining unmapped
        df = df.dropna(subset=['label_encoded']).copy()
        df['label_encoded'] = df['label_encoded'].astype(int)
        
        print(f"   Encoded {len(df)} labels")
        print(f"   Label distribution: {df['label_encoded'].value_counts().to_dict()}")
        
        return df


class DataSplitter:
    """Create stratified train/validation/test splits"""
    
    def __init__(self, test_size=0.2, val_size=0.15, random_state=42):
        self.test_size = test_size
        self.val_size = val_size  # 15% of remaining data after test split
        self.random_state = random_state
        
        # Create data directory
        os.makedirs(PATHS['data'], exist_ok=True)
        os.makedirs(f"{PATHS['preprocessing']}/data", exist_ok=True)
    
    def create_splits(self, df_english, df_bangla, df_hindi):
        """Create stratified train/val/test splits for all languages"""
        print("\n" + "="*60)
        print("CREATING TRAIN/VALIDATION/TEST SPLITS")
        print("="*60)
        
        splits = {}
        split_info = {}
        
        # Split each language
        for lang_name, df in [('english', df_english), 
                               ('bangla', df_bangla), 
                               ('hindi', df_hindi)]:
            print(f"\nSplitting {lang_name}...")
            
            X = df['preprocessed_text'].values
            y = df['label_encoded'].values
            
            # First split: train+val vs test
            X_temp, X_test, y_temp, y_test = train_test_split(
                X, y, 
                test_size=self.test_size,
                stratify=y,
                random_state=self.random_state
            )
            
            # Second split: train vs val
            X_train, X_val, y_train, y_val = train_test_split(
                X_temp, y_temp,
                test_size=self.val_size,
                stratify=y_temp,
                random_state=self.random_state
            )
            
            splits[f'train_{lang_name}'] = {'X': X_train, 'y': y_train}
            splits[f'val_{lang_name}'] = {'X': X_val, 'y': y_val}
            splits[f'test_{lang_name}'] = {'X': X_test, 'y': y_test}
            
            print(f"   Train: {len(X_train)} samples - {Counter(y_train)}")
            print(f"   Val:   {len(X_val)} samples - {Counter(y_val)}")
            print(f"   Test:  {len(X_test)} samples - {Counter(y_test)}")
            
            # Store split info
            split_info[lang_name] = {
                'train': {'count': int(len(X_train)), 'distribution': {int(k): int(v) for k, v in Counter(y_train).items()}},
                'val': {'count': int(len(X_val)), 'distribution': {int(k): int(v) for k, v in Counter(y_val).items()}},
                'test': {'count': int(len(X_test)), 'distribution': {int(k): int(v) for k, v in Counter(y_test).items()}}
            }
        
        # Create combined multilingual dataset
        print("\nCreating combined multilingual dataset...")
        
        # Combine all languages for multilingual training
        X_multi_train = np.concatenate([
            splits['train_english']['X'],
            splits['train_bangla']['X'],
            splits['train_hindi']['X']
        ])
        y_multi_train = np.concatenate([
            splits['train_english']['y'],
            splits['train_bangla']['y'],
            splits['train_hindi']['y']
        ])
        
        X_multi_val = np.concatenate([
            splits['val_english']['X'],
            splits['val_bangla']['X'],
            splits['val_hindi']['X']
        ])
        y_multi_val = np.concatenate([
            splits['val_english']['y'],
            splits['val_bangla']['y'],
            splits['val_hindi']['y']
        ])
        
        X_multi_test = np.concatenate([
            splits['test_english']['X'],
            splits['test_bangla']['X'],
            splits['test_hindi']['X']
        ])
        y_multi_test = np.concatenate([
            splits['test_english']['y'],
            splits['test_bangla']['y'],
            splits['test_hindi']['y']
        ])
        
        # Shuffle combined data
        train_indices = np.random.RandomState(self.random_state).permutation(len(X_multi_train))
        val_indices = np.random.RandomState(self.random_state).permutation(len(X_multi_val))
        test_indices = np.random.RandomState(self.random_state).permutation(len(X_multi_test))
        
        splits['train_multi'] = {
            'X': X_multi_train[train_indices], 
            'y': y_multi_train[train_indices]
        }
        splits['val_multi'] = {
            'X': X_multi_val[val_indices], 
            'y': y_multi_val[val_indices]
        }
        splits['test_multi'] = {
            'X': X_multi_test[test_indices], 
            'y': y_multi_test[test_indices]
        }
        
        print(f"   Train: {len(X_multi_train)} samples - {Counter(y_multi_train)}")
        print(f"   Val:   {len(X_multi_val)} samples - {Counter(y_multi_val)}")
        print(f"   Test:  {len(X_multi_test)} samples - {Counter(y_multi_test)}")
        
        split_info['multilingual'] = {
            'train': {'count': int(len(X_multi_train)), 'distribution': {int(k): int(v) for k, v in Counter(y_multi_train).items()}},
            'val': {'count': int(len(X_multi_val)), 'distribution': {int(k): int(v) for k, v in Counter(y_multi_val).items()}},
            'test': {'count': int(len(X_multi_test)), 'distribution': {int(k): int(v) for k, v in Counter(y_multi_test).items()}}
        }
        
        # Save splits
        self.save_splits(splits, split_info)
        
        # Save sample texts for verification
        self.save_sample_texts(splits)
        
        return splits
    
    def save_splits(self, splits, split_info):
        """Save splits to avoid regeneration"""
        print("\nSaving splits...")
        
        # Save pickle file for loading
        save_path = f"{PATHS['data']}/data_splits.pkl"
        with open(save_path, 'wb') as f:
            pickle.dump(splits, f)
        print(f"   ✓ Splits saved: {save_path}")
        
        # Save split information as JSON
        info_path = f"{PATHS['preprocessing']}/data/split_information.json"
        with open(info_path, 'w', encoding='utf-8') as f:
            json.dump(split_info, f, indent=4)
        print(f"   ✓ Split info saved: {info_path}")
    
    def save_sample_texts(self, splits):
        """Save sample texts for verification"""
        print("\nSaving sample texts for verification...")
        
        for split_name in ['train_english', 'train_bangla', 'train_hindi']:
            lang = split_name.split('_')[1]
            samples_path = f"{PATHS['preprocessing']}/data/samples_{lang}.txt"
            
            with open(samples_path, 'w', encoding='utf-8') as f:
                f.write(f"Sample texts from {lang.upper()} training set\n")
                f.write("="*80 + "\n\n")
                
                X = splits[split_name]['X']
                y = splits[split_name]['y']
                
                # Save 10 samples from each class
                for label in [0, 1, 2]:
                    label_name = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}[label]
                    f.write(f"\n{label_name} Samples:\n")
                    f.write("-"*80 + "\n")
                    
                    indices = np.where(y == label)[0][:10]
                    for i, idx in enumerate(indices, 1):
                        f.write(f"{i}. {X[idx][:200]}...\n\n")
            
            print(f"   ✓ Samples saved: {samples_path}")


def run_phase1():
    """Execute complete Phase 1 pipeline"""
    print("\n" + "="*70)
    print(" "*15 + "PHASE 1: DATA PREPROCESSING")
    print("="*70)
    
    # Task 1.1: Load Dataset
    print("\n[TASK 1.1] Loading Dataset")
    loader = DataLoader()
    df = loader.load_data()
    
    if df is None:
        print("Failed to load dataset. Exiting...")
        return None
    
    df_english, df_bangla, df_hindi = loader.filter_languages(df)
    
    # Task 1.2: Exploratory Data Analysis
    print("\n[TASK 1.2] Exploratory Data Analysis")
    eda = EDA(df_english, df_bangla, df_hindi)
    eda.analyze_all()
    
    # Task 1.3: Preprocessing Pipeline
    print("\n[TASK 1.3] Text Preprocessing")
    preprocessor = TextPreprocessor()
    
    df_english = preprocessor.preprocess_dataframe(df_english, 'english')
    df_bangla = preprocessor.preprocess_dataframe(df_bangla, 'bangla')
    df_hindi = preprocessor.preprocess_dataframe(df_hindi, 'hindi')
    
    # Task 1.4: Label Encoding
    print("\n[TASK 1.4] Label Encoding")
    encoder = LabelEncoder()
    
    df_english = encoder.encode_labels(df_english)
    df_bangla = encoder.encode_labels(df_bangla)
    df_hindi = encoder.encode_labels(df_hindi)
    
    # Task 1.5: Train/Test Split
    print("\n[TASK 1.5] Creating Train/Test Splits")
    splitter = DataSplitter()
    splits = splitter.create_splits(df_english, df_bangla, df_hindi)
    
    print("\n" + "="*70)
    print("PHASE 1 COMPLETED SUCCESSFULLY!")
    print("="*70)
    
    return splits


if __name__ == "__main__":
    # Create necessary directories
    for path in PATHS.values():
        os.makedirs(path, exist_ok=True)
    
    # Run Phase 1
    splits = run_phase1()
