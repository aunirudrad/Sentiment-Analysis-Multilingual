"""
COMPLETE MULTILINGUAL SENTIMENT ANALYSIS FOR GOOGLE COLAB
==========================================================

This script contains all 5 phases in a single file.
Copy this entire file into Google Colab cells as described below.

INSTRUCTIONS:
1. Enable T4 GPU: Runtime → Change runtime type → T4 GPU
2. Create multiple code cells and copy each section
3. Run cells sequentially

ESTIMATED TIME: 6-8 hours on T4 GPU
"""

# =============================================================================
# CELL 1: GPU VERIFICATION
# =============================================================================
import torch
import sys

print("="*70)
print(" "*20 + "ENVIRONMENT CHECK")
print("="*70)
print(f"\n✓ Python: {sys.version.split()[0]}")
print(f"✓ PyTorch: {torch.__version__}")
print(f"✓ CUDA Available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
    print(f"✓ GPU Memory: {torch.cuda.get_device_properties(0).total_memory/1e9:.2f} GB")
print("="*70)


# =============================================================================
# CELL 2: INSTALL PACKAGES
# =============================================================================
!pip install -q transformers>=4.35.0 datasets>=2.14.6 accelerate>=0.24.0 sentencepiece>=0.1.99
print("✓ Packages installed!")


# =============================================================================
# CELL 3: IMPORTS AND CONFIGURATION
# =============================================================================
# Core libraries
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup)
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix

# Data & Visualization
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re, unicodedata, json, time, warnings
from collections import Counter
from tqdm.auto import tqdm

warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("Set2")

# GPU OPTIMIZED CONFIGURATION
MODEL_CONFIG = {
    'max_length': 128,
    'batch_size': 32,  # T4 GPU optimized
    'learning_rate': 2e-5,
    'num_epochs': 10,
    'warmup_steps': 500,
    'weight_decay': 0.01,
    'num_labels': 3,
    'early_stopping_patience': 3,
}

MODELS = {
    'english_mono': 'distilbert-base-uncased',
    'bangla_mono': 'csebuetnlp/banglabert',
    'hindi_mono': 'ai4bharat/indic-bert',
    'multilingual_mbert': 'bert-base-multilingual-cased',
    'multilingual_xlmr': 'xlm-roberta-base',
}

LABEL_ENCODING = {'negative': 0, 'neutral': 1, 'positive': 2}
LABEL_DECODING = {0: 'negative', 1: 'neutral', 2: 'positive'}
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print(f"✓ Configuration loaded | Device: {device}")


# =============================================================================
# CELL 4: HELPER FUNCTIONS
# =============================================================================
def is_english(text):
    return isinstance(text, str) and all(ord(c) < 128 or c.isspace() for c in text[:100])

def is_bangla(text):
    if not isinstance(text, str): return False
    return sum(1 for c in text if '\u0980' <= c <= '\u09FF') > len(text) * 0.3

def is_hindi(text):
    if not isinstance(text, str): return False
    return sum(1 for c in text if '\u0900' <= c <= '\u097F') > len(text) * 0.3

def preprocess_text(text):
    if not isinstance(text, str): return ""
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return unicodedata.normalize('NFC', text)

def encode_label(label_text):
    label_lower = str(label_text).lower().strip()
    return LABEL_ENCODING.get(label_lower, 1)

print("✓ Helper functions defined")


# =============================================================================
# CELL 5: PHASE 1 - LOAD AND FILTER DATA
# =============================================================================
print("\n" + "="*70)
print(" "*20 + "PHASE 1: DATA PREPROCESSING")
print("="*70)

# Load dataset
print("\n[1/5] Loading dataset from Hugging Face...")
dataset = load_dataset('dhruv0808/indic_sentiment_analyzer', split='train')
df = pd.DataFrame(dataset)

# Filter languages
text_col, label_col = 'Sentence', 'Label'
df_english = df[df[text_col].apply(is_english)].copy()
df_bangla = df[df[text_col].apply(is_bangla)].copy()
df_hindi = df[df[text_col].apply(is_hindi)].copy()

print(f"✓ English: {len(df_english):,} samples")
print(f"✓ Bangla: {len(df_bangla):,} samples")  
print(f"✓ Hindi: {len(df_hindi):,} samples")


# =============================================================================
# CELL 6: PHASE 1 - EDA AND VISUALIZATION
# =============================================================================
print("\n[2/5] Creating EDA visualizations...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Sample counts
ax = axes[0, 0]
langs = ['English', 'Bangla', 'Hindi']
counts = [len(df_english), len(df_bangla), len(df_hindi)]
ax.bar(langs, counts, color=['#3498db', '#e74c3c', '#2ecc71'], alpha=0.8)
ax.set_title('Samples per Language', fontsize=14, fontweight='bold')
ax.set_ylabel('Count')
for i, v in enumerate(counts):
    ax.text(i, v+100, f'{v:,}', ha='center', fontweight='bold')

# Sentiment distributions
for idx, (name, data) in enumerate([('English', df_english), ('Bangla', df_bangla), ('Hindi', df_hindi)]):
    ax = axes[0, 1] if idx == 0 else (axes[1, 0] if idx == 1 else axes[1, 1])
    dist = data[label_col].value_counts()
    ax.pie(dist.values, labels=dist.index, autopct='%1.1f%%', startangle=90,
           colors=['#e74c3c', '#95a5a6', '#2ecc71'])
    ax.set_title(f'{name} Sentiment Distribution', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('eda_overview.png', dpi=300, bbox_inches='tight')
print("✓ EDA visualizations saved")
plt.show()


# =============================================================================
# CELL 7: PHASE 1 - PREPROCESSING
# =============================================================================
print("\n[3/5] Preprocessing text...")

for df_lang in [df_english, df_bangla, df_hindi]:
    df_lang['preprocessed_text'] = df_lang[text_col].apply(preprocess_text)
    df_lang['label_encoded'] = df_lang[label_col].apply(encode_label)
    df_lang.dropna(subset=['preprocessed_text', 'label_encoded'], inplace=True)

print(f"✓ Preprocessed English: {len(df_english)} samples")
print(f"✓ Preprocessed Bangla: {len(df_bangla)} samples")
print(f"✓ Preprocessed Hindi: {len(df_hindi)} samples")


# =============================================================================
# CELL 8: PHASE 1 - CREATE SPLITS
# =============================================================================
print("\n[4/5] Creating train/validation/test splits...")

splits = {}
for lang_name, df_lang in [('english', df_english), ('bangla', df_bangla), ('hindi', df_hindi)]:
    X, y = df_lang['preprocessed_text'].values, df_lang['label_encoded'].values
    
    # Train+Val vs Test
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    # Train vs Val
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.15, stratify=y_temp, random_state=42)
    
    splits[f'train_{lang_name}'] = {'X': X_train, 'y': y_train}
    splits[f'val_{lang_name}'] = {'X': X_val, 'y': y_val}
    splits[f'test_{lang_name}'] = {'X': X_test, 'y': y_test}
    
    print(f"✓ {lang_name.capitalize()}: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")

# Multilingual combined
X_multi_train = np.concatenate([splits['train_english']['X'], splits['train_bangla']['X'], splits['train_hindi']['X']])
y_multi_train = np.concatenate([splits['train_english']['y'], splits['train_bangla']['y'], splits['train_hindi']['y']])
X_multi_val = np.concatenate([splits['val_english']['X'], splits['val_bangla']['X'], splits['val_hindi']['X']])
y_multi_val = np.concatenate([splits['val_english']['y'], splits['val_bangla']['y'], splits['val_hindi']['y']])
X_multi_test = np.concatenate([splits['test_english']['X'], splits['test_bangla']['X'], splits['test_hindi']['X']])
y_multi_test = np.concatenate([splits['test_english']['y'], splits['test_bangla']['y'], splits['test_hindi']['y']])

# Shuffle
idx_train = np.random.RandomState(42).permutation(len(X_multi_train))
idx_val = np.random.RandomState(42).permutation(len(X_multi_val))
idx_test = np.random.RandomState(42).permutation(len(X_multi_test))

splits['train_multi'] = {'X': X_multi_train[idx_train], 'y': y_multi_train[idx_train]}
splits['val_multi'] = {'X': X_multi_val[idx_val], 'y': y_multi_val[idx_val]}
splits['test_multi'] = {'X': X_multi_test[idx_test], 'y': y_multi_test[idx_test]}

print(f"✓ Multilingual: Train={len(X_multi_train)}, Val={len(X_multi_val)}, Test={len(X_multi_test)}")
print("\n✅ PHASE 1 COMPLETE!")


# =============================================================================
# CELL 9: DATASET CLASS
# =============================================================================
class SentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        encoding = self.tokenizer(
            str(self.texts[idx]),
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(int(self.labels[idx]), dtype=torch.long)
        }

print("✓ Dataset class defined")


# =============================================================================
# CELL 10: TRAINING FUNCTION
# =============================================================================
def train_model(model_name, language, train_data, val_data, test_data, epochs=10):
    """Train and evaluate a model with comprehensive outputs"""
    print(f"\n{'='*70}")
    print(f" TRAINING: {language.upper()} | Model: {model_name}")
    print(f"{'='*70}")
    
    # Initialize
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3).to(device)
    
    # Datasets
    train_dataset = SentimentDataset(train_data['X'], train_data['y'], tokenizer)
    val_dataset = SentimentDataset(val_data['X'], val_data['y'], tokenizer)
    test_dataset = SentimentDataset(test_data['X'], test_data['y'], tokenizer)
    
    train_loader = DataLoader(train_dataset, batch_size=MODEL_CONFIG['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=MODEL_CONFIG['batch_size'])
    test_loader = DataLoader(test_dataset, batch_size=MODEL_CONFIG['batch_size'])
    
    # Optimizer
    optimizer = AdamW(model.parameters(), lr=MODEL_CONFIG['learning_rate'], weight_decay=MODEL_CONFIG['weight_decay'])
    scheduler = get_linear_schedule_with_warmup(optimizer, MODEL_CONFIG['warmup_steps'], len(train_loader)*epochs)
    
    # Training loop
    best_f1, patience_counter = 0, 0
    history = {'train_loss': [], 'val_loss': [], 'val_f1': []}
    
    for epoch in range(epochs):
        # Train
        model.train()
        train_loss = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]"):
            optimizer.zero_grad()
            outputs = model(input_ids=batch['input_ids'].to(device),
                          attention_mask=batch['attention_mask'].to(device),
                          labels=batch['labels'].to(device))
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            train_loss += loss.item()
        
        # Validate
        model.eval()
        val_loss, preds, labels = 0, [], []
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]"):
                outputs = model(input_ids=batch['input_ids'].to(device),
                              attention_mask=batch['attention_mask'].to(device),
                              labels=batch['labels'].to(device))
                val_loss += outputs.loss.item()
                preds.extend(torch.argmax(outputs.logits, dim=1).cpu().numpy())
                labels.extend(batch['labels'].cpu().numpy())
        
        # Metrics
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        val_f1 = precision_recall_fscore_support(labels, preds, average='weighted', zero_division=0)[2]
        
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['val_f1'].append(val_f1)
        
        print(f"  Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val F1: {val_f1:.4f}")
        
        # Early stopping
        if val_f1 > best_f1:
            best_f1, patience_counter = val_f1, 0
            torch.save(model.state_dict(), f'best_{language}.pt')
            print(f"  ✓ Best model saved (F1: {val_f1:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= MODEL_CONFIG['early_stopping_patience']:
                print(f"  Early stopping at epoch {epoch+1}")
                break
    
    # Load best model and evaluate
    model.load_state_dict(torch.load(f'best_{language}.pt'))
    model.eval()
    
    test_preds, test_labels = [], []
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Testing"):
            outputs = model(input_ids=batch['input_ids'].to(device),
                          attention_mask=batch['attention_mask'].to(device))
            test_preds.extend(torch.argmax(outputs.logits, dim=1).cpu().numpy())
            test_labels.extend(batch['labels'].cpu().numpy())
    
    # Final metrics
    accuracy = accuracy_score(test_labels, test_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(test_labels, test_preds, average='weighted', zero_division=0)
    cm = confusion_matrix(test_labels, test_preds)
    
    print(f"\n{'='*70}")
    print(f" TEST RESULTS: {language.upper()}")
    print(f"{'='*70}")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print(f"{'='*70}\n")
    
    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Training curves
    ax = axes[0]
    ax.plot(history['train_loss'], 'b-o', label='Train Loss')
    ax.plot(history['val_loss'], 'r-s', label='Val Loss')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title(f'{language.capitalize()} - Training History')
    ax.legend()
    ax.grid(alpha=0.3)
    
    # Confusion matrix
    ax = axes[1]
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Neg', 'Neu', 'Pos'],
                yticklabels=['Neg', 'Neu', 'Pos'])
    ax.set_title(f'{language.capitalize()} - Confusion Matrix')
    ax.set_ylabel('True')
    ax.set_xlabel('Predicted')
    
    plt.tight_layout()
    plt.savefig(f'{language}_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return {'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1': f1, 
            'confusion_matrix': cm, 'history': history}

print("✓ Training function defined")


# =============================================================================
# CELL 11: PHASE 2 - TRAIN MONOLINGUAL MODELS
# =============================================================================
print("\n" + "="*70)
print(" "*15 + "PHASE 2: MONOLINGUAL TRAINING")
print("="*70)

mono_results = {}

# English
print("\n[1/3] Training English Model...")
mono_results['english'] = train_model(
    MODELS['english_mono'], 'english',
    splits['train_english'], splits['val_english'], splits['test_english'],
    epochs=MODEL_CONFIG['num_epochs']
)

# Bangla
print("\n[2/3] Training Bangla Model...")
mono_results['bangla'] = train_model(
    MODELS['bangla_mono'], 'bangla',
    splits['train_bangla'], splits['val_bangla'], splits['test_bangla'],
    epochs=MODEL_CONFIG['num_epochs']
)

# Hindi
print("\n[3/3] Training Hindi Model...")
mono_results['hindi'] = train_model(
    MODELS['hindi_mono'], 'hindi',
    splits['train_hindi'], splits['val_hindi'], splits['test_hindi'],
    epochs=MODEL_CONFIG['num_epochs']
)

print("\n✅ PHASE 2 COMPLETE!")


# =============================================================================
# CELL 12: PHASE 3 - MULTILINGUAL MODELS
# =============================================================================
print("\n" + "="*70)
print(" "*12 + "PHASE 3: MULTILINGUAL TRAINING")
print("="*70)

multi_results = {}

# mBERT
print("\n[1/2] Training mBERT (Multilingual)...")
multi_results['mbert'] = {}
for lang in ['english', 'bangla', 'hindi']:
    print(f"\n  Evaluating mBERT on {lang.capitalize()}...")
    result = train_model(
        MODELS['multilingual_mbert'], f'mbert_{lang}',
        splits['train_multi'], splits['val_multi'], splits[f'test_{lang}'],
        epochs=MODEL_CONFIG['num_epochs']
    )
    multi_results['mbert'][lang] = result

# XLM-R
print("\n[2/2] Training XLM-R (Multilingual)...")
multi_results['xlmr'] = {}
for lang in ['english', 'bangla', 'hindi']:
    print(f"\n  Evaluating XLM-R on {lang.capitalize()}...")
    result = train_model(
        MODELS['multilingual_xlmr'], f'xlmr_{lang}',
        splits['train_multi'], splits['val_multi'], splits[f'test_{lang}'],
        epochs=MODEL_CONFIG['num_epochs']
    )
    multi_results['xlmr'][lang] = result

print("\n✅ PHASE 3 COMPLETE!")


# =============================================================================
# CELL 13: PHASE 4 - ZERO-SHOT LEARNING
# =============================================================================
print("\n" + "="*70)
print(" "*15 + "PHASE 4: ZERO-SHOT LEARNING")
print("="*70)

zeroshot_results = {}

# Train on English only
print("\n[1/1] Training Zero-Shot Model (English-only)...")
zs_model_name = MODELS['multilingual_xlmr']

# Train on English
print("\n  Training on English...")
result_en = train_model(
    zs_model_name, 'zeroshot_english',
    splits['train_english'], splits['val_english'], splits['test_english'],
    epochs=MODEL_CONFIG['num_epochs']
)
zeroshot_results['english'] = result_en

# Load best English model for zero-shot evaluation
tokenizer = AutoTokenizer.from_pretrained(zs_model_name)
model = AutoModelForSequenceClassification.from_pretrained(zs_model_name, num_labels=3).to(device)
model.load_state_dict(torch.load('best_zeroshot_english.pt'))
model.eval()

# Zero-shot on Bangla and Hindi
for lang in ['bangla', 'hindi']:
    print(f"\n  Zero-shot evaluation on {lang.capitalize()}...")
    test_dataset = SentimentDataset(splits[f'test_{lang}']['X'], splits[f'test_{lang}']['y'], tokenizer)
    test_loader = DataLoader(test_dataset, batch_size=MODEL_CONFIG['batch_size'])
    
    preds, labels = [], []
    with torch.no_grad():
        for batch in tqdm(test_loader, desc=f"Zero-shot {lang}"):
            outputs = model(input_ids=batch['input_ids'].to(device),
                          attention_mask=batch['attention_mask'].to(device))
            preds.extend(torch.argmax(outputs.logits, dim=1).cpu().numpy())
            labels.extend(batch['labels'].cpu().numpy())
    
    accuracy = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='weighted', zero_division=0)
    cm = confusion_matrix(labels, preds)
    
    zeroshot_results[lang] = {
        'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1': f1,
        'confusion_matrix': cm
    }
    
    print(f"    Accuracy: {accuracy:.4f} | F1: {f1:.4f}")

print("\n✅ PHASE 4 COMPLETE!")


# =============================================================================
# CELL 14: PHASE 5 - COMPREHENSIVE COMPARISON
# =============================================================================
print("\n" + "="*70)
print(" "*10 + "PHASE 5: COMPREHENSIVE COMPARISON")
print("="*70)

# Compile all results
comparison_data = []

for lang in ['english', 'bangla', 'hindi']:
    # Monolingual
    comparison_data.append({
        'Approach': 'Monolingual',
        'Language': lang.capitalize(),
        'F1-Score': mono_results[lang]['f1'],
        'Accuracy': mono_results[lang]['accuracy'],
    })
    
    # Multilingual (mBERT)
    comparison_data.append({
        'Approach': 'Multilingual (mBERT)',
        'Language': lang.capitalize(),
        'F1-Score': multi_results['mbert'][lang]['f1'],
        'Accuracy': multi_results['mbert'][lang]['accuracy'],
    })
    
    # Multilingual (XLM-R)
    comparison_data.append({
        'Approach': 'Multilingual (XLM-R)',
        'Language': lang.capitalize(),
        'F1-Score': multi_results['xlmr'][lang]['f1'],
        'Accuracy': multi_results['xlmr'][lang]['accuracy'],
    })
    
    # Zero-shot
    comparison_data.append({
        'Approach': 'Zero-Shot',
        'Language': lang.capitalize(),
        'F1-Score': zeroshot_results[lang]['f1'],
        'Accuracy': zeroshot_results[lang]['accuracy'],
    })

df_comparison = pd.DataFrame(comparison_data)

# Visualization
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# F1-Score comparison
ax = axes[0]
df_pivot = df_comparison.pivot(index='Language', columns='Approach', values='F1-Score')
df_pivot.plot(kind='bar', ax=ax, width=0.8, alpha=0.8)
ax.set_title('F1-Score Comparison Across Approaches', fontsize=14, fontweight='bold')
ax.set_ylabel('F1-Score')
ax.set_xlabel('Language')
ax.legend(title='Approach', bbox_to_anchor=(1.05, 1), loc='upper left')
ax.grid(axis='y', alpha=0.3)
plt.setp(ax.xaxis.get_majorticklabels(), rotation=0)

# Heatmap
ax = axes[1]
heatmap_data = df_comparison.pivot(index='Approach', columns='Language', values='F1-Score')
sns.heatmap(heatmap_data, annot=True, fmt='.4f', cmap='RdYlGn', ax=ax, 
            vmin=0.5, vmax=0.9, cbar_kws={'label': 'F1-Score'})
ax.set_title('Performance Heatmap (F1-Score)', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('final_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# Display table
print("\n" + "="*70)
print(" "*20 + "FINAL RESULTS TABLE")
print("="*70)
print(df_comparison.to_string(index=False))

# Save to CSV
df_comparison.to_csv('master_results.csv', index=False)
print("\n✓ Results saved to 'master_results.csv'")

print("\n✅ PHASE 5 COMPLETE!")
print("\n" + "="*70)
print(" "*15 + "ALL PHASES COMPLETED SUCCESSFULLY!")
print("="*70)
print("\nResults Summary:")
print(f"  - Monolingual models: 3 trained")
print(f"  - Multilingual models: 2 trained (6 evaluations)")
print(f"  - Zero-shot evaluations: 3 completed")
print(f"  - Total experiments: 12")
print(f"\nVisualizations saved:")
print(f"  - eda_overview.png")
print(f"  - english_results.png, bangla_results.png, hindi_results.png")
print(f"  - mbert_*_results.png, xlmr_*_results.png")
print(f"  - final_comparison.png")
print(f"\nData file:")
print(f"  - master_results.csv")
print("="*70)
