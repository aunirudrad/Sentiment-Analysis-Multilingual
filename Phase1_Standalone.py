"""
Phase 1: Data Preprocessing
Loads dataset, filters by language, creates train/val/test splits
Saves everything to SHARED_PATH for next phases
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import unicodedata
import json
import pickle
import os
import sys
from datasets import load_dataset
from sklearn.model_selection import train_test_split

# ============ CONFIGURATION ============
# UPDATE THIS PATH to your Google Drive folder
SHARED_PATH = '/content/drive/MyDrive/MUF_Results'

# Dataset configuration
DATASET_NAME = 'dhruv0808/indic_sentiment_analyzer'
TEXT_COLUMN = 'Sentence'
LABEL_COLUMN = 'Label'

# Split ratios
TEST_SIZE = 0.2      # 20% for testing
VAL_SIZE = 0.15      # 15% of remaining for validation (12% of total)
RANDOM_SEED = 42

# Label mapping
LABEL_ENCODING = {'negative': 0, 'neutral': 1, 'positive': 2}

# Create output directory
try:
    os.makedirs(f'{SHARED_PATH}/phase1', exist_ok=True)
    print(f"Output directory: {SHARED_PATH}/phase1")
except Exception as e:
    print(f"ERROR: Could not create directory {SHARED_PATH}/phase1")
    print(f"Make sure Google Drive is mounted and path is correct")
    sys.exit(1)

# ============ HELPER FUNCTIONS ============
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
    return LABEL_ENCODING.get(str(label_text).lower().strip(), 1)

# ============ LOAD DATA ============
print("="*70)
print("PHASE 1: DATA PREPROCESSING")
print("="*70)
print(f"\n[1/6] Loading dataset: {DATASET_NAME}")

try:
    dataset = load_dataset(DATASET_NAME, split='train')
    df = pd.DataFrame(dataset)
    print(f"Total samples loaded: {len(df):,}")
    
    # Verify required columns exist
    if TEXT_COLUMN not in df.columns or LABEL_COLUMN not in df.columns:
        print(f"ERROR: Required columns not found in dataset")
        print(f"Expected: {TEXT_COLUMN}, {LABEL_COLUMN}")
        print(f"Found: {list(df.columns)}")
        sys.exit(1)
        
except Exception as e:
    print(f"ERROR loading dataset: {e}")
    sys.exit(1)

# ============ FILTER BY LANGUAGE ============
print(f"\n[2/6] Filtering by language...")
df_english = df[df[TEXT_COLUMN].apply(is_english)].copy()
df_bangla = df[df[TEXT_COLUMN].apply(is_bangla)].copy()
df_hindi = df[df[TEXT_COLUMN].apply(is_hindi)].copy()

print(f"English: {len(df_english):,}")
print(f"Bangla: {len(df_bangla):,}")
print(f"Hindi: {len(df_hindi):,}")

if len(df_english) == 0 or len(df_bangla) == 0 or len(df_hindi) == 0:
    print("ERROR: One or more languages have 0 samples")
    sys.exit(1)

# ============ PREPROCESS ============
print(f"\n[3/6] Preprocessing text...")
for df_lang in [df_english, df_bangla, df_hindi]:
    df_lang['preprocessed_text'] = df_lang[TEXT_COLUMN].apply(preprocess_text)
    df_lang['label_encoded'] = df_lang[LABEL_COLUMN].apply(encode_label)
    df_lang.dropna(subset=['preprocessed_text', 'label_encoded'], inplace=True)

print(f"After preprocessing:")
print(f"  English: {len(df_english):,}")
print(f"  Bangla: {len(df_bangla):,}")
print(f"  Hindi: {len(df_hindi):,}")

# ============ CREATE SPLITS ============
print(f"\n[4/6] Creating train/val/test splits...")
print(f"Split ratios: Train={1-TEST_SIZE-VAL_SIZE*(1-TEST_SIZE):.0%}, Val={VAL_SIZE*(1-TEST_SIZE):.0%}, Test={TEST_SIZE:.0%}")

splits = {}
for lang_name, df_lang in [('english', df_english), ('bangla', df_bangla), ('hindi', df_hindi)]:
    X, y = df_lang['preprocessed_text'].values, df_lang['label_encoded'].values
    
    # First split: train+val vs test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_SEED
    )
    
    # Second split: train vs val
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=VAL_SIZE, stratify=y_temp, random_state=RANDOM_SEED
    )
    
    splits[f'train_{lang_name}'] = {'X': X_train, 'y': y_train}
    splits[f'val_{lang_name}'] = {'X': X_val, 'y': y_val}
    splits[f'test_{lang_name}'] = {'X': X_test, 'y': y_test}
    
    print(f"  {lang_name.capitalize():8s}: Train={len(X_train):5,}, Val={len(X_val):4,}, Test={len(X_test):4,}")

# ============ MULTILINGUAL COMBINED SPLITS ============
print(f"\n[5/6] Creating multilingual combined splits...")
X_multi_train = np.concatenate([splits['train_english']['X'], splits['train_bangla']['X'], splits['train_hindi']['X']])
y_multi_train = np.concatenate([splits['train_english']['y'], splits['train_bangla']['y'], splits['train_hindi']['y']])
X_multi_val = np.concatenate([splits['val_english']['X'], splits['val_bangla']['X'], splits['val_hindi']['X']])
y_multi_val = np.concatenate([splits['val_english']['y'], splits['val_bangla']['y'], splits['val_hindi']['y']])
X_multi_test = np.concatenate([splits['test_english']['X'], splits['test_bangla']['X'], splits['test_hindi']['X']])
y_multi_test = np.concatenate([splits['test_english']['y'], splits['test_bangla']['y'], splits['test_hindi']['y']])

idx_train = np.random.RandomState(RANDOM_SEED).permutation(len(X_multi_train))
idx_val = np.random.RandomState(RANDOM_SEED).permutation(len(X_multi_val))
idx_test = np.random.RandomState(RANDOM_SEED).permutation(len(X_multi_test))

splits['train_multi'] = {'X': X_multi_train[idx_train], 'y': y_multi_train[idx_train]}
splits['val_multi'] = {'X': X_multi_val[idx_val], 'y': y_multi_val[idx_val]}
splits['test_multi'] = {'X': X_multi_test[idx_test], 'y': y_multi_test[idx_test]}

print(f"  Combined: Train={len(X_multi_train):5,}, Val={len(X_multi_val):4,}, Test={len(X_multi_test):4,}")

# ============ SAVE SPLITS ============
print(f"\n[6/6] Saving splits to disk...")
try:
    for split_name, split_data in splits.items():
        save_path = f'{SHARED_PATH}/phase1/{split_name}.pkl'
        with open(save_path, 'wb') as f:
            pickle.dump(split_data, f)
        print(f"  Saved: {split_name}.pkl")
    
    # Save configuration for next phases
    config = {
        'label_encoding': LABEL_ENCODING,
        'dataset_name': DATASET_NAME,
        'text_column': TEXT_COLUMN,
        'label_column': LABEL_COLUMN,
        'test_size': TEST_SIZE,
        'val_size': VAL_SIZE,
        'random_seed': RANDOM_SEED,
        'splits': {k: {'size': len(v['X'])} for k, v in splits.items()}
    }
    with open(f'{SHARED_PATH}/phase1/config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"\nPhase 1 complete!")
    print(f"Splits saved to: {SHARED_PATH}/phase1/")
    print(f"Total splits created: {len(splits)}")
    
except Exception as e:
    print(f"ERROR saving splits: {e}")
    sys.exit(1)
