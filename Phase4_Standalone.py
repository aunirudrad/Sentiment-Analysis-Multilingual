"""
Phase 4: Zero-Shot Learning
Trains on English only, evaluates on Bangla and Hindi
Loads splits from Phase 1, saves results to SHARED_PATH
"""

import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import pickle
import json
import os
import sys
from tqdm.auto import tqdm

# ============ CONFIGURATION ============
# UPDATE THIS PATH to match Phase 1
SHARED_PATH = '/content/drive/MyDrive/MUF_Results'

# Training configuration
CONFIG = {
    'max_length': 128,
    'batch_size': 32,
    'learning_rate': 2e-5,
    'num_epochs': 10,
    'warmup_steps': 500,
    'weight_decay': 0.01,
    'early_stopping_patience': 3,
}

# Zero-shot model (must be multilingual)
MODEL_NAME = 'xlm-roberta-base'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("="*70)
print("PHASE 4: ZERO-SHOT LEARNING")
print("="*70)
print(f"Device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"Strategy: Train on English, evaluate on Bangla & Hindi")

# Create output directory
try:
    os.makedirs(f'{SHARED_PATH}/phase4', exist_ok=True)
except Exception as e:
    print(f"ERROR: Could not create directory {SHARED_PATH}/phase4")
    sys.exit(1)

# ============ LOAD SPLITS ============
print(f"\n[1/4] Loading splits from Phase 1...")

# Check if Phase 1 completed
if not os.path.exists(f'{SHARED_PATH}/phase1/config.json'):
    print(f"ERROR: Phase 1 outputs not found at {SHARED_PATH}/phase1/")
    print(f"Please run Phase 1 first")
    sys.exit(1)

splits = {}
required_splits = ['train_english', 'val_english', 'test_english', 'test_bangla', 'test_hindi']

try:
    for split_name in required_splits:
        split_path = f'{SHARED_PATH}/phase1/{split_name}.pkl'
        if not os.path.exists(split_path):
            print(f"ERROR: Missing split file: {split_name}.pkl")
            sys.exit(1)
        with open(split_path, 'rb') as f:
            splits[split_name] = pickle.load(f)
        print(f"  Loaded: {split_name} ({len(splits[split_name]['X'])} samples)")
    
    print(f"All splits loaded successfully!")
    
except Exception as e:
    print(f"ERROR loading splits: {e}")
    sys.exit(1)

# ============ DATASET CLASS ============
class SentimentDataset(Dataset):
    """PyTorch Dataset for sentiment analysis"""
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

# ============ TRAIN ON ENGLISH ============
print(f"\n[2/4] Training on English only")
print(f"Model: {MODEL_NAME}")
print(f"Train samples: {len(splits['train_english']['X']):,}")
print(f"Val samples: {len(splits['val_english']['X']):,}")

try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3).to(device)
except Exception as e:
    print(f"ERROR loading model: {e}")
    sys.exit(1)

train_dataset = SentimentDataset(splits['train_english']['X'], splits['train_english']['y'], tokenizer)
val_dataset = SentimentDataset(splits['val_english']['X'], splits['val_english']['y'], tokenizer)

train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'])

optimizer = AdamW(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=CONFIG['weight_decay'])
scheduler = get_linear_schedule_with_warmup(optimizer, CONFIG['warmup_steps'], len(train_loader)*CONFIG['num_epochs'])

best_f1 = 0
patience_counter = 0

for epoch in range(CONFIG['num_epochs']):
    # Train
    model.train()
    train_loss = 0
    for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{CONFIG['num_epochs']}"):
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
        for batch in val_loader:
            outputs = model(input_ids=batch['input_ids'].to(device),
                          attention_mask=batch['attention_mask'].to(device),
                          labels=batch['labels'].to(device))
            val_loss += outputs.loss.item()
            preds.extend(torch.argmax(outputs.logits, dim=1).cpu().numpy())
            labels.extend(batch['labels'].cpu().numpy())
    
    avg_train_loss = train_loss / len(train_loader)
    avg_val_loss = val_loss / len(val_loader)
    val_f1 = precision_recall_fscore_support(labels, preds, average='weighted', zero_division=0)[2]
    
    print(f"  Epoch {epoch+1}: Train Loss={avg_train_loss:.4f}, Val Loss={avg_val_loss:.4f}, Val F1={val_f1:.4f}")
    
    if val_f1 > best_f1:
        best_f1 = val_f1
        patience_counter = 0
        try:
            model.save_pretrained(f'{SHARED_PATH}/phase4/zeroshot_model')
            tokenizer.save_pretrained(f'{SHARED_PATH}/phase4/zeroshot_model')
        except Exception as e:
            print(f"  Warning: Could not save model: {e}")
    else:
        patience_counter += 1
        if patience_counter >= CONFIG['early_stopping_patience']:
            print(f"  Early stopping at epoch {epoch+1}")
            break

# ============ TEST ON ALL LANGUAGES ============
print(f"\n[3/4] Zero-shot evaluation on all languages...")
try:
    model = AutoModelForSequenceClassification.from_pretrained(f'{SHARED_PATH}/phase4/zeroshot_model').to(device)
except:
    print(f"  Warning: Could not load best model, using current model")

model.eval()
results = {}

for lang in ['english', 'bangla', 'hindi']:
    print(f"\n  Testing on {lang.capitalize()}...")
    test_data = splits[f'test_{lang}']
    test_dataset = SentimentDataset(test_data['X'], test_data['y'], tokenizer)
    test_loader = DataLoader(test_dataset, batch_size=CONFIG['batch_size'])
    
    test_preds, test_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            outputs = model(input_ids=batch['input_ids'].to(device),
                          attention_mask=batch['attention_mask'].to(device))
            test_preds.extend(torch.argmax(outputs.logits, dim=1).cpu().numpy())
            test_labels.extend(batch['labels'].cpu().numpy())
    
    accuracy = accuracy_score(test_labels, test_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(test_labels, test_preds, average='weighted', zero_division=0)
    cm = confusion_matrix(test_labels, test_preds)
    
    results[lang] = {
        'accuracy': float(accuracy), 
        'precision': float(precision),
        'recall': float(recall), 
        'f1': float(f1),
        'confusion_matrix': cm.tolist(),
        'is_zero_shot': lang != 'english'
    }
    
    zero_shot_label = " (zero-shot)" if lang != 'english' else " (trained)"
    print(f"    {lang.capitalize():8s}{zero_shot_label}: F1={f1:.4f}, Acc={accuracy:.4f}")

# ============ SAVE RESULTS ============
print(f"\n[4/4] Saving results...")
try:
    results['model_name'] = MODEL_NAME
    results['trained_on'] = 'english'
    
    with open(f'{SHARED_PATH}/phase4/results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n" + "="*70)
    print(f"PHASE 4 COMPLETE!")
    print(f"="*70)
    print(f"Model saved to: {SHARED_PATH}/phase4/")
    print(f"\nZero-Shot Results:")
    print(f"  English (trained):  F1={results['english']['f1']:.4f}")
    print(f"  Bangla (zero-shot): F1={results['bangla']['f1']:.4f}")
    print(f"  Hindi (zero-shot):  F1={results['hindi']['f1']:.4f}")
    
except Exception as e:
    print(f"ERROR saving results: {e}")
    sys.exit(1)
