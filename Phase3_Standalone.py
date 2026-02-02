"""
Phase 3: Multilingual Training
Trains mBERT and XLM-R on combined data, evaluates on each language
Loads splits from Phase 1, saves models to SHARED_PATH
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

# Multilingual model configuration
MODELS = {
    'mbert': 'bert-base-multilingual-cased',
    'xlmr': 'xlm-roberta-base',
}

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("="*70)
print("PHASE 3: MULTILINGUAL TRAINING")
print("="*70)
print(f"Device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# Create output directory
try:
    os.makedirs(f'{SHARED_PATH}/phase3', exist_ok=True)
except Exception as e:
    print(f"ERROR: Could not create directory {SHARED_PATH}/phase3")
    sys.exit(1)

# ============ LOAD SPLITS ============
print(f"\n[1/4] Loading splits from Phase 1...")

# Check if Phase 1 completed
if not os.path.exists(f'{SHARED_PATH}/phase1/config.json'):
    print(f"ERROR: Phase 1 outputs not found at {SHARED_PATH}/phase1/")
    print(f"Please run Phase 1 first")
    sys.exit(1)

splits = {}
required_splits = ['train_multi', 'val_multi', 'test_english', 'test_bangla', 'test_hindi']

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

# ============ TRAINING FUNCTION ============
def train_multilingual(model_key, model_name, train_data, val_data, test_splits, epochs=10):
    """Train multilingual model and evaluate on all languages"""
    print(f"\n[2/4] Training {model_key.upper()} model")
    print(f"Model: {model_name}")
    print(f"Train samples: {len(train_data['X']):,} (combined)")
    print(f"Val samples: {len(val_data['X']):,} (combined)")
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3).to(device)
    except Exception as e:
        print(f"ERROR loading model: {e}")
        return None
    
    train_dataset = SentimentDataset(train_data['X'], train_data['y'], tokenizer)
    val_dataset = SentimentDataset(val_data['X'], val_data['y'], tokenizer)
    
    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'])
    
    optimizer = AdamW(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=CONFIG['weight_decay'])
    scheduler = get_linear_schedule_with_warmup(optimizer, CONFIG['warmup_steps'], len(train_loader)*epochs)
    
    best_f1 = 0
    patience_counter = 0
    
    for epoch in range(epochs):
        # Train
        model.train()
        train_loss = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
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
                model.save_pretrained(f'{SHARED_PATH}/phase3/best_{model_key}')
                tokenizer.save_pretrained(f'{SHARED_PATH}/phase3/best_{model_key}')
            except Exception as e:
                print(f"  Warning: Could not save model: {e}")
        else:
            patience_counter += 1
            if patience_counter >= CONFIG['early_stopping_patience']:
                print(f"  Early stopping at epoch {epoch+1}")
                break
    
    # Test on each language
    print(f"\n[3/4] Evaluating on all languages...")
    try:
        model = AutoModelForSequenceClassification.from_pretrained(f'{SHARED_PATH}/phase3/best_{model_key}').to(device)
    except:
        print(f"  Warning: Could not load best model, using current model")
    
    model.eval()
    results = {}
    
    for lang in ['english', 'bangla', 'hindi']:
        test_data = test_splits[f'test_{lang}']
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
            'confusion_matrix': cm.tolist()
        }
        print(f"  {lang.capitalize():8s}: F1={f1:.4f}, Acc={accuracy:.4f}")
    
    results['model_name'] = model_name
    results['epochs_trained'] = epoch + 1
    return results

# ============ TRAIN MODELS ============
print(f"\n[4/4] Training all multilingual models...")
results = {}
test_splits = {k: v for k, v in splits.items() if k.startswith('test_')}

for model_key, model_name in MODELS.items():
    result = train_multilingual(
        model_key, model_name,
        splits['train_multi'], splits['val_multi'], test_splits,
        CONFIG['num_epochs']
    )
    
    if result is not None:
        results[model_key] = result
    else:
        print(f"ERROR: Training failed for {model_key}")

# ============ SAVE RESULTS ============
if results:
    try:
        with open(f'{SHARED_PATH}/phase3/results.json', 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n" + "="*70)
        print(f"PHASE 3 COMPLETE!")
        print(f"="*70)
        print(f"Models saved to: {SHARED_PATH}/phase3/")
        print(f"\nResults:")
        for model_key in results:
            if model_key in MODELS:
                print(f"\n{model_key.upper()}:")
                for lang in ['english', 'bangla', 'hindi']:
                    res = results[model_key][lang]
                    print(f"  {lang.capitalize():8s}: F1={res['f1']:.4f}, Acc={res['accuracy']:.4f}")
        
    except Exception as e:
        print(f"ERROR saving results: {e}")
else:
    print(f"ERROR: No models trained successfully")
    sys.exit(1)
