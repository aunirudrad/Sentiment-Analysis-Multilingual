"""
Phase 4: Zero-Shot Learning
Train on English only, evaluate on Bangla and Hindi (zero-shot transfer)
"""

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AdamW,
    get_linear_schedule_with_warmup
)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
from tqdm import tqdm
import time

from config import MODEL_CONFIG, MODELS, PATHS, LABEL_DECODING


class ZeroShotTrainer:
    """Trainer for zero-shot cross-lingual transfer"""
    
    def __init__(self, model_name, device='cuda'):
        self.model_name = model_name
        self.device = device if torch.cuda.is_available() else 'cpu'
        
        print(f"\nInitializing zero-shot model: {model_name}")
        print(f"Device: {self.device}")
        print("Note: Model will be trained on English ONLY")
        
        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=MODEL_CONFIG['num_labels']
        ).to(self.device)
        
        # Training history
        self.train_losses = []
    
    def create_dataset(self, texts, labels, tokenizer, max_length=128):
        """Create PyTorch dataset"""
        class SentimentDataset(Dataset):
            def __init__(self, texts, labels, tokenizer, max_length):
                self.texts = texts
                self.labels = labels
                self.tokenizer = tokenizer
                self.max_length = max_length
            
            def __len__(self):
                return len(self.texts)
            
            def __getitem__(self, idx):
                text = str(self.texts[idx])
                label = int(self.labels[idx])
                
                encoding = self.tokenizer(
                    text,
                    max_length=self.max_length,
                    padding='max_length',
                    truncation=True,
                    return_tensors='pt'
                )
                
                return {
                    'input_ids': encoding['input_ids'].flatten(),
                    'attention_mask': encoding['attention_mask'].flatten(),
                    'labels': torch.tensor(label, dtype=torch.long)
                }
        
        return SentimentDataset(texts, labels, tokenizer, max_length)
    
    def train(self, train_data):
        """Train the model on English data only"""
        print(f"\nTraining on English data only...")
        print(f"Training samples: {len(train_data['X'])}")
        
        # Create dataset
        train_dataset = self.create_dataset(
            train_data['X'],
            train_data['y'],
            self.tokenizer,
            MODEL_CONFIG['max_length']
        )
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=MODEL_CONFIG['batch_size'],
            shuffle=True
        )
        
        # Optimizer and scheduler
        optimizer = AdamW(
            self.model.parameters(),
            lr=MODEL_CONFIG['learning_rate'],
            weight_decay=MODEL_CONFIG['weight_decay']
        )
        
        total_steps = len(train_loader) * MODEL_CONFIG['num_epochs']
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=MODEL_CONFIG['warmup_steps'],
            num_training_steps=total_steps
        )
        
        # Training loop
        self.model.train()
        start_time = time.time()
        
        for epoch in range(MODEL_CONFIG['num_epochs']):
            print(f"\nEpoch {epoch + 1}/{MODEL_CONFIG['num_epochs']}")
            
            total_loss = 0
            progress_bar = tqdm(train_loader, desc=f"Training")
            
            for batch in progress_bar:
                # Move batch to device
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                # Forward pass
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs.loss
                total_loss += loss.item()
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                
                progress_bar.set_postfix({'loss': loss.item()})
            
            avg_loss = total_loss / len(train_loader)
            self.train_losses.append(avg_loss)
            print(f"Average training loss: {avg_loss:.4f}")
        
        training_time = time.time() - start_time
        print(f"\nTraining completed in {training_time:.2f} seconds")
        print("WARNING: IMPORTANT: Model trained on English only.")
        print("It will now be evaluated on unseen languages (Bangla, Hindi).")
        
        return training_time
    
    def evaluate(self, test_data, language, is_zero_shot=False):
        """Evaluate the model on any language"""
        if is_zero_shot:
            print(f"\nZERO-SHOT Evaluation on {language}...")
            print("WARNING: Model has NEVER seen this language during training!")
        else:
            print(f"\nEvaluating on {language}...")
        
        # Create dataset
        test_dataset = self.create_dataset(
            test_data['X'],
            test_data['y'],
            self.tokenizer,
            MODEL_CONFIG['max_length']
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=MODEL_CONFIG['batch_size'],
            shuffle=False
        )
        
        # Evaluation
        self.model.eval()
        predictions = []
        true_labels = []
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc=f"Evaluating {language}"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                
                logits = outputs.logits
                preds = torch.argmax(logits, dim=1)
                
                predictions.extend(preds.cpu().numpy())
                true_labels.extend(labels.cpu().numpy())
        
        # Calculate metrics
        accuracy = accuracy_score(true_labels, predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            true_labels,
            predictions,
            average='weighted'
        )
        
        # Detailed classification report
        target_names = [LABEL_DECODING[i] for i in range(MODEL_CONFIG['num_labels'])]
        class_report = classification_report(
            true_labels,
            predictions,
            target_names=target_names,
            output_dict=True
        )
        
        # Confusion matrix
        cm = confusion_matrix(true_labels, predictions)
        
        results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'classification_report': class_report,
            'confusion_matrix': cm.tolist(),
            'predictions': predictions,
            'true_labels': true_labels,
            'is_zero_shot': is_zero_shot
        }
        
        print(f"\nResults for {language}:")
        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        
        if is_zero_shot:
            print(f"\nZero-Shot Performance Analysis:")
            print(f"  Model trained on: English")
            print(f"  Evaluated on: {language}")
            print(f"  Transfer success: {'Good' if f1 > 0.6 else 'Moderate' if f1 > 0.4 else 'Poor'}")
        
        return results
    
    def save_model(self, save_dir):
        """Save model and tokenizer"""
        os.makedirs(save_dir, exist_ok=True)
        
        self.model.save_pretrained(save_dir)
        self.tokenizer.save_pretrained(save_dir)
        
        print(f"Model saved to: {save_dir}")


def plot_confusion_matrix(cm, language, save_path, is_zero_shot=False):
    """Plot and save confusion matrix"""
    plt.figure(figsize=(8, 6))
    
    labels = [LABEL_DECODING[i] for i in range(len(cm))]
    
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Oranges',
        xticklabels=labels,
        yticklabels=labels
    )
    
    title = f'Zero-Shot: {language.capitalize()}' if is_zero_shot else f'{language.capitalize()}'
    plt.title(f'Confusion Matrix - {title}', fontsize=14, fontweight='bold')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nConfusion matrix saved: {save_path}")
    plt.close()


def save_results(language_results, training_time):
    """Save results to JSON"""
    results_dir = f"{PATHS['results']}/zeroshot"
    os.makedirs(results_dir, exist_ok=True)
    
    # Prepare results for JSON
    save_data = {
        'model_name': MODELS['zeroshot'],
        'training_language': 'english',
        'training_time': training_time,
        'languages': {}
    }
    
    for language, lang_results in language_results.items():
        save_data['languages'][language] = {
            'accuracy': float(lang_results['accuracy']),
            'precision': float(lang_results['precision']),
            'recall': float(lang_results['recall']),
            'f1': float(lang_results['f1']),
            'is_zero_shot': lang_results['is_zero_shot'],
            'classification_report': lang_results['classification_report'],
            'confusion_matrix': lang_results['confusion_matrix']
        }
    
    # Save to file
    save_path = f"{results_dir}/results_zeroshot.json"
    with open(save_path, 'w') as f:
        json.dump(save_data, f, indent=4)
    
    print(f"\nResults saved: {results_dir}/results_zeroshot.json")


def run_phase4(splits):
    """Execute complete Phase 4 pipeline"""
    print("\n" + "="*70)
    print(" "*15 + "PHASE 4: ZERO-SHOT LEARNING")
    print("="*70)
    print("\nConcept: Train on English, evaluate on unseen languages")
    print("This tests the model's ability to transfer knowledge across languages")
    
    # Initialize trainer
    trainer = ZeroShotTrainer(MODELS['zeroshot'])
    
    # Train on English only
    print("\n[TRAINING] Training on English data only")
    training_time = trainer.train(splits['train_english'])
    
    # Evaluate on all languages
    language_results = {}
    
    # English (in-language performance)
    print("\n[EVALUATION 1/3] English (In-Language)")
    english_results = trainer.evaluate(splits['test_english'], 'english', is_zero_shot=False)
    language_results['english'] = english_results
    
    # Plot confusion matrix
    cm = np.array(english_results['confusion_matrix'])
    cm_path = f"{PATHS['figures']}/confusion_matrix_zeroshot_english.png"
    plot_confusion_matrix(cm, 'english', cm_path, is_zero_shot=False)
    
    # Bangla (zero-shot)
    print("\n[EVALUATION 2/3] Bangla (ZERO-SHOT)")
    bangla_results = trainer.evaluate(splits['test_bangla'], 'bangla', is_zero_shot=True)
    language_results['bangla'] = bangla_results
    
    # Plot confusion matrix
    cm = np.array(bangla_results['confusion_matrix'])
    cm_path = f"{PATHS['figures']}/confusion_matrix_zeroshot_bangla.png"
    plot_confusion_matrix(cm, 'bangla', cm_path, is_zero_shot=True)
    
    # Hindi (zero-shot)
    print("\n[EVALUATION 3/3] Hindi (ZERO-SHOT)")
    hindi_results = trainer.evaluate(splits['test_hindi'], 'hindi', is_zero_shot=True)
    language_results['hindi'] = hindi_results
    
    # Plot confusion matrix
    cm = np.array(hindi_results['confusion_matrix'])
    cm_path = f"{PATHS['figures']}/confusion_matrix_zeroshot_hindi.png"
    plot_confusion_matrix(cm, 'hindi', cm_path, is_zero_shot=True)
    
    # Save model
    model_dir = f"{PATHS['models']}/zeroshot"
    trainer.save_model(model_dir)
    
    # Save results
    save_results(language_results, training_time)
    
    # Summary
    print("\n" + "="*70)
    print("PHASE 4 SUMMARY: ZERO-SHOT LEARNING")
    print("="*70)
    
    print(f"\nIn-Language Performance (English):")
    print(f"  Accuracy: {english_results['accuracy']:.4f}")
    print(f"  F1-Score: {english_results['f1']:.4f}")
    
    print(f"\nZero-Shot Transfer Performance:")
    print(f"  Bangla:")
    print(f"    Accuracy: {bangla_results['accuracy']:.4f}")
    print(f"    F1-Score: {bangla_results['f1']:.4f}")
    print(f"  Hindi:")
    print(f"    Accuracy: {hindi_results['accuracy']:.4f}")
    print(f"    F1-Score: {hindi_results['f1']:.4f}")
    
    # Calculate transfer gap
    print(f"\nTransfer Gap Analysis:")
    bangla_gap = english_results['f1'] - bangla_results['f1']
    hindi_gap = english_results['f1'] - hindi_results['f1']
    print(f"  Bangla gap: {bangla_gap:.4f} ({bangla_gap*100:.1f}% performance drop)")
    print(f"  Hindi gap:  {hindi_gap:.4f} ({hindi_gap*100:.1f}% performance drop)")
    
    print("\n" + "="*70)
    print("PHASE 4 COMPLETED SUCCESSFULLY!")
    print("="*70)
    
    return language_results


if __name__ == "__main__":
    import pickle
    
    # Load splits
    with open(f"{PATHS['data']}/data_splits.pkl", 'rb') as f:
        splits = pickle.load(f)
    
    # Run Phase 4
    results = run_phase4(splits)
