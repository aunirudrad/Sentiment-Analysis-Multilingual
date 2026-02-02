"""
Phase 3: Multilingual Model Training
Train multilingual models (mBERT and XLM-R) on combined data and evaluate on each language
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


class MultilingualTrainer:
    """Trainer for multilingual sentiment models"""
    
    def __init__(self, model_name, model_type, device='cuda'):
        self.model_name = model_name
        self.model_type = model_type  # 'mbert' or 'xlmr'
        self.device = device if torch.cuda.is_available() else 'cpu'
        
        print(f"\nInitializing multilingual model: {model_name}")
        print(f"Model type: {model_type}")
        print(f"Device: {self.device}")
        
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
        """Train the model on multilingual data"""
        print(f"\nTraining multilingual model on combined data...")
        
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
        
        return training_time
    
    def evaluate(self, test_data, language):
        """Evaluate the model on specific language"""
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
            'true_labels': true_labels
        }
        
        print(f"\nResults for {language}:")
        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        
        return results
    
    def save_model(self, save_dir):
        """Save model and tokenizer"""
        os.makedirs(save_dir, exist_ok=True)
        
        self.model.save_pretrained(save_dir)
        self.tokenizer.save_pretrained(save_dir)
        
        print(f"Model saved to: {save_dir}")


def plot_confusion_matrix(cm, model_type, language, save_path):
    """Plot and save confusion matrix"""
    plt.figure(figsize=(8, 6))
    
    labels = [LABEL_DECODING[i] for i in range(len(cm))]
    
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Greens',
        xticklabels=labels,
        yticklabels=labels
    )
    
    plt.title(f'Confusion Matrix - {model_type.upper()} on {language.capitalize()}', 
             fontsize=14, fontweight='bold')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nConfusion matrix saved: {save_path}")
    plt.close()


def save_results(results, model_type, training_time, language_results):
    """Save results to JSON"""
    results_dir = f"{PATHS['results']}/multilingual"
    os.makedirs(results_dir, exist_ok=True)
    
    # Prepare results for JSON
    save_data = {
        'model_type': model_type,
        'model_name': results['model_name'],
        'training_time': training_time,
        'languages': {}
    }
    
    for language, lang_results in language_results.items():
        save_data['languages'][language] = {
            'accuracy': float(lang_results['accuracy']),
            'precision': float(lang_results['precision']),
            'recall': float(lang_results['recall']),
            'f1': float(lang_results['f1']),
            'classification_report': lang_results['classification_report'],
            'confusion_matrix': lang_results['confusion_matrix']
        }
    
    # Save to file
    save_path = f"{results_dir}/results_{model_type}.json"
    with open(save_path, 'w') as f:
        json.dump(save_data, f, indent=4)
    
    print(f"\nResults saved: {results_dir}/results_{model_type}.json")


def train_multilingual_model(model_type, model_name, splits):
    """Train and evaluate a multilingual model"""
    print("\n" + "="*60)
    print(f"Training Multilingual Model: {model_type.upper()}")
    print(f"Model: {model_name}")
    print("="*60)
    
    # Initialize trainer
    trainer = MultilingualTrainer(model_name, model_type)
    
    # Train on combined data
    training_time = trainer.train(splits['train_multi'])
    
    # Evaluate on each language
    language_results = {}
    
    for language in ['english', 'bangla', 'hindi']:
        print(f"\n--- Evaluating on {language.upper()} ---")
        test_data = splits[f'test_{language}']
        results = trainer.evaluate(test_data, language)
        language_results[language] = results
        
        # Plot confusion matrix
        cm = np.array(results['confusion_matrix'])
        cm_path = f"{PATHS['figures']}/confusion_matrix_{model_type}_{language}.png"
        plot_confusion_matrix(cm, model_type, language, cm_path)
    
    # Save model
    model_dir = f"{PATHS['models']}/multilingual_{model_type}"
    trainer.save_model(model_dir)
    
    # Save results
    results_dict = {
        'model_type': model_type,
        'model_name': model_name
    }
    save_results(results_dict, model_type, training_time, language_results)
    
    return language_results


def run_phase3(splits):
    """Execute complete Phase 3 pipeline"""
    print("\n" + "="*70)
    print(" "*15 + "PHASE 3: MULTILINGUAL TRAINING")
    print("="*70)
    
    all_results = {}
    
    # Train mBERT
    print("\n[1/2] Training mBERT (Multilingual BERT)")
    mbert_results = train_multilingual_model(
        'mbert',
        MODELS['multilingual_mbert'],
        splits
    )
    all_results['mbert'] = mbert_results
    
    # Train XLM-R
    print("\n[2/2] Training XLM-RoBERTa")
    xlmr_results = train_multilingual_model(
        'xlmr',
        MODELS['multilingual_xlmr'],
        splits
    )
    all_results['xlmr'] = xlmr_results
    
    # Summary
    print("\n" + "="*70)
    print("PHASE 3 SUMMARY: MULTILINGUAL MODELS")
    print("="*70)
    
    for model_type in ['mbert', 'xlmr']:
        print(f"\n{model_type.upper()}:")
        for language in ['english', 'bangla', 'hindi']:
            results = all_results[model_type][language]
            print(f"  {language.capitalize()}: Accuracy={results['accuracy']:.4f}, F1={results['f1']:.4f}")
    
    print("\n" + "="*70)
    print("PHASE 3 COMPLETED SUCCESSFULLY!")
    print("="*70)
    
    return all_results


if __name__ == "__main__":
    import pickle
    
    # Load splits
    with open(f"{PATHS['data']}/data_splits.pkl", 'rb') as f:
        splits = pickle.load(f)
    
    # Run Phase 3
    results = run_phase3(splits)
