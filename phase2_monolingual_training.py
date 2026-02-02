"""
Phase 2: Monolingual Model Training (Research-Level)
Train separate models for English, Bangla, and Hindi with comprehensive outputs
"""

import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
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
import pandas as pd

from config import MODEL_CONFIG, MODELS, PATHS, LABEL_DECODING, OUTPUT_CONFIG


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


class MonolingualTrainer:
    """Trainer for monolingual sentiment models with validation and early stopping"""
    
    def __init__(self, model_name, language, device='cuda'):
        self.model_name = model_name
        self.language = language
        self.device = device if torch.cuda.is_available() else 'cpu'
        
        print(f"\nInitializing {language} model: {model_name}")
        print(f"Device: {self.device}")
        
        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=MODEL_CONFIG['num_labels']
        ).to(self.device)
        
        # Training history
        self.train_losses = []
        self.train_accuracies = []
        self.val_losses = []
        self.val_accuracies = []
        self.val_f1_scores = []
        self.best_val_f1 = 0.0
        self.best_epoch = 0
        self.patience_counter = 0
    
    def train(self, train_data, val_data):
        """Train the model with validation and early stopping"""
        print(f"\nTraining {self.language} model...")
        
        # Create datasets
        train_dataset = SentimentDataset(
            train_data['X'], 
            train_data['y'],
            self.tokenizer,
            MODEL_CONFIG['max_length']
        )
        
        val_dataset = SentimentDataset(
            val_data['X'],
            val_data['y'],
            self.tokenizer,
            MODEL_CONFIG['max_length']
        )
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=MODEL_CONFIG['batch_size'],
            shuffle=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=MODEL_CONFIG['batch_size'],
            shuffle=False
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
        start_time = time.time()
        
        for epoch in range(MODEL_CONFIG['num_epochs']):
            print(f"\nEpoch {epoch + 1}/{MODEL_CONFIG['num_epochs']}")
            print("-" * 60)
            
            # Training phase
            train_loss, train_acc = self._train_epoch(train_loader, optimizer, scheduler)
            self.train_losses.append(train_loss)
            self.train_accuracies.append(train_acc)
            
            # Validation phase
            val_loss, val_acc, val_f1 = self._validate_epoch(val_loader)
            self.val_losses.append(val_loss)
            self.val_accuracies.append(val_acc)
            self.val_f1_scores.append(val_f1)
            
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            print(f"Val Loss:   {val_loss:.4f}, Val Acc:   {val_acc:.4f}, Val F1: {val_f1:.4f}")
            
            # Early stopping check
            if val_f1 > self.best_val_f1:
                self.best_val_f1 = val_f1
                self.best_epoch = epoch + 1
                self.patience_counter = 0
                
                # Save best model checkpoint
                checkpoint_dir = f"{PATHS['monolingual']}/checkpoints/best_{self.language}"
                os.makedirs(checkpoint_dir, exist_ok=True)
                self.model.save_pretrained(checkpoint_dir)
                self.tokenizer.save_pretrained(checkpoint_dir)
                print(f"✓ Best model saved (F1: {val_f1:.4f})")
            else:
                self.patience_counter += 1
                print(f"No improvement. Patience: {self.patience_counter}/{MODEL_CONFIG['early_stopping_patience']}")
                
                if self.patience_counter >= MODEL_CONFIG['early_stopping_patience']:
                    print(f"\nEarly stopping triggered at epoch {epoch + 1}")
                    break
        
        training_time = time.time() - start_time
        print(f"\nTraining completed in {training_time:.2f} seconds ({training_time/60:.2f} minutes)")
        print(f"Best validation F1: {self.best_val_f1:.4f} at epoch {self.best_epoch}")
        
        # Load best model
        checkpoint_dir = f"{PATHS['monolingual']}/checkpoints/best_{self.language}"
        self.model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir).to(self.device)
        print("✓ Best model loaded for final evaluation")
        
        return training_time
    
    def _train_epoch(self, train_loader, optimizer, scheduler):
        """Training loop for one epoch"""
        self.model.train()
        total_loss = 0
        correct_predictions = 0
        total_predictions = 0
        
        progress_bar = tqdm(train_loader, desc="Training")
        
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
            logits = outputs.logits
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            # Calculate accuracy
            preds = torch.argmax(logits, dim=1)
            correct_predictions += (preds == labels).sum().item()
            total_predictions += labels.size(0)
            
            total_loss += loss.item()
            progress_bar.set_postfix({'loss': loss.item()})
        
        avg_loss = total_loss / len(train_loader)
        accuracy = correct_predictions / total_predictions
        
        return avg_loss, accuracy
    
    def _validate_epoch(self, val_loader):
        """Validation loop for one epoch"""
        self.model.eval()
        total_loss = 0
        predictions = []
        true_labels = []
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs.loss
                logits = outputs.logits
                
                total_loss += loss.item()
                
                preds = torch.argmax(logits, dim=1)
                predictions.extend(preds.cpu().numpy())
                true_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(val_loader)
        accuracy = accuracy_score(true_labels, predictions)
        _, _, f1, _ = precision_recall_fscore_support(true_labels, predictions, average='weighted', zero_division=0)
        
        return avg_loss, accuracy, f1
    
    def evaluate(self, test_data):
        """Evaluate the model"""
        print(f"\nEvaluating {self.language} model...")
        
        # Create dataset
        test_dataset = SentimentDataset(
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
            for batch in tqdm(test_loader, desc="Evaluating"):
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
        
        print(f"\nResults for {self.language}:")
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


def plot_training_history(trainer, language, save_dir):
    """Plot comprehensive training history"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    epochs = range(1, len(trainer.train_losses) + 1)
    
    # Loss plot
    ax = axes[0, 0]
    ax.plot(epochs, trainer.train_losses, 'b-o', label='Training Loss', linewidth=2, markersize=6)
    ax.plot(epochs, trainer.val_losses, 'r-s', label='Validation Loss', linewidth=2, markersize=6)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title(f'{language.capitalize()} - Training & Validation Loss', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    
    # Accuracy plot
    ax = axes[0, 1]
    ax.plot(epochs, trainer.train_accuracies, 'b-o', label='Training Accuracy', linewidth=2, markersize=6)
    ax.plot(epochs, trainer.val_accuracies, 'r-s', label='Validation Accuracy', linewidth=2, markersize=6)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title(f'{language.capitalize()} - Training & Validation Accuracy', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    
    # F1 Score plot
    ax = axes[1, 0]
    ax.plot(epochs, trainer.val_f1_scores, 'g-^', label='Validation F1', linewidth=2, markersize=6)
    ax.axhline(y=trainer.best_val_f1, color='orange', linestyle='--', linewidth=2, label=f'Best F1: {trainer.best_val_f1:.4f}')
    ax.axvline(x=trainer.best_epoch, color='purple', linestyle=':', linewidth=2, label=f'Best Epoch: {trainer.best_epoch}')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('F1 Score', fontsize=12)
    ax.set_title(f'{language.capitalize()} - Validation F1 Score', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    
    # Combined metrics plot
    ax = axes[1, 1]
    ax.plot(epochs, trainer.train_losses, 'b-', label='Train Loss', linewidth=2, alpha=0.7)
    ax.plot(epochs, trainer.val_losses, 'r-', label='Val Loss', linewidth=2, alpha=0.7)
    ax2 = ax.twinx()
    ax2.plot(epochs, trainer.val_f1_scores, 'g-', label='Val F1', linewidth=2, alpha=0.7)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax2.set_ylabel('F1 Score', fontsize=12)
    ax.set_title(f'{language.capitalize()} - Combined Metrics', fontsize=14, fontweight='bold')
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=10)
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    save_path = f"{save_dir}/training_history_{language}.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Training history saved: {save_path}")
    plt.close()


def plot_confusion_matrix(cm, language, save_path, title_suffix=""):
    """Plot and save confusion matrix with enhanced visualization"""
    plt.figure(figsize=(10, 8))
    
    labels = [LABEL_DECODING[i] for i in range(len(cm))]
    
    # Create heatmap with annotations
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={'label': 'Count'},
        square=True,
        linewidths=1,
        linecolor='black'
    )
    
    # Add percentage annotations
    for i in range(len(cm)):
        for j in range(len(cm)):
            text = plt.text(j + 0.5, i + 0.7, f'({cm[i][j]/cm[i].sum()*100:.1f}%)',
                          ha="center", va="center", color="red", fontsize=9)
    
    plt.title(f'Confusion Matrix - {language.capitalize()}{title_suffix}', 
              fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('True Label', fontsize=13)
    plt.xlabel('Predicted Label', fontsize=13)
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Confusion matrix saved: {save_path}")
    plt.close()


def plot_per_class_metrics(class_report, language, save_path):
    """Plot per-class precision, recall, and F1-score"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    labels = ['Negative', 'Neutral', 'Positive']
    
    precision = [class_report['negative']['precision'], 
                 class_report['neutral']['precision'],
                 class_report['positive']['precision']]
    recall = [class_report['negative']['recall'],
              class_report['neutral']['recall'],
              class_report['positive']['recall']]
    f1 = [class_report['negative']['f1-score'],
          class_report['neutral']['f1-score'],
          class_report['positive']['f1-score']]
    
    # Precision
    ax = axes[0]
    bars = ax.bar(labels, precision, color=['#e74c3c', '#95a5a6', '#2ecc71'], alpha=0.8, edgecolor='black')
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title(f'{language.capitalize()} - Precision per Class', fontsize=14, fontweight='bold')
    ax.set_ylim([0, 1])
    ax.grid(axis='y', alpha=0.3)
    for i, (bar, val) in enumerate(zip(bars, precision)):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.02, f'{val:.3f}',
                ha='center', va='bottom', fontweight='bold', fontsize=11)
    
    # Recall
    ax = axes[1]
    bars = ax.bar(labels, recall, color=['#e74c3c', '#95a5a6', '#2ecc71'], alpha=0.8, edgecolor='black')
    ax.set_ylabel('Recall', fontsize=12)
    ax.set_title(f'{language.capitalize()} - Recall per Class', fontsize=14, fontweight='bold')
    ax.set_ylim([0, 1])
    ax.grid(axis='y', alpha=0.3)
    for i, (bar, val) in enumerate(zip(bars, recall)):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.02, f'{val:.3f}',
                ha='center', va='bottom', fontweight='bold', fontsize=11)
    
    # F1-Score
    ax = axes[2]
    bars = ax.bar(labels, f1, color=['#e74c3c', '#95a5a6', '#2ecc71'], alpha=0.8, edgecolor='black')
    ax.set_ylabel('F1-Score', fontsize=12)
    ax.set_title(f'{language.capitalize()} - F1-Score per Class', fontsize=14, fontweight='bold')
    ax.set_ylim([0, 1])
    ax.grid(axis='y', alpha=0.3)
    for i, (bar, val) in enumerate(zip(bars, f1)):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.02, f'{val:.3f}',
                ha='center', va='bottom', fontweight='bold', fontsize=11)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Per-class metrics saved: {save_path}")
    plt.close()


def save_detailed_report(results, language, model_name, training_time, trainer):
    """Save comprehensive training and evaluation report"""
    report_dir = f"{PATHS['monolingual']}/reports"
    os.makedirs(report_dir, exist_ok=True)
    
    report_path = f"{report_dir}/report_{language}.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write(f" MONOLINGUAL MODEL REPORT: {language.upper()}\n")
        f.write("="*80 + "\n\n")
        
        f.write("MODEL INFORMATION\n")
        f.write("-"*80 + "\n")
        f.write(f"Model: {model_name}\n")
        f.write(f"Language: {language}\n")
        f.write(f"Training Time: {training_time:.2f} seconds ({training_time/60:.2f} minutes)\n")
        f.write(f"Total Epochs Trained: {len(trainer.train_losses)}\n")
        f.write(f"Best Epoch: {trainer.best_epoch}\n")
        f.write(f"Best Validation F1: {trainer.best_val_f1:.4f}\n\n")
        
        f.write("TRAINING HISTORY\n")
        f.write("-"*80 + "\n")
        f.write(f"{'Epoch':<8} {'Train Loss':<12} {'Train Acc':<12} {'Val Loss':<12} {'Val Acc':<12} {'Val F1':<12}\n")
        f.write("-"*80 + "\n")
        for i in range(len(trainer.train_losses)):
            f.write(f"{i+1:<8} {trainer.train_losses[i]:<12.4f} {trainer.train_accuracies[i]:<12.4f} ")
            f.write(f"{trainer.val_losses[i]:<12.4f} {trainer.val_accuracies[i]:<12.4f} {trainer.val_f1_scores[i]:<12.4f}\n")
        
        f.write("\nTEST SET PERFORMANCE\n")
        f.write("-"*80 + "\n")
        f.write(f"Accuracy:  {results['accuracy']:.4f}\n")
        f.write(f"Precision: {results['precision']:.4f}\n")
        f.write(f"Recall:    {results['recall']:.4f}\n")
        f.write(f"F1-Score:  {results['f1']:.4f}\n\n")
        
        f.write("DETAILED CLASSIFICATION REPORT\n")
        f.write("-"*80 + "\n")
        class_report = results['classification_report']
        f.write(f"{'Class':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<12}\n")
        f.write("-"*80 + "\n")
        for label in ['negative', 'neutral', 'positive']:
            if label in class_report:
                metrics = class_report[label]
                f.write(f"{label.capitalize():<15} {metrics['precision']:<12.4f} ")
                f.write(f"{metrics['recall']:<12.4f} {metrics['f1-score']:<12.4f} {metrics['support']:<12}\n")
        
        f.write("\nAGGREGATE METRICS\n")
        f.write("-"*80 + "\n")
        for avg_type in ['macro avg', 'weighted avg']:
            if avg_type in class_report:
                metrics = class_report[avg_type]
                f.write(f"{avg_type.capitalize():<15} {metrics['precision']:<12.4f} ")
                f.write(f"{metrics['recall']:<12.4f} {metrics['f1-score']:<12.4f} {metrics['support']:<12}\n")
        
        f.write("\nCONFUSION MATRIX\n")
        f.write("-"*80 + "\n")
        cm = np.array(results['confusion_matrix'])
        f.write(f"{'':>15} {'Negative':<12} {'Neutral':<12} {'Positive':<12}\n")
        labels = ['Negative', 'Neutral', 'Positive']
        for i, label in enumerate(labels):
            f.write(f"{label:>15} ")
            for j in range(len(cm[i])):
                f.write(f"{cm[i][j]:<12} ")
            f.write("\n")
        
        f.write("\n" + "="*80 + "\n")
        f.write("END OF REPORT\n")
        f.write("="*80 + "\n")
    
    print(f"✓ Detailed report saved: {report_path}")


def save_results(results, language, model_name, training_time, trainer):
    """Save results to JSON with comprehensive metrics"""
    results_dir = f"{PATHS['monolingual']}/reports"
    os.makedirs(results_dir, exist_ok=True)
    
    # Prepare results for JSON (convert numpy types)
    save_data = {
        'language': language,
        'model': model_name,
        'training_time_seconds': float(training_time),
        'training_time_minutes': float(training_time / 60),
        'total_epochs': len(trainer.train_losses),
        'best_epoch': int(trainer.best_epoch),
        'best_val_f1': float(trainer.best_val_f1),
        'training_history': {
            'train_losses': [float(x) for x in trainer.train_losses],
            'train_accuracies': [float(x) for x in trainer.train_accuracies],
            'val_losses': [float(x) for x in trainer.val_losses],
            'val_accuracies': [float(x) for x in trainer.val_accuracies],
            'val_f1_scores': [float(x) for x in trainer.val_f1_scores],
        },
        'test_performance': {
            'accuracy': float(results['accuracy']),
            'precision': float(results['precision']),
            'recall': float(results['recall']),
            'f1': float(results['f1']),
        },
        'classification_report': results['classification_report'],
        'confusion_matrix': results['confusion_matrix']
    }
    
    # Save to file
    save_path = f"{results_dir}/results_{language}.json"
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(save_data, f, indent=4)
    
    print(f"✓ Results saved: {save_path}")


def train_monolingual_model(language, model_name, train_data, val_data, test_data):
    """Train and evaluate a single monolingual model with comprehensive outputs"""
    print("\n" + "="*70)
    print(f" TRAINING MONOLINGUAL MODEL: {language.upper()}")
    print(f" Model: {model_name}")
    print("="*70)
    
    # Initialize trainer
    trainer = MonolingualTrainer(model_name, language)
    
    # Train with validation
    training_time = trainer.train(train_data, val_data)
    
    # Evaluate on test set
    results = trainer.evaluate(test_data)
    
    # Create output directories
    figures_dir = f"{PATHS['monolingual']}/figures"
    os.makedirs(figures_dir, exist_ok=True)
    
    # Plot training history
    plot_training_history(trainer, language, figures_dir)
    
    # Plot confusion matrix
    cm = np.array(results['confusion_matrix'])
    cm_path = f"{figures_dir}/confusion_matrix_{language}.png"
    plot_confusion_matrix(cm, language, cm_path)
    
    # Plot per-class metrics
    per_class_path = f"{figures_dir}/per_class_metrics_{language}.png"
    plot_per_class_metrics(results['classification_report'], language, per_class_path)
    
    # Save model
    model_dir = f"{PATHS['models']}/monolingual_{language}"
    trainer.save_model(model_dir)
    
    # Save detailed report
    save_detailed_report(results, language, model_name, training_time, trainer)
    
    # Save results JSON
    save_results(results, language, model_name, training_time, trainer)
    
    # Save predictions if configured
    if OUTPUT_CONFIG.get('save_predictions', True):
        pred_path = f"{PATHS['monolingual']}/reports/predictions_{language}.csv"
        pred_df = pd.DataFrame({
            'true_label': [LABEL_DECODING[l] for l in results['true_labels']],
            'predicted_label': [LABEL_DECODING[p] for p in results['predictions']],
            'correct': [t == p for t, p in zip(results['true_labels'], results['predictions'])]
        })
        pred_df.to_csv(pred_path, index=False)
        print(f"✓ Predictions saved: {pred_path}")
    
    print(f"\n{'='*70}")
    print(f" COMPLETED: {language.upper()}")
    print(f" Test Accuracy: {results['accuracy']:.4f} | Test F1: {results['f1']:.4f}")
    print(f"{'='*70}")
    
    return results


def run_phase2(splits):
    """Execute complete Phase 2 pipeline with comprehensive outputs"""
    print("\n" + "="*80)
    print(" "*20 + "PHASE 2: MONOLINGUAL TRAINING")
    print(" "*15 + "Research-Level Experiment with Validation")
    print("="*80)
    
    all_results = {}
    
    # Train English model
    print("\n[1/3] Training English Model")
    english_results = train_monolingual_model(
        'english',
        MODELS['english_mono'],
        splits['train_english'],
        splits['val_english'],
        splits['test_english']
    )
    all_results['english'] = english_results
    
    # Train Bangla model
    print("\n[2/3] Training Bangla Model")
    bangla_results = train_monolingual_model(
        'bangla',
        MODELS['bangla_mono'],
        splits['train_bangla'],
        splits['val_bangla'],
        splits['test_bangla']
    )
    all_results['bangla'] = bangla_results
    
    # Train Hindi model
    print("\n[3/3] Training Hindi Model")
    hindi_results = train_monolingual_model(
        'hindi',
        MODELS['hindi_mono'],
        splits['train_hindi'],
        splits['val_hindi'],
        splits['test_hindi']
    )
    all_results['hindi'] = hindi_results
    
    # Create comparison summary
    print("\n" + "="*80)
    print(" "*20 + "PHASE 2 SUMMARY: MONOLINGUAL MODELS")
    print("="*80)
    
    summary_data = []
    for language, results in all_results.items():
        print(f"\n{language.capitalize()}:")
        print(f"  Accuracy:  {results['accuracy']:.4f}")
        print(f"  Precision: {results['precision']:.4f}")
        print(f"  Recall:    {results['recall']:.4f}")
        print(f"  F1-Score:  {results['f1']:.4f}")
        
        summary_data.append({
            'Language': language.capitalize(),
            'Accuracy': f"{results['accuracy']:.4f}",
            'Precision': f"{results['precision']:.4f}",
            'Recall': f"{results['recall']:.4f}",
            'F1-Score': f"{results['f1']:.4f}"
        })
    
    # Save summary table
    summary_df = pd.DataFrame(summary_data)
    summary_path = f"{PATHS['monolingual']}/reports/summary_table.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"\n✓ Summary table saved: {summary_path}")
    
    # Create comparison visualization
    create_comparison_plot(all_results)
    
    print("\n" + "="*80)
    print(" "*25 + "PHASE 2 COMPLETED SUCCESSFULLY!")
    print("="*80)
    
    return all_results


def create_comparison_plot(all_results):
    """Create comparison visualization for all monolingual models"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    languages = list(all_results.keys())
    languages_cap = [l.capitalize() for l in languages]
    
    # Metrics comparison
    ax = axes[0]
    metrics_data = {
        'Accuracy': [all_results[lang]['accuracy'] for lang in languages],
        'Precision': [all_results[lang]['precision'] for lang in languages],
        'Recall': [all_results[lang]['recall'] for lang in languages],
        'F1-Score': [all_results[lang]['f1'] for lang in languages]
    }
    
    x = np.arange(len(languages))
    width = 0.2
    
    for i, (metric, values) in enumerate(metrics_data.items()):
        ax.bar(x + i * width, values, width, label=metric, alpha=0.8)
    
    ax.set_xlabel('Language', fontsize=13)
    ax.set_ylabel('Score', fontsize=13)
    ax.set_title('Monolingual Models - Performance Comparison', fontsize=15, fontweight='bold')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(languages_cap)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim([0, 1])
    
    # F1-Score focused comparison
    ax = axes[1]
    f1_scores = [all_results[lang]['f1'] for lang in languages]
    colors = ['#3498db', '#e74c3c', '#2ecc71']
    bars = ax.bar(languages_cap, f1_scores, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
    
    ax.set_ylabel('F1-Score', fontsize=13)
    ax.set_title('Monolingual Models - F1-Score Comparison', fontsize=15, fontweight='bold')
    ax.set_ylim([0, 1])
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar, score in zip(bars, f1_scores):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{score:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    plt.tight_layout()
    save_path = f"{PATHS['monolingual']}/figures/monolingual_comparison.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Comparison plot saved: {save_path}")
    plt.close()


if __name__ == "__main__":
    import pickle
    
    # Load splits
    with open(f"{PATHS['data']}/data_splits.pkl", 'rb') as f:
        splits = pickle.load(f)
    
    # Run Phase 2
    results = run_phase2(splits)
