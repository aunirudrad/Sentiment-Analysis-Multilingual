"""
Configuration file for Multilingual Sentiment Analysis
Research-Level Configuration
"""

# Model configurations - RESEARCH LEVEL SETTINGS (CPU OPTIMIZED)
MODEL_CONFIG = {
    'max_length': 128,
    'batch_size': 8,  # Reduced for CPU training (was 16)
    'learning_rate': 2e-5,
    'num_epochs': 8,  # Balanced for CPU training (research quality maintained)
    'warmup_steps': 300,  # Reduced proportionally
    'weight_decay': 0.01,
    'num_labels': 3,
    'early_stopping_patience': 2,  # Adjusted for fewer epochs
    'gradient_accumulation_steps': 2,  # Simulates batch_size=16
    'eval_steps': 100,  # Evaluate every N steps
    'save_steps': 500,  # Save checkpoint every N steps
    'logging_steps': 50,  # Log metrics every N steps
    'validation_split': 0.15,  # 15% of training data for validation
}

# Model names for different experiments
MODELS = {
    'english_mono': 'distilbert-base-uncased',
    'bangla_mono': 'csebuetnlp/banglabert',
    'hindi_mono': 'ai4bharat/indic-bert',
    'multilingual_mbert': 'bert-base-multilingual-cased',
    'multilingual_xlmr': 'xlm-roberta-base',
    'zeroshot': 'xlm-roberta-base',
}

# Dataset configuration
DATASET_CONFIG = {
    'name': 'dhruv0808/indic_sentiment_analyzer',
    'split': 'train',  # Dataset only has 'train' split
    'languages': ['english', 'bengali', 'hindi'],  # Focus on these 3 from 12 languages
    'train_test_split': 0.2,
    'random_state': 42,
    'text_column': 'Sentence',  # Actual column name in dataset
    'label_column': 'Label',  # Actual column name in dataset
}

# Label encoding (dataset uses 'Positive', 'Negative', 'Neutral')
LABEL_ENCODING = {
    'negative': 0,
    'neutral': 1,
    'positive': 2,
}

# Reverse mapping for interpretability
LABEL_DECODING = {v: k for k, v in LABEL_ENCODING.items()}

# Paths for saving models and results - ORGANIZED STRUCTURE
PATHS = {
    'models': './models',
    'results': './results',
    'figures': './figures',
    'data': './data',
    'preprocessing': './outputs/preprocessing',
    'monolingual': './outputs/monolingual',
    'multilingual': './outputs/multilingual',
    'zeroshot': './outputs/zeroshot',
    'comparison': './outputs/comparison',
}

# Detailed output configuration
OUTPUT_CONFIG = {
    'save_predictions': True,
    'save_model_checkpoints': True,
    'save_training_history': True,
    'create_detailed_reports': True,
    'save_per_class_metrics': True,
    'save_learning_curves': True,
    'export_latex_tables': True,
}

# Visualization settings
VIZ_CONFIG = {
    'figure_size': (12, 8),
    'dpi': 300,
    'style': 'seaborn-v0_8-darkgrid',
    'palette': 'Set2',
}
