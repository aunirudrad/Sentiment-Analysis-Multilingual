# Multilingual Sentiment Analysis

A comprehensive comparative study of **Monolingual**, **Multilingual**, and **Zero-Shot** sentiment classification approaches across English, Bangla, and Hindi languages.

##  Project Overview

This project implements and compares three different approaches to multilingual sentiment analysis:

1. **Monolingual Models**: Separate models trained for each language
2. **Multilingual Models**: Single model trained on combined multilingual data
3. **Zero-Shot Learning**: English-only training with cross-lingual transfer to Bangla and Hindi

### Dataset
- **Source**: `dhruv0808/indic_sentiment_analyzer` (Hugging Face)
- **Languages**: English, Bangla (Bengali), Hindi
- **Task**: 3-class sentiment classification (Positive, Negative, Neutral)
- **Samples**: ~10,900 per language

##  Project Structure

```
MUF/
 config.py # Configuration settings
 phase1_data_preprocessing.py # Data loading and preprocessing
 phase2_monolingual_training.py # Monolingual model training
 phase3_multilingual_training.py # Multilingual model training
 phase4_zeroshot_learning.py # Zero-shot learning experiments
 phase5_comprehensive_comparison.py # Results analysis and visualization
 main.py # Complete pipeline execution
 requirements.txt # Python dependencies
 README.md # This file

 data/ # Data splits (generated)
 models/ # Trained models (generated)
 results/ # Experimental results (generated)
 figures/ # Visualizations (generated)
```

## [START] Quick Start

### 1. Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

### 2. Run Complete Pipeline

```bash
# Run all phases sequentially
python main.py
```

### 3. Run Individual Phases

```bash
# Run specific phase
python main.py --phase 1 # Data preprocessing only
python main.py --phase 2 # Monolingual training only
python main.py --phase 3 # Multilingual training only
python main.py --phase 4 # Zero-shot learning only
python main.py --phase 5 # Comparison and analysis only

# Skip specific phases
python main.py --skip 1 2 # Skip phases 1 and 2
```

## [DATA] Experimental Setup

### Phase 1: Data Preprocessing
- Load dataset from Hugging Face
- Exploratory Data Analysis (EDA)
- Text preprocessing (transformer-compatible)
- Label encoding (Negative=0, Neutral=1, Positive=2)
- Stratified train/test split (80/20)

### Phase 2: Monolingual Models
| Language | Model |
|----------|-------|
| English | `distilbert-base-uncased` |
| Bangla | `csebuetnlp/banglabert` |
| Hindi | `ai4bharat/indic-bert` |

### Phase 3: Multilingual Models
| Model | Description |
|-------|-------------|
| mBERT | `bert-base-multilingual-cased` |
| XLM-R | `xlm-roberta-base` |

Trained on combined English + Bangla + Hindi data and evaluated separately on each language.

### Phase 4: Zero-Shot Learning
- Train: English only
- Test: English (supervised), Bangla (zero-shot), Hindi (zero-shot)
- Model: `xlm-roberta-base`

### Phase 5: Comprehensive Comparison
- Aggregate all results
- Statistical analysis
- Visualizations:
 - Grouped bar charts (F1-scores)
 - Performance heatmaps
 - Confusion matrices
 - Performance degradation analysis
 - Training time comparison
 - Radar charts

## [TOOL] Model Configuration

```python
MODEL_CONFIG = {
 'max_length': 128, # Token sequence length
 'batch_size': 16, # Batch size
 'learning_rate': 2e-5, # Learning rate
 'num_epochs': 3, # Training epochs
 'warmup_steps': 500, # LR warmup
 'weight_decay': 0.01, # Regularization
 'num_labels': 3, # Classes
 'early_stopping_patience': 2 # Early stopping
}
```

##  Evaluation Metrics

For each experiment, we compute:
- **Accuracy**
- **Precision** (Macro & Weighted)
- **Recall** (Macro & Weighted)
- **F1-Score** (Macro & Weighted)
- **Confusion Matrix**
- **Classification Report**
- **Training Time**

## [CODE] Hardware Requirements

### Recommended:
- **GPU**: NVIDIA T4 or better (Google Colab Pro)
- **RAM**: 16GB+
- **GPU Memory**: 10-15GB
- **Expected Training Time**: 6-8 hours total

### Minimal:
- **CPU**: Modern multi-core processor
- **RAM**: 8GB+
- **Expected Training Time**: 24-48 hours

## [NOTE] Output Files

### Results
- `results/master_results.csv` - Master results table
- `results/monolingual/` - Monolingual model results
- `results/multilingual/` - Multilingual model results
- `results/zeroshot/` - Zero-shot learning results

### Visualizations
- `figures/comparison_grouped_bar.png` - F1-score comparison
- `figures/comparison_heatmap.png` - Performance heatmap
- `figures/comparison_confusion_matrices.png` - Confusion matrices grid
- `figures/comparison_degradation.png` - Zero-shot vs supervised
- `figures/comparison_training_time.png` - Training time comparison
- `figures/comparison_radar.png` - Radar chart comparison

### Models
- `models/monolingual_[language]/` - Saved monolingual models
- `models/multilingual_[model]/` - Saved multilingual models
- `models/zeroshot/` - Saved zero-shot model

##  Key Research Questions

1. **Does multilingual training help low-resource languages (Bangla, Hindi)?**
 - Compare monolingual vs multilingual F1-scores

2. **Does multilingual training hurt high-resource language (English)?**
 - Analyze English performance across approaches

3. **How effective is zero-shot cross-lingual transfer?**
 - Measure performance drop from supervised to zero-shot

4. **Which approach performs best for each language?**
 - Identify optimal strategy per language

##  Dependencies

Core libraries:
- `transformers==4.35.0` - Hugging Face Transformers
- `datasets==2.14.6` - Hugging Face Datasets
- `torch==2.1.0` - PyTorch
- `scikit-learn==1.3.2` - ML metrics and utilities
- `pandas==2.1.3` - Data manipulation
- `numpy==1.24.3` - Numerical computing
- `matplotlib==3.8.2` - Visualization
- `seaborn==0.13.0` - Statistical visualization
- `accelerate==0.24.1` - Training acceleration

##  Troubleshooting

### Out of Memory (OOM)
- Reduce `batch_size` in `config.py` (try 8 or 4)
- Use gradient accumulation
- Use smaller models (e.g., DistilBERT)

### Slow Training
- Enable GPU: Ensure CUDA is available
- Use Google Colab with GPU runtime
- Reduce `num_epochs` for testing

### Dataset Loading Issues
- Check internet connection
- Verify Hugging Face dataset availability
- Try manual dataset download

### Import Errors
```bash
# Reinstall dependencies
pip install -r requirements.txt --upgrade
```

## [DATA] Example Results

```
Performance by Language (F1-Macro):
 English: 0.8542
 Bangla: 0.7821
 Hindi: 0.7954

Best Approach per Language:
 English: Monolingual (0.8612)
 Bangla: Multilingual XLM-R (0.7893)
 Hindi: Multilingual XLM-R (0.8021)

Zero-Shot Performance Drop:
 Hindi: 15.3% drop
 Bangla: 18.7% drop
```

##  Citation

If you use this code for your research, please cite:

```bibtex
@misc{multilingual_sentiment_2024,
 author = {Your Name},
 title = {Multilingual Sentiment Analysis: A Comparative Study},
 year = {2024},
 publisher = {GitHub},
 url = {https://github.com/yourusername/multilingual-sentiment}
}
```

##  License

This project is licensed under the MIT License - see the LICENSE file for details.

##  Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

##  Contact

For questions or issues, please open an issue on GitHub or contact [your-email@example.com].

##  Acknowledgments

- Hugging Face for the Transformers library and datasets
- Original dataset creators: `dhruv0808/indic_sentiment_analyzer`
- Model creators: Google (mBERT, XLM-R), Hugging Face (DistilBERT), CSEBUET NLP (BanglaBERT), AI4Bharat (IndicBERT)

---

**Note**: This is a research project for academic purposes. Training times and results may vary based on hardware and random initialization.
