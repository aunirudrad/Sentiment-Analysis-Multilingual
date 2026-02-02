# MUF: Multilingual Understanding Framework

**Multi-approach sentiment analysis for Indic languages (English, Bangla, Hindi)**

## Overview

MUF compares three sentiment analysis strategies:
- **Monolingual**: Language-specific models (DistilBERT, BanglaBERT, Indic-BERT)
- **Multilingual**: Cross-lingual models (mBERT, XLM-RoBERTa)
- **Zero-Shot**: English-trained model tested on Bangla/Hindi

## Quick Start

### 1. Setup
```bash
pip install -r requirements.txt
```

### 2. Run Phases Sequentially
```python
# Phase 1: Data Preprocessing (~10-15 min)
python Phase1_Standalone.py

# Phase 2: Monolingual Training (~2-3 hours)
python Phase2_Standalone.py

# Phase 3: Multilingual Training (~2-3 hours)
python Phase3_Standalone.py

# Phase 4: Zero-Shot Learning (~1-2 hours)
python Phase4_Standalone.py

# Phase 5: Results Comparison (~1-2 min)
python Phase5_Standalone.py
```

**Total Runtime:** ~6-8 hours on T4 GPU

## Google Colab Multi-Account Setup

To avoid GPU quota limits, split execution across multiple Gmail accounts:

1. **Update Configuration**: Set `SHARED_PATH` in each file to your Google Drive folder
   ```python
   SHARED_PATH = '/content/drive/MyDrive/MUF_Results'
   ```

2. **Share Drive Folder**: Make folder accessible to all Gmail accounts

3. **Run Each Phase**: Switch accounts between phases
   - Account 1 → Run Phase 1 → Disconnect
   - Account 2 → Run Phase 2 → Disconnect
   - Account 3 → Run Phase 3 → Continue...

## Project Structure

```
MUF/
├── Phase1_Standalone.py    # Data preprocessing
├── Phase2_Standalone.py    # Monolingual training
├── Phase3_Standalone.py    # Multilingual training
├── Phase4_Standalone.py    # Zero-shot learning
├── Phase5_Standalone.py    # Results comparison
├── requirements.txt        # Dependencies
└── EXECUTION_GUIDE.txt     # Detailed instructions
```

## Configuration

All phases use consistent settings (configurable at top of each file):
- Batch size: 32
- Learning rate: 2e-5
- Max sequence length: 128
- Early stopping patience: 3
- Random seed: 42

## Results

Phase 5 generates:
- `master_results.csv` - Complete performance metrics
- `final_comparison.png` - Visualization charts
- `summary_report.txt` - Best approaches per language

## Dataset

**Source:** [dhruv0808/indic_sentiment_analyzer](https://huggingface.co/datasets/dhruv0808/indic_sentiment_analyzer)

**Languages:** English, Bangla (Bengali), Hindi

**Split:** 68% train / 12% validation / 20% test

## Requirements

- Python 3.8+
- PyTorch 2.0+
- Transformers 4.35+
- Google Colab (recommended) or local GPU
- 16GB+ GPU memory (T4 or better)

## License

See [LICENSE](LICENSE) file for details.

## Troubleshooting

**GPU Memory Error:** Reduce `batch_size` to 16 in CONFIG section

**Phase Not Found:** Previous phase incomplete, check output directories

**Drive Mount Issues:** Verify folder path matches exactly across accounts

---

**For detailed instructions:** See `EXECUTION_GUIDE.txt`
