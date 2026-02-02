# Quick Start Guide

## For Google Colab Users

### Step 1: Open Google Colab
Go to [Google Colab](https://colab.research.google.com/)

### Step 2: Enable GPU
1. Go to `Runtime`  `Change runtime type`
2. Select `Hardware accelerator`  `GPU` (T4 recommended)
3. Click `Save`

### Step 3: Upload Project Files
```python
# Option A: Upload files directly
from google.colab import files
uploaded = files.upload()

# Option B: Clone from GitHub (if hosted)
!git clone https://github.com/yourusername/multilingual-sentiment.git
%cd multilingual-sentiment
```

### Step 4: Install Dependencies
```python
!pip install transformers==4.35.0 datasets==2.14.6 torch scikit-learn pandas numpy matplotlib seaborn accelerate sentencepiece -q
```

### Step 5: Run Complete Pipeline
```python
# Option A: Run everything
!python main.py

# Option B: Run phase by phase
!python main.py --phase 1 # Data preprocessing
!python main.py --phase 2 # Monolingual training
!python main.py --phase 3 # Multilingual training
!python main.py --phase 4 # Zero-shot learning
!python main.py --phase 5 # Comparison

# Option C: Use Colab utilities
from colab_utils import quick_start
quick_start()
```

### Step 6: Monitor Progress
```python
from colab_utils import check_memory, clear_gpu_memory

# Check memory usage
check_memory()

# Clear GPU cache if needed
clear_gpu_memory()
```

### Step 7: Save Results to Google Drive
```python
from google.colab import drive
drive.mount('/content/drive')

# Copy results
!cp -r results/ /content/drive/MyDrive/MUF_Results/
!cp -r figures/ /content/drive/MyDrive/MUF_Figures/
```

---

## For Local Environment Users

### Step 1: Clone Repository
```bash
git clone https://github.com/yourusername/multilingual-sentiment.git
cd multilingual-sentiment
```

### Step 2: Create Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Run Pipeline
```bash
# Complete pipeline
python main.py

# Individual phases
python main.py --phase 1
python main.py --phase 2
python main.py --phase 3
python main.py --phase 4
python main.py --phase 5

# Skip phases (if already completed)
python main.py --skip 1 2 # Skip phases 1 and 2
```

---

## Expected Timeline

### Google Colab (T4 GPU):
- **Phase 1** (Data Preprocessing): ~5-10 minutes
- **Phase 2** (Monolingual Training): ~90-120 minutes
 - English: ~30-40 minutes
 - Bangla: ~30-40 minutes
 - Hindi: ~30-40 minutes
- **Phase 3** (Multilingual Training): ~120-180 minutes
 - mBERT: ~60-90 minutes
 - XLM-R: ~60-90 minutes
- **Phase 4** (Zero-Shot Learning): ~30-45 minutes
- **Phase 5** (Comparison): ~5-10 minutes

**Total**: ~4-6 hours

### Google Colab (Without GPU):
**Not Recommended** - Would take 24-48 hours

### Local Machine (RTX 3080):
- Similar to Colab T4
- Total: ~4-6 hours

### Local Machine (CPU Only):
**Not Recommended** - Would take 24-48 hours

---

## Resource Requirements

### Minimum:
- **RAM**: 8GB
- **GPU**: Not required but highly recommended
- **Storage**: 5GB free space
- **Internet**: Required for dataset download

### Recommended:
- **RAM**: 16GB+
- **GPU**: NVIDIA T4 or better (10GB+ VRAM)
- **Storage**: 10GB free space
- **Internet**: Stable connection

---

## Troubleshooting

### Out of Memory Error
```python
# Reduce batch size in config.py
MODEL_CONFIG['batch_size'] = 8 # or 4
```

### CUDA Out of Memory
```python
# Clear GPU cache
import torch
torch.cuda.empty_cache()

# Or use colab_utils
from colab_utils import clear_gpu_memory
clear_gpu_memory()
```

### Dataset Download Fails
```python
# Check internet connection
# Try again - Hugging Face sometimes has temporary issues

# Manual download option
from datasets import load_dataset
dataset = load_dataset('dhruv0808/indic_sentiment_analyzer', cache_dir='./data')
```

### Import Errors
```bash
# Reinstall dependencies
pip install -r requirements.txt --upgrade
```

### Session Timeout (Colab)
```python
# Save intermediate results frequently
# Or use Colab Pro for longer sessions

# Resume from saved checkpoint
!python main.py --skip 1 2 # Skip completed phases
```

---

## Tips for Success

### 1. Use GPU Runtime
Always enable GPU in Google Colab for faster training.

### 2. Monitor Progress
Check GPU memory and training progress regularly.

### 3. Save Frequently
Save intermediate results to Google Drive to prevent data loss.

### 4. Start Small
Test with one phase first before running the complete pipeline.

### 5. Backup Results
Download or save results to Google Drive immediately after completion.

### 6. Use Colab Pro (Optional)
For longer sessions and better GPUs (A100, V100).

---

## Phase-by-Phase Approach

If you're running for the first time, consider this approach:

```bash
# Day 1: Setup and Phase 1
python main.py --phase 1

# Day 2: Monolingual Models
python main.py --phase 2

# Day 3: Multilingual Models
python main.py --phase 3

# Day 4: Zero-Shot Learning
python main.py --phase 4

# Day 5: Analysis
python main.py --phase 5
```

This prevents session timeouts and allows you to review results incrementally.

---

## Output Files

After completion, you'll have:

```
MUF/
 data/
  data_splits.pkl
 results/
  master_results.csv
  summary_statistics.json
  monolingual/
  multilingual/
  zeroshot/
 figures/
  comparison_grouped_bar.png
  comparison_heatmap.png
  comparison_confusion_matrices.png
  comparison_degradation.png
  comparison_training_time.png
  comparison_radar.png
 models/
  monolingual_english/
  monolingual_bangla/
  monolingual_hindi/
  multilingual_mbert/
  multilingual_xlmr/
  zeroshot/
```

---

## Getting Help

### Check Logs
Look for error messages in terminal output

### Memory Issues
Use `check_memory()` function from `colab_utils.py`

### Training Progress
Each phase prints detailed progress information

### Results Verification
Check `master_results.csv` for all metrics

---

## Next Steps After Completion

1. **Review Results**
 - Open `master_results.csv`
 - Examine visualizations in `figures/`

2. **Analyze Performance**
 - Compare approaches across languages
 - Identify best models
 - Analyze error patterns

3. **Thesis Writing**
 - Use results for discussion
 - Include visualizations
 - Cite performance metrics

4. **Further Experiments** (Optional)
 - Try different hyperparameters
 - Test additional models
 - Extend to more languages

---

## Contact & Support

For issues or questions:
- Open an issue on GitHub
- Check README.md for detailed documentation
- Review troubleshooting section above

---

**Good luck with your research! [START]**
