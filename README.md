# A4: Do you AGREE? - BERT from Scratch + Sentence-BERT NLI
![Recognizing Textual Entailment](https://drive.google.com/uc?export=view&id=13qL12xhGZGipOf0e5_ctNq0SZ3MpdB5w)

## Overview
This assignment implements a small BERT-style encoder trained from scratch using MLM + NSP, then adapts it into a Sentence-BERT style siamese network for Natural Language Inference (NLI). A simple Flask web app demonstrates text similarity for premise-hypothesis pairs.

## Contents
- Notebooks: training BERT, training SBERT NLI head, evaluation, and inference
- Model artifacts: saved encoder and SBERT head in `A4/model`
- Web app: Flask UI for Task 4 in `A4/app`

## Tasks Implemented
1. **BERT from scratch** with MLM + NSP on a Wikipedia subset.
2. **Sentence-BERT NLI** with a Softmax classification head on SNLI + MNLI.
3. **Evaluation** with classification report and analysis.
4. **Web app** for NLI prediction on two input sentences.

## Datasets and Citations
This project uses publicly available datasets hosted on Hugging Face.

### Pretraining (Task 1)
- **Wikipedia (English)**: `wikimedia/wikipedia` (configuration `20231101.en`).
  - Dataset page: https://huggingface.co/datasets/wikimedia/wikipedia
  - A subset of the training split is used for efficiency.

### NLI Fine-tuning (Task 2/3)
- **SNLI**: https://huggingface.co/datasets/snli
- **MNLI (GLUE)**: https://huggingface.co/datasets/glue/viewer/mnli

### Paper References
- **BERT**: Devlin et al., 2019. https://aclanthology.org/N19-1423/
- **Sentence-BERT**: Reimers and Gurevych, 2019. https://aclanthology.org/D19-1410/

## Model Artifacts
The web app expects these files in `A4/model`:
- `bert_from_scratch.pth`
- `bert_vocab.pkl`
- `bert_config.json`
- `sbert_head.pth`
- `sbert_config.json`

## Web App (Task 4)
The Flask app exposes a small UI with two text boxes for premise and hypothesis and returns the NLI label (entailment, neutral, contradiction).

### Run the App
```bash
cd A4/app
python app.py
```
Then open the local URL shown in the terminal (default http://127.0.0.1:5000).

## Requirements
Install requirements for the app:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r A4/app/requirements.txt
```

## Notes
- Training uses reduced subsets to keep runtime feasible.
- The SBERT classifier head is trained on concatenated SNLI and MNLI splits.
- For full training, increase dataset size and epochs in the notebook.

## Repository Structure
```
A4/
  a4-do-you-agree.ipynb
  A4.ipynb
  app/
    app.py
    requirements.txt
    templates/
      index.html
  model/
    bert_config.json
    bert_from_scratch.pth
    bert_vocab.pkl
    sbert_config.json
    sbert_head.pth
```
