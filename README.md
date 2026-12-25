# CS-417: Large Language Models — Few-Shot Learning Semester Project

## Project Overview

This project explores the in-context learning and few-shot prompting capabilities of Large Language Models, inspired by the research paper:

**Language Models are Few-Shot Learners**  
Brown et al. (2020)

We use **Qwen2.5-0.5B-Instruct** to investigate how different prompting strategies affect performance across two NLP tasks:

1. **Sentiment Analysis:** Classifying text into positive, negative, and neutral categories.
2. **Word Unscrambling:** Recovering meaningful English words from scrambled letters.

The experiments compare zero-shot, one-shot, and five-shot prompting. Additionally, prompt wording ablation and error analysis are performed for the word-unscrambling task.

This is a course project exploring selected few-shot learning concepts, not a reproduction of the original GPT-3 model or the complete research paper.

## Team Members

- Abdullah Khan
- Abdullah Jaan
- Jummah Khan
- Rumman ul Haq

**Course:** CS-417 — Large Language Models  
**Group:** S5A

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- Qwen2.5-0.5B-Instruct
- Accelerate
- Gradio
- Google Colab
- Jupyter Notebook
- Matplotlib

## Repository Structure

```text
LLM-Semester-Project/
│
├── app.py
├── requirements.txt
│
├── datasets/
│   ├── sentiment.json
│   ├── unscrambling.json
│   └── sentiment_dataset_notes.md
│
├── evaluation/
│   ├── sentiment_evaluation.py
│   └── unscrambling_evaluation.py
│
├── experiments/
│   ├── GPT3_Few_Shot_Experiments_S5A.ipynb
│   ├── LLM_Project_jumma_Khan_part.ipynb
│   └── unscrambling_analysis.py
│
├── results/
│   ├── sentiment_results.json
│   ├── unscrambling_results.json
│   ├── unscrambling_experiment_results.json
│   ├── ablation_results.json
│   │
│   └── graphs/
│       ├── sentiment_accuracy.png
│       ├── unscrambling_accuracy.png
│       └── prompt_ablation.png
│
├── README.md
└── LICENSE
```

## Experimental Setup

| Component | Configuration |
|---|---|
| Model | Qwen2.5-0.5B-Instruct |
| Environment | Google Colab |
| Hardware | NVIDIA T4 GPU |
| Sentiment test examples | 50 |
| Unscrambling test examples | 50 |
| Demonstrations | 5 per task |
| Prompt settings | 0-shot, 1-shot, 5-shot |

## Experimental Results

### 1. Sentiment Analysis

The model classifies sentences into positive, negative, and neutral categories.

| Prompt Setting | Correct Predictions | Accuracy |
|---|---:|---:|
| Zero-shot | 36/50 | 72% |
| One-shot | 34/50 | 68% |
| Five-shot | 43/50 | **86%** |

**Observation:** Five-shot prompting achieved the highest accuracy. One-shot prompting performed slightly worse than zero-shot, demonstrating that adding a single example does not necessarily improve model performance.

### 2. Word Unscrambling

The model attempts to reconstruct meaningful English words from scrambled letters.

| Prompt Setting | Correct Predictions | Accuracy |
|---|---:|---:|
| Zero-shot | 5/50 | 10% |
| One-shot | 4/50 | 8% |
| Five-shot | 7/50 | **14%** |
| Revised Prompt (Ablation) | 2/50 | 4% |

**Observation:** Word unscrambling proved considerably more challenging for the model. Five-shot prompting achieved the best baseline result, while the revised prompt produced lower accuracy.

### 3. Prompt Wording Ablation

An additional experiment investigated how changing the instruction wording affected word-unscrambling performance.

The five-shot baseline achieved 14% accuracy, while the revised prompt achieved 4%.

This demonstrates that prompt modifications can influence model performance and should be evaluated experimentally.

## Key Findings

- Five-shot prompting achieved 86% accuracy in sentiment analysis.
- One-shot prompting did not consistently outperform zero-shot prompting.
- Word unscrambling exposed limitations in the model's ability to perform exact character-level transformations.
- Prompt wording significantly influenced performance in the ablation experiment.
- Error analysis helped identify recurring patterns in incorrect predictions.

## Interactive Demonstration

The project includes a Gradio-based application (`app.py`) that allows users to interact with the model.

Features include:

- Sentiment Analysis and Word Unscrambling tasks.
- Zero-shot, one-shot, and five-shot prompting options.
- Live model predictions.
- Formatted prompt inspection.
- Model and execution device information.

### Running the Application

**1. Clone the repository**

```bash
git clone https://github.com/Abdullahjan1020/LLM-Semester-Project.git
cd LLM-Semester-Project
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Run the application**

```bash
python app.py
```

Open the local Gradio URL displayed in the terminal, usually:

```text
http://127.0.0.1:7860
```

Note: The first execution downloads the pretrained model from Hugging Face. An internet connection and sufficient system memory are required. GPU acceleration is used when available.

## Running Evaluation and Analysis

Run the word-unscrambling evaluation:

```bash
python evaluation/unscrambling_evaluation.py
```

Generate word-unscrambling graphs and inspect representative errors:

```bash
python experiments/unscrambling_analysis.py
```

The sentiment evaluation module provides reusable functions used in the experiment workflow.

## Research Paper

Brown, T. B., et al. (2020).

*Language Models are Few-Shot Learners.*

Advances in Neural Information Processing Systems (NeurIPS).

Research paper: https://arxiv.org/abs/2005.14165

## Acknowledgement

This project was completed as part of the CS-417 Large Language Models semester course.

We would like to thank our instructor, **Dr. Zirak Khan**, for his guidance throughout the project.

---

**Note:** This project uses a pretrained language model for inference and prompting experiments. The model is not fine-tuned or retrained as part of this work.
