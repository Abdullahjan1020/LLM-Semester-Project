# CS-417: Large Language Models — Semester Project

## Project Overview

This project explores the few-shot learning capabilities of Large Language Models, based on the research paper:

**Language Models are Few-Shot Learners**  
Brown et al. (2020)

The project uses `Qwen/Qwen2.5-0.5B-Instruct` to conduct experiments on two NLP tasks: sentiment analysis and word unscrambling.

The experiments compare zero-shot, one-shot, and five-shot prompting. A prompt wording ablation is also conducted for the word-unscrambling task.

## Team Members

- Abdullah Khan
- Abdullah Jaan
- Jummah Khan
- Rumman ul Haq

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- Qwen2.5-0.5B-Instruct
- Google Colab
- Matplotlib
- Jupyter Notebook

## Repository Structure

```text
LLM-Semester-Project/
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

- Model: Qwen2.5-0.5B-Instruct
- Environment: Google Colab
- Hardware: NVIDIA T4 GPU
- Sentiment dataset: 50 test examples
- Word-unscrambling dataset: 50 test examples
- Demonstrations: Five examples per task

## Experimental Results

### Sentiment Analysis

| Prompt Setting | Correct Predictions | Accuracy |
|---|---:|---:|
| Zero-shot | 36/50 | 72% |
| One-shot | 34/50 | 68% |
| Five-shot | 43/50 | 86% |

### Word Unscrambling

| Prompt Setting | Correct Predictions | Accuracy |
|---|---:|---:|
| Zero-shot | 5/50 | 10% |
| One-shot | 4/50 | 8% |
| Five-shot | 7/50 | 14% |
| Revised Prompt | 2/50 | 4% |

## Key Observations

- Five-shot prompting achieved the highest sentiment accuracy at 86%.
- Word unscrambling was considerably more challenging for the model.
- The revised word-unscrambling prompt reduced accuracy from 14% to 4%.
- Adding demonstrations did not improve performance consistently across both tasks.

## How to Run

1. Open the main notebook in Google Colab or Jupyter Notebook.
2. Install the required Python libraries.
3. Load the Qwen2.5-0.5B-Instruct model.
4. Run the notebook cells in sequence.
5. Review the saved experiment results and graphs.

For the analysis scripts, run them from the repository root:

```bash
python evaluation/sentiment_evaluation.py
python evaluation/unscrambling_evaluation.py
python experiments/unscrambling_analysis.py
```

## Research Paper

Brown, T. B., et al. (2020). *Language Models are Few-Shot Learners*. Advances in Neural Information Processing Systems (NeurIPS).

## Acknowledgement

This project was completed as part of the CS-417 Large Language Models semester project.