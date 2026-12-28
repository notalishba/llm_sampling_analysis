# LLM Sampling Analysis

## Project Overview

This project analyzes the impact of different LLM sampling parameters on language model responses. It explores how parameters such as Temperature, Top-K, and Top-P influence response generation and output quality.

## Technologies Used

- Python
- Streamlit
- Ollama
- OpenAI API
- Pandas
- NumPy
- Scikit-learn

## Project Structure

- `app.py` – Main Streamlit application.
- `runner.py` – Experiment execution.
- `benchmark_prompts.json` – Benchmark prompts.
- `experiment_results.csv` – Experiment results.
- `requirements.txt` – Project dependencies.

## Installation

1. Clone the repository.
2. Create a virtual environment:

   `python -m venv .venv`

3. Activate the environment:

   `.venv\Scripts\Activate.ps1`

4. Install dependencies:

   `pip install -r requirements.txt`

## Run the Application

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## Research Parameters

- Temperature
- Top-K
- Top-P

## Objective

To study and compare how different sampling configurations affect LLM-generated responses through controlled experiments and result analysis.
