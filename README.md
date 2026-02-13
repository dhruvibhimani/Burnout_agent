# Burnout Agent 🧠🔥

A conversational, memory-driven AI agent built with LangChain and Mistral that tracks sleep, workload, and mental fatigue through natural language.

## Features
- **Conversational Tracking**: Just tell the agent "I only slept 4 hours and I'm swamped" — it extracts the data automatically.
- **Multi-Tier Memory**:
  - *Short-term*: Remembers your recent chat context.
  - *Structured*: Logs sleep, workload, fatigue, and mood in a database.
  - *Semantic*: Uses vector search (FAISS) to recall past journal entries ("How have I been feeling lately?").
- **Burnout Detection**: Analyzes patterns (e.g., 3+ days of low sleep + high workload) and flags risk levels.
- **Privacy-First**: All data is stored locally in `./data`.

## Setup

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure API Key**:
   - Copy `.env.example` to `.env`:
     ```bash
     cp .env.example .env
     ```
   - Open `.env` and add your **Mistral API Key** (get one at [console.mistral.ai](https://console.mistral.ai/)).
   - (Optional) Change the model in `.env` if desired.

## Usage

**Run the Gradio app:**
```bash
python app.py
```
Open the link displayed in the terminal (usually `http://127.0.0.1:7860`).

## How it Works
- **`agent.py`**: The brain. Wires together the LLM, tools, and memory.
- **`signal_extractor.py`**: Extracts structured data (sleep hours, fatigue level 1-10) from text.
- **`burnout_detector.py`**: Applies rule-based logic to detect burnout patterns.
- **`memory_store.py`**: Manages SQLite (structured) and FAISS (vector) storage.

## Verification
Run the internal component tests to verify logic (no API key needed for basic regex tests):
```bash
python test_components.py
```
