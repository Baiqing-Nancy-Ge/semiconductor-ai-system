# Semiconductor Wafer Manufacturing AI System

This project provides a complete local AI demo for semiconductor wafer defect analysis using a combination of:

- RAG (Retrieval-Augmented Generation) for wafer knowledge retrieval
- An intelligent Agent for defect-rate monitoring
- Machine learning classification for defect prediction
- Isolation Forest anomaly detection for highly imbalanced scenarios
- A Streamlit web interface for end-to-end demonstration

The project uses the provided CSV dataset `semiconductor_wafer_defect_dataset.csv` and integrates multiple existing Python modules into one cohesive workflow.

## Features

### 1. RAG System
- Builds a FAISS vector index from wafer records
- Converts each row into a natural-language retrieval document
- Supports semantic search and answer generation
- Includes `WaferRAG.ask()` for direct question answering

### 2. Defect Alert Agent
- Groups records by `process_step`
- Evaluates the latest three batches for each step
- Raises alerts when the defect rate stays above the configured threshold
- Uses RAG supplemental records to help explain warnings

### 3. ML Defect Classifier
- Trains a binary classifier to predict whether a wafer is defective
- Supports multiple models including Logistic Regression, Random Forest, and XGBoost (with fallback)
- Uses SMOTE to handle class imbalance during training
- Saves the best trained model as `best_model.pkl`

### 4. Anomaly Detection
- Implements Isolation Forest for anomaly detection
- Focuses on normal samples for training to address extreme class imbalance
- Performs contamination parameter scan and compares results

### 5. Streamlit Demo
- Unified web UI with three tabs:
  - RAG Intelligent Q&A
  - Agent Warning Scan
  - ML Defect Prediction
- Allows optional CSV upload in the Agent tab
- Displays status summaries for CSV, index, model, and API key

## Tech Stack

- Python 3.10+
- pandas
- numpy
- scikit-learn
- FAISS
- Sentence Transformers
- Streamlit
- joblib
- matplotlib
- xgboost
- imbalanced-learn
- OpenAI API (optional)
- Google Gemini API (optional)

## Project Files

- `app.py` — Streamlit application entry point
- `rag_system.py` — RAG + Agent implementation
- `ml_classifier.py` — ML classifier training and prediction pipeline
- `anomaly_detection.py` — Isolation Forest anomaly detection workflow
- `requirements.txt` — Python dependencies
- `semiconductor_wafer_defect_dataset.csv` — wafer dataset
- `rag_index/` — generated FAISS index and metadata
- `best_model.pkl` — trained ML model artifact
- `feature_importance.png` — generated feature importance visualization

## Quick Start

### 1. Create and activate a virtual environment

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Build the FAISS index

```bash
python rag_system.py --build
```

### 4. Train the ML classifier

```bash
python ml_classifier.py
```

### 5. Run the Streamlit demo

```bash
streamlit run app.py
```

## Optional API Configuration

### Gemini API

You can provide your Gemini API key in one of the following ways:

- Set the environment variable `GEMINI_API_KEY`
- Or enter it in the sidebar of the Streamlit app

### OpenAI API

If you plan to use the OpenAI generation mode in `rag_system.py`, set:

```bash
OPENAI_API_KEY=your_key_here
```

## Directory Structure

```text
O2AI实习/
├── app.py
├── rag_system.py
├── ml_classifier.py
├── anomaly_detection.py
├── requirements.txt
├── semiconductor_wafer_defect_dataset.csv
├── best_model.pkl
├── feature_importance.png
├── rag_index/
│   ├── wafer.faiss
│   └── metadata.json
├── .venv/
├── __pycache__/
└── README.md
```

## Notes

- `rag_system.py` can run in interactive question-answer mode or in alert-agent mode.
- `ml_classifier.py` trains and saves the best model automatically.
- `anomaly_detection.py` is useful when defect samples are extremely scarce.
- The Streamlit demo reuses the existing dataset, index, and model artifacts for an easy local preview.

## License

This project is provided for educational and research purposes. Please confirm licensing requirements for the dataset and dependency packages in your environment.

## Project Structure

- `app.py` — Streamlit web demo, integrates RAG, Agent, and ML prediction
- `rag_system.py` — RAG question-answering system + autonomous Agent for defect monitoring
- `ml_classifier.py` — XGBoost classifier with SMOTE for defect prediction
- `anomaly_detection.py` — Isolation Forest for unsupervised defect detection
- `requirements.txt` — Python dependencies
- `semiconductor_wafer_defect_dataset.csv` — Sample semiconductor manufacturing data