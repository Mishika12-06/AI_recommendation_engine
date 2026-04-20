# AI-Driven Personalized Recommendation Engine

This project is an end-to-end AI pipeline designed for e-commerce platforms. It predicts user intent, optimizes marketing strategies using Reinforcement Learning, and generates personalized nudges using Large Language Models (LLM).

##  Key Features
- **FlowBoost Prediction:** Predicts the user's next action based on behavioral sequences.
- **ELCRec (Reinforcement Learning):** Uses Thompson Sampling (Multi-Armed Bandit) to select the most effective recommendation strategy.
- **LLM Personalization:** Integrates Google Gemini API to generate human-like, catchy marketing nudges.
- **FastAPI Integration:** A production-ready REST API for real-time inference.

##  Project Structure
- `app.py`: The main FastAPI application.
- `utils.py`: Contains helper functions for RL and Prediction logic.
- `models/`: Folder containing pre-trained `.pkl` files and mappings.
- `Recommendation_Notebook.ipynb`: The core research and data processing notebook.
- `requirements.txt`: List of necessary Python libraries.

##  Setup Instructions

### 1. Prerequisites
Ensure you have Python 3.9+ installed.

### 2. Installation
Extract the zip folder and navigate to the project directory:
```bash
pip install -r requirements.txt