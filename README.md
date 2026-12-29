# Hybrid Context-Aware Word Sense Disambiguation for Low-Resource Indian Languages

## 1. Project Overview
This project develops a Hybrid Word Sense Disambiguation (WSD) system that identifies the correct meaning of ambiguous words based on their sentence context. It combines Statistical NLP techniques and Transformer-based models to improve language understanding in low-resource Indian languages.

The primary focus is Hindi, with potential extension to Marathi, Bengali, and Tamil.

## 2. Objectives
- Identify ambiguous words and their contextual meanings.
- Combine TF-IDF, Simplified Lesk, and multilingual BERT.
- Improve prediction accuracy using a weighted hybrid ensemble.
- Support real-time word sense prediction.
- Demonstrate applications in translation, chatbots, and search engines.

## 3. Methodology
The system consists of five layers:

1. **Sense Inventory:** Stores words, meanings, synonyms, and example sentences.
2. **Statistical WSD:** Uses TF-IDF character n-grams and Simplified Lesk.
3. **Transformer WSD:** Uses multilingual BERT (mBERT) for contextual embeddings.
4. **Hybrid Ensemble:** Combines both models using calibrated probability scores and weighted averaging.
5. **Interactive Interface:** Provides real-time predictions through Streamlit, Jupyter Notebook, and FastAPI.

## 4. Technologies Used
- Python
- Scikit-learn
- PyTorch
- Hugging Face Transformers
- Multilingual BERT (mBERT)
- NumPy and Pandas
- Streamlit
- FastAPI
- Matplotlib
- Pytest

## 5. Key Features
- Context-aware word meaning prediction.
- Hindi and Hinglish input support.
- Hybrid statistical and transformer architecture.
- Confidence scores and prediction visualization.
- Interactive web application.
- REST API integration.
- CPU-compatible statistical prediction.

## 6. Performance Results

| Model | Hindi Accuracy | Noisy Text Accuracy |
|---|---:|---:|
| Statistical WSD | 84.4% | 62.5% |
| mBERT | 95.3% | 75.0% |
| Hybrid WSD | **96.9%** | **81.3%** |

## 7. Applications
- Machine Translation
- Multilingual Chatbots
- Search Query Expansion
- Natural Language Processing
- Contextual Language Understanding

## 8. Installation and Execution

**Step 1: Clone the repository**

```bash
git clone <your-repository-url>
cd <repository-folder>
```

**Step 2: Create a virtual environment**

```bash
python -m venv .venv
```

**Step 3: Activate the environment**

Windows:
```bash
.venv\Scripts\activate
```

**Step 4: Install dependencies**

```bash
pip install -r requirements.txt
pip install -r requirements-extras.txt
```

**Step 5: Run the Streamlit application**

```bash
streamlit run apps/streamlit_app.py
```

**Step 6: Run the FastAPI service**

```bash
uvicorn apps.api:app --port 8000
```

**Step 7: Run automated tests**

```bash
python -m pytest tests
```

## 9. Future Scope
- Extend support to more Indian languages.
- Integrate IndicBERT and MuRIL models.
- Improve Hinglish and Romanised text understanding.
- Expand the sense inventory and evaluation datasets.
- Fine-tune transformer models using sense-annotated data.

## 10. Conclusion
The project demonstrates that combining statistical NLP and transformer-based approaches can improve Word Sense Disambiguation for low-resource Indian languages. The hybrid model achieves better accuracy than either individual model on the evaluated Hindi and noisy text datasets.


**Project Domain:** Natural Language Processing (NLP)  
**Primary Language:** Hindi  
**Project Type:** Hybrid Machine Learning and Deep Learning System
