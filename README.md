# CineMatch 🎬
AI-powered movie review sentiment analyzer

**[Live Demo](https://cinematch-s92m5mf2hu8po2xyezrnfw.streamlit.app/)**

Analyzes any movie review and returns:
- Positive / Negative sentiment
- Confidence score
- Ambiguity warning for plot-heavy reviews
- "Worth watching?" verdict

## Why I built this
Current AI sentiment models struggle with movie reviews that
mix plot description with personal opinion. CineMatch detects
this ambiguity and warns the user — solving a real limitation
I discovered while building my IMDB Sentiment Analyzer.

## Tech stack
Python · Streamlit · HuggingFace · DistilBERT · Transformers

## Results
- Built on DistilBERT achieving 90% accuracy on IMDB dataset
- Detects ambiguous reviews with confidence threshold detection
- Deployed and publicly accessible

## How to run locally
```bash
git clone https://github.com/doraduc/cinematch
pip install -r requirements.txt
streamlit run app.py
```
