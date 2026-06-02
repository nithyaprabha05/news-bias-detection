@echo off
echo "Installing dependencies from requirements.txt..."
pip install streamlit transformers torch sentencepiece


echo "Starting the Streamlit application..."
streamlit run app.py
