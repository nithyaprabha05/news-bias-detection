import streamlit as st
from transformers import pipeline
import time
import os


st.set_page_config(
    page_title="News Analyzer from Hub",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="collapsed",
)


SUMMARIZER_REPO_ID = "ramnotfound/t5-small-news-summarizer"
BIAS_DETECTOR_REPO_ID = "ramnotfound/bert-base-news-bias-detector" 

LOCAL_SUMMARIZER_PATH = "./models/t5-small-news-summarizer"
LOCAL_BIAS_DETECTOR_PATH = "./models/bert-base-news-bias-detector"

def load_or_download_pipeline(task, repo_id, local_path):
    if os.path.exists(local_path):
        st.info(f"Found model locally. Loading from: {local_path}")
        return pipeline(task, model=local_path)
    else:
        st.info(f"Model not found locally. Downloading from Hub: {repo_id}")
        model_pipeline = pipeline(task, model=repo_id)
        st.info(f"Saving model to: {local_path}")
        # Ensure the directory exists before saving
        os.makedirs(local_path, exist_ok=True)
        model_pipeline.model.save_pretrained(local_path)
        model_pipeline.tokenizer.save_pretrained(local_path)
        return model_pipeline

@st.cache_resource
def load_models():
    try:
        summarizer = load_or_download_pipeline(
            task="summarization",
            repo_id=SUMMARIZER_REPO_ID,
            local_path=LOCAL_SUMMARIZER_PATH
        )
        
        bias_detector = load_or_download_pipeline(
            task="text-classification",
            repo_id=BIAS_DETECTOR_REPO_ID,
            local_path=LOCAL_BIAS_DETECTOR_PATH
        )
        
        return summarizer, bias_detector
    except Exception as e:
        st.error(f"Error loading models: {e}")
        st.error("Please ensure the repository IDs are correct, public, and that the model files are not corrupted. Also check your network connection.")
        st.stop()

with st.spinner("Checking for local models or downloading from the Hub... This may take a moment on first run."):
    summarizer, bias_detector = load_models()

st.title("📰 News Article Analyzer")
st.markdown(f"This app uses two models hosted on the Hugging Face Hub: a summarizer (`{SUMMARIZER_REPO_ID}`) and a bias detector (`{BIAS_DETECTOR_REPO_ID}`).")

EXAMPLE_ARTICLE = """
The administration's latest economic plan is a bold and necessary strategy to invigorate our nation's struggling industries. By cutting wasteful regulations, the government is finally unleashing the power of the free market, which will undoubtedly lead to job creation and prosperity for all. Critics, who are nothing more than fear-mongers, fail to see the long-term benefits of this brilliant approach, clinging to outdated and failed policies of the past. It's a truly patriotic move that puts our country first.
"""

st.markdown("---")

article_text = st.text_area(
    "Paste your news article here (at least 50 words):",
    value=EXAMPLE_ARTICLE,
    height=250,
    help="Enter the full text of the news article you want to analyze."
)

if st.button("Analyze Article", type="primary"):
    if article_text and len(article_text.split()) > 50:
        st.markdown("---")
        st.subheader("Analysis Results")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### 📝 Summary")
            with st.spinner("Generating summary..."):
                try:
                    summary = summarizer(article_text, max_length=150, min_length=40, do_sample=False)
                    st.success(summary[0]['summary_text'])
                except Exception as e:
                    st.error(f"Could not generate summary. Error: {e}")

        with col2:
            st.markdown("#### ⚖️ Bias Detection")
            with st.spinner("Analyzing for bias..."):
                try:
                    bias_results = bias_detector(article_text)
                    
                    top_result = bias_results[0]
                    
                    st.write("The model predicts the text is:")
                    label_name = top_result['label']

                    st.warning(f"**{label_name}** (Confidence: {top_result['score']:.2%})")
                    st.info("ℹ️ This model was trained to detect linguistic bias based on the patterns in the training data.")

                except Exception as e:
                    st.error(f"Could not perform bias analysis. Error: {e}")
    else:
        st.warning("Please paste an article with at least 50 words to analyze.")

