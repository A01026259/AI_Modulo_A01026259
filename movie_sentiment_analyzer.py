import streamlit as st
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import io

# Model and tokenizer initialization with caching
@st.cache_resource
def load_model():
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-0.5B")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2-0.5B")
    return model, tokenizer

# Example reviews for few-shot learning
EXAMPLE_REVIEWS = [
    {"review": "This movie was absolutely fantastic, a masterpiece of cinematography! The acting was superb and the story kept me on the edge of my seat.", "sentiment": "positivo"},
    {"review": "Boring plot, terrible acting, and a complete waste of time and money. The special effects were cheap and unconvincing.", "sentiment": "negativo"},
    {"review": "The movie was okay, nothing special but not bad either. It passed the time but I wouldn't watch it again.", "sentiment": "neutro"},
    {"review": "The visual effects were breathtaking and the soundtrack was incredible! However, the plot had several holes and the ending was disappointing.", "sentiment": "neutro"},
    {"review": "I loved every minute of it! The performances were outstanding and the direction was brilliant. A must-see film!", "sentiment": "positivo"},
    {"review": "What a disappointment. Poor character development, predictable plot twists, and the dialogue was cringe-worthy.", "sentiment": "negativo"},
    {"review": "An average blockbuster with some good moments but also some flaws. The action scenes were fun but the story lacked depth.", "sentiment": "neutro"},
    {"review": "A groundbreaking film that pushes the boundaries of storytelling. The cinematography and acting were phenomenal!", "sentiment": "positivo"},
    {"review": "One of the worst movies I've seen this year. The plot made no sense and the acting was wooden.", "sentiment": "negativo"},
    {"review": "It had its moments, but overall it's just another forgettable action movie. Neither good nor bad.", "sentiment": "neutro"}
]

def create_zero_shot_prompt(review):
    return f"""Classify the sentiment of this movie review as 'positivo', 'negativo', or 'neutro'.
Review: "{review}"
Sentiment:"""

def create_few_shot_prompt(review):
    examples = "\n\n".join([
        f"Review: \"{ex['review']}\"\nSentiment: {ex['sentiment']}"
        for ex in EXAMPLE_REVIEWS
    ])
    return f"""{examples}

Review: "{review}"
Sentiment:"""

def get_model_response(prompt, model, tokenizer):
    try:
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids
        outputs = model.generate(
            input_ids,
            max_new_tokens=10,
            temperature=0.7,
            num_return_sequences=1,
            pad_token_id=tokenizer.eos_token_id
        )
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Extract just the sentiment classification
        sentiment = response.split("Sentiment:")[-1].strip().lower()
        # Ensure we get one of our three categories
        if "pos" in sentiment:
            return "positivo"
        elif "neg" in sentiment:
            return "negativo"
        else:
            return "neutro"
    except Exception as e:
        st.error(f"Error in model prediction: {str(e)}")
        return None

def process_file(file, model, tokenizer):
    try:
        if file.name.endswith('.csv'):
            df = pd.read_csv(file)
            if 'review' not in df.columns:
                st.error("CSV file must contain a 'review' column")
                return None
            reviews = df['review'].tolist()
        else:  # txt file
            content = file.getvalue().decode()
            reviews = [line.strip() for line in content.split('\n') if line.strip()]
        
        results = []
        progress_bar = st.progress(0)
        for i, review in enumerate(reviews):
            zero_shot = get_model_response(create_zero_shot_prompt(review), model, tokenizer)
            few_shot = get_model_response(create_few_shot_prompt(review), model, tokenizer)
            results.append({
                'review': review,
                'zero_shot': zero_shot,
                'few_shot': few_shot
            })
            progress_bar.progress((i + 1) / len(reviews))
        
        return pd.DataFrame(results)
    except Exception as e:
        st.error(f"Error processing file: {str(e)}")
        return None

def main():
    st.set_page_config(page_title="Movie Review Sentiment Analyzer", layout="wide")
    
    st.title("🎬 Movie Review Sentiment Analyzer")
    st.markdown("""
    This app analyzes movie reviews and classifies their sentiment as:
    * 🟢 Positivo (Positive)
    * 🔴 Negativo (Negative)
    * ⚪ Neutro (Neutral)
    """)

    # Load model
    with st.spinner("Loading model... This may take a few minutes."):
        model, tokenizer = load_model()

    # File upload
    st.header("Upload Reviews (Optional)")
    uploaded_file = st.file_uploader("Upload a .txt or .csv file with reviews", type=['txt', 'csv'])

    # Single review input
    st.header("Single Review Analysis")
    review_text = st.text_area("Enter a movie review:", height=100)

    if st.button("Analyze"):
        if review_text:
            with st.spinner("Analyzing sentiment..."):
                # Zero-shot classification
                zero_shot_sentiment = get_model_response(
                    create_zero_shot_prompt(review_text), model, tokenizer
                )
                
                # Few-shot classification
                few_shot_sentiment = get_model_response(
                    create_few_shot_prompt(review_text), model, tokenizer
                )

                # Display results
                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("Zero-shot Results")
                    if zero_shot_sentiment == "positivo":
                        st.success("Positivo 🟢")
                    elif zero_shot_sentiment == "negativo":
                        st.error("Negativo 🔴")
                    else:
                        st.info("Neutro ⚪")

                with col2:
                    st.subheader("Few-shot Results")
                    if few_shot_sentiment == "positivo":
                        st.success("Positivo 🟢")
                    elif few_shot_sentiment == "negativo":
                        st.error("Negativo 🔴")
                    else:
                        st.info("Neutro ⚪")

    # Process uploaded file
    if uploaded_file:
        st.header("Batch Analysis Results")
        results_df = process_file(uploaded_file, model, tokenizer)
        if results_df is not None:
            st.dataframe(results_df)
            
            # Download results
            csv = results_df.to_csv(index=False)
            st.download_button(
                "Download Results",
                csv,
                "sentiment_analysis_results.csv",
                "text/csv",
                key='download-csv'
            )

if __name__ == "__main__":
    main()
