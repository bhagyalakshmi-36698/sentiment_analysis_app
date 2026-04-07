import streamlit as st
import pandas as pd
import PyPDF2
from textblob import TextBlob
import plotly.express as px
import re

st.set_page_config(page_title="Product Review Sentiment Analysis", layout="wide")

st.title("Product Review Sentiment Analysis")

uploaded_file = st.file_uploader("Upload a PDF file containing product reviews", type="pdf")

# Extract text
def extract_text_from_pdf(file):
    pdf_reader = PyPDF2.PdfReader(file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text()
    return text

# Sentiment
def get_sentiment(text):
    analysis = TextBlob(text)
    polarity = analysis.sentiment.polarity   # ✅ FIXED HERE
    if polarity > 0.1:
        return "Positive", polarity
    elif polarity < -0.1:
        return "Negative", polarity
    else:
        return "Neutral", polarity

# Split reviews
def split_reviews(text):
    reviews = re.split(r'\n\s*\n', text)
    reviews = [r.strip() for r in reviews if r.strip() and len(r.strip()) > 20]
    return reviews

# MAIN
if uploaded_file is not None:

    text_content = extract_text_from_pdf(uploaded_file)
    reviews = split_reviews(text_content)

    st.success(f"Extracted {len(reviews)} reviews from the PDF.")

    result = []

    for i, review in enumerate(reviews):
        sentiment, polarity = get_sentiment(review)

        result.append({
            "Review_ID": i + 1,
            "Review": review[:200] + "..." if len(review) > 200 else review,
            "Full_Review": review,
            "Sentiment": sentiment,
            "Polarity_score": round(polarity, 3)
        })

    # ✅ OUTSIDE LOOP
    df = pd.DataFrame(result)

    # Metrics
    col1, col2, col3 = st.columns(3)

    positive_count = len(df[df["Sentiment"] == "Positive"])
    negative_count = len(df[df["Sentiment"] == "Negative"])
    neutral_count = len(df[df["Sentiment"] == "Neutral"])

    col1.metric("Positive", positive_count)
    col2.metric("Negative", negative_count)
    col3.metric("Neutral", neutral_count)

    st.divider()

    # Charts
    col1, col2 = st.columns(2)

    sentiment_counts = df["Sentiment"].value_counts()

    with col1:
        fig_pie = px.pie(df, names="Sentiment", title="Sentiment Distribution")
        st.plotly_chart(fig_pie, use_container_width=True)

    with col2:
        fig_bar = px.bar(x=sentiment_counts.index, y=sentiment_counts.values,
                         title="Sentiment Counts")
        st.plotly_chart(fig_bar, use_container_width=True)

    st.divider()

    # Histogram
    fig_hist = px.histogram(df, x="Polarity_score", nbins=30,
                             title="Polarity Score Distribution")
    st.plotly_chart(fig_hist, use_container_width=True)

    st.divider()

    # Filter
    st.subheader("Review Details")

    filter_sentiment = st.multiselect(
        "Filter by Sentiment",
        options=['Positive', 'Negative', 'Neutral'],
        default=['Positive', 'Negative', 'Neutral']
    )

    filtered_df = df[df["Sentiment"].isin(filter_sentiment)]

    st.dataframe(filtered_df[["Review_ID", "Review", "Sentiment", "Polarity_score"]])

    st.divider()

    # Individual review
    st.subheader("Individual Review Analysis")

    review_id = st.selectbox("Select Review ID", df["Review_ID"])

    selected_review = df[df["Review_ID"] == review_id].iloc[0]

    st.write(f"**Sentiment:** {selected_review['Sentiment']}")
    st.write(f"**Polarity Score:** {selected_review['Polarity_score']}")
    st.info(selected_review['Full_Review'])

    st.divider()

    # Download
    csv = df.to_csv(index=False)

    st.download_button("Download CSV", csv, "sentiment_analysis.csv", "text/csv")

else:
    st.info("Please upload a PDF file to start analysis")