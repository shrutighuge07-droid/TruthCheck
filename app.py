
import streamlit as st
import joblib
import os
import re
from ddgs import DDGS

# Load existing model and vectorizer
folder = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(folder, "truthcheck_model.pkl"))
vectorizer = joblib.load(os.path.join(folder, "truthcheck_vectorizer.pkl"))


# Search for possible evidence
def search_evidence(claim):
    results = []

    with DDGS() as ddgs:
        search_results = list(ddgs.text(claim, max_results=5))

        for item in search_results:
            raw_url = item.get("href", "")

            # Extract URL if returned in Markdown format
            match = re.search(r'\]\((https?://[^)]+)\)', raw_url)

            if match:
                clean_link = match.group(1)
            else:
                clean_link = raw_url

            results.append({
                "title": item.get("title", "Untitled source"),
                "link": clean_link,
                "description": item.get("body", "")
            })

    return results


# Page settings
st.set_page_config(
    page_title="TruthCheck",
    page_icon="🔍",
    layout="wide"
)

# Existing design - unchanged
st.markdown("""
<style>
.stApp {
    background-color: #F4F8FF;
}
h1 {
    color: #1769AA;
}
p {
    color: #344563;
}
.stButton > button {
    background-color: #1769AA;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 25px;
}
</style>
""", unsafe_allow_html=True)


# Header
st.title("🔍 TruthCheck")
st.subheader("AI-Powered Information Verification Platform")

st.write(
    "Verify information, explore evidence and make informed decisions."
)

st.divider()

# Input section
st.header("What would you like to verify?")

verification_type = st.selectbox(
    "Select information type",
    [
        "General Text / Claim",
        "News Article",
        "Social Media Post",
        "Document",
        "Image",
        "Website Link"
    ]
)

st.write("Enter your information below:")

user_text = st.text_area(
    "Information",
    placeholder="Paste your information or claim here...",
    height=180
)


# Verification functionality
if st.button("🔍 Verify Information"):

    if not user_text.strip():
        st.warning("Please enter information first.")

    elif verification_type in [
        "General Text / Claim",
        "News Article",
        "Social Media Post"
    ]:

        with st.spinner("Analysing your information..."):

            # Existing ML prediction
            news_vector = vectorizer.transform([user_text])
            prediction = model.predict(news_vector)

        st.divider()
        st.header("Verification Result")

        # Existing model's observed label mapping
        if prediction[0] == 1:
            st.error("❌ AI Prediction: FAKE NEWS")
        else:
            st.success("✅ AI Prediction: REAL NEWS")

        st.info(
            "This result is a prediction from your trained "
            "Logistic Regression model. It is not independent "
            "proof that the information is true or false."
        )

        # New evidence search feature
        st.divider()
        st.header("🌐 Evidence Search")

        try:
            with st.spinner("Searching the web for related information..."):
                evidence_results = search_evidence(user_text[:300])

            if evidence_results:
                st.write("Here are some related web search results:")

                for i, item in enumerate(evidence_results, 1):
                    st.subheader(f"{i}. {item['title']}")
                    st.write(item["description"])

                    if item["link"].startswith("https://") or item["link"].startswith("http://"):
                        st.markdown(f"[🔗 Visit Source]({item['link']})")

                    st.divider()

                st.caption(
                    "These are possible evidence sources, not verified "
                    "proof. Please read the original sources before "
                    "deciding whether a claim is true or false."
                )

            else:
                st.warning("No related search results were found.")

        except Exception as e:
            st.error("Evidence search is temporarily unavailable.")
            st.caption(str(e))

    else:
        st.warning(
            "This verification type is not available yet. "
            "We will add document, image and website-link "
            "verification in upcoming development steps."
        )

st.divider()

st.caption("TruthCheck | AI-powered information verification")
