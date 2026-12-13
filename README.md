
# TruthCheck – AI-Powered Information Verification Platform

## Project Overview
TruthCheck is an AI-based platform designed to help users analyse information and explore related web evidence.

## Features
- Fake News Detection using Machine Learning
- Logistic Regression classification model
- TF-IDF text vectorization
- Web-based Evidence Search
- Related source links
- Simple and user-friendly interface

## Technologies Used
- Python
- Machine Learning
- Scikit-learn
- TF-IDF
- Logistic Regression
- Streamlit
- DuckDuckGo Search
- Google Colab

## Dataset
The project uses Fake.csv and True.csv datasets for model training.

## Current Limitations
- The ML model is trained for fake and real news-style text classification.
- Evidence Search displays related web results; these results are not automatically verified facts.
- Document, image and website-link verification are not yet implemented.

## How to Run
Install the required libraries:

pip install -r requirements.txt

Run the application:

streamlit run app.py
