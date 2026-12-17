import os
import requests
import streamlit as st

st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="📱",
    layout="centered"
)

st.title("📱 SMS Spam Classifier")
st.write("Enter an SMS message below to determine if it is **Ham** (safe) or **Spam**.")

API_URL = None
try:
    API_URL = st.secrets["API_URL"]
except Exception:
    
    API_URL = "http://127.0.0.1:8000"

PREDICT_URL = f"{API_URL.rstrip('/')}/predict"


with st.form("spam_form"):
    message_text = st.text_area(
        "Type or paste the SMS message here:", 
        height=150, 
        placeholder="e.g., WINNER!! You have won a £1000 cash prize..."
    )
    submitted = st.form_submit_button("Analyze Message")

if submitted:
    if not message_text.strip():
        st.warning("Please enter a message first.")
    else:
        with st.spinner("Analyzing..."):
            try:
                payload = {"text": message_text}
                response = requests.post(PREDICT_URL, json=payload, timeout=15)
                response.raise_for_status()
                
                result = response.json()
                label = result["label"]
                confidence = result["confidence"] * 100
                
                st.subheader("Result")
                if label == "spam":
                    st.error(f"**SPAM DETECTED**\n\nConfidence: {confidence:.2f}%")
                else:
                    st.success(f"**SAFE (HAM)**\n\nConfidence: {100 - confidence:.2f}%")
                    
            except requests.exceptions.ConnectionError:
                st.error(f"Could not connect to the API at {PREDICT_URL}. Is the backend running?")
            except requests.exceptions.HTTPError as e:
                st.error(f"API Error: {e.response.text}")
            except Exception as e:
                st.error(f"An unexpected error occurred: {e}")