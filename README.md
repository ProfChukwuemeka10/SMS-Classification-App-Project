# SMS-Classification-App-Project - End-to-End Machine Learning Project

This repository contains a complete, production-ready Machine Learning application that classifies SMS messages as either **Spam** or **Ham** (safe). 

The project covers the entire data science lifecycle: from Exploratory Data Analysis (EDA) and NLP pipeline creation in a Jupyter Notebook, to serving the model via a **FastAPI** backend on **Vercel**, and finally providing a rich user interface via a **Streamlit** frontend deployed on **Streamlit Cloud**.

## 🔗 Live Application Links

*   **🚀 Frontend (Streamlit Cloud):** [https://sms-classification-app-project-hnvzkcrpznxzk3aokscyrr.streamlit.app/](https://sms-classification-app-project-hnvzkcrpznxzk3aokscyrr.streamlit.app/)
*   **⚙️ Backend API (Vercel):** [https://sms-classification-app-project.vercel.app/](https://sms-classification-app-project.vercel.app/).
* 
    *   *Note: You can view the FastAPI Swagger documentation by appending `/docs` to the Vercel link.*

---

## 📊 1. Data Exploration and Feature Engineering

The model was trained on a dataset containing over **10,961 messages**. The exploratory data analysis (EDA) revealed the following:

*   **Class Imbalance:** The dataset is imbalanced, with **8,555 Ham** messages (78%) and **2,406 Spam** messages (22%). This imbalance was addressed during model training by using `class_weight="balanced"` in the Random Forest classifier.
*   **Message Characteristics:** We engineered new features to understand message length:
    *   *No of Characters:* Spam messages generally contain more characters than normal text.
    *   *No of Words & Sentences:* Tokenization was performed using `nltk.word_tokenize` and `nltk.sent_tokenize` to understand the structure of the messages.

## 🧠 2. Natural Language Processing (NLP) Pipeline

To prepare the text for the machine learning model, a custom `TextCleaner` class was built using `nltk`. 

### The `TextCleaner` Process:
1.  **Lowercasing:** Converts all text to lowercase.
2.  **Noise Removal:** Removes special characters, numbers, and punctuation using Regular Expressions (`re.sub(r"[^a-z0-9\s]", " ", text)`).
3.  **Tokenization & Lemmatization:** Splits the text into words and reduces them to their root form using `WordNetLemmatizer`.
4.  **Stopword Removal:** Removes common English stopwords (e.g., "the", "and", "is") to focus on meaningful words.

### Vectorization and Modeling
The preprocessed text was passed through a **Scikit-Learn Pipeline**:
*   **TF-IDF Vectorizer:** Converts text into numerical features, using both unigrams and bigrams (`ngram_range=(1, 2)`), while ignoring terms that appear too infrequently.
*   **Classifier:** A `RandomForestClassifier` (300 estimators) was chosen for its robustness in handling high-dimensional sparse data.

---

## 🏗️ 3. Production Architecture

The application is decoupled into two independent services to simulate a real-world microservices architecture:

1.  **Backend (`/backend`):**
    *   Built with **FastAPI**.
    *   Loads the `.pkl` Random Forest pipeline on startup.
    *   Handles the `POST /predict` route, running the `TextCleaner` and returning a JSON response with the label (`spam` or `ham`) and a confidence score.
    *   **Challenge Solved:** Because serverless environments (like Vercel) do not retain NLTK downloads between requests, the NLTK corpora (`wordnet`, `stopwords`) were downloaded locally and bundled directly into the deployment package. A custom `sys.modules` trick was used to ensure the `pickle` file could find the custom `TextCleaner` class.
2.  **Frontend (`/frontend`):**
    *   Built with **Streamlit**.
    *   Captures user input and sends it to the Vercel API.
    *   Displays the prediction and confidence score using Streamlit's success/error components.

---

## 📁 4. Project Directory Structure

```text
SMS-Classification-App-Project/
│
├── frontend/
│   ├── app.py                 # Streamlit UI code
│   └── .env                   # Local environment variables
│
├── backend/
│   ├── main.py                # FastAPI application
│   ├── nltk_data/             # Locally bundled NLTK corpora for Vercel
│   ├── requirements.txt       # Backend dependencies
│   ├── sms_rf_pipeline.pkl    # Trained ML Pipeline
│   └── vercel.json            # Vercel routing configuration
│
├── SMS_Classification_Model.ipynb # Jupyter Notebook for EDA and Training
├── requirements.txt           # Frontend dependencies
└── README.md                  # Project documentation
"# SMS-Classification-Project" 
"# SMS-Classification-Project" 
"# SMS-Classification-Project" 
"# SMS-Classification-App-Project" 
