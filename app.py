import streamlit as st
import joblib
import re

# Load the pre-trained model :) --

@st.cache_resource
def load_model():
    return joblib.load('hate_speech_model.pkl')

pipeline = load_model()

def clean_text(text):
    #describing the stopwords here 
    
    MANUAL_STOPWORDS = {
        'a', 'an', 'the', 'in', 'on', 'at', 'for', 'to', 'of', 'with', 'by',
        'is', 'are', 'was', 'were', 'am', 'be', 'been', 'being',
        'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves',
        'you', 'your', 'yours', 'yourself', 'yourselves',
        'he', 'him', 'his', 'himself', 'she', 'her', 'hers', 'herself',
        'it', 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves',
        'what', 'which', 'who', 'whom', 'this', 'that', 'these', 'those',
        'do', 'does', 'did', 'doing', 'have', 'has', 'had', 'having',
        'and', 'but', 'if', 'or', 'because', 'as', 'until', 'while',
        'about', 'against', 'between', 'into', 'through', 'during', 'before', 'after',
        'above', 'below', 'from', 'up', 'down', 'out', 'over', 'under', 'again',
        'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how',
        'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such',
        'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very',
        's', 't', 'can', 'will', 'just', 'don', 'should', 'now',
        # --- Custom Additions ---
        'jew', 'jews', 'indian', 'indians', 'muslim', 'muslims', 
        'white', 'black', 'christian', 'christians', 'chinese'
    }
    
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    #removing all digit and numbers
    text = re.sub(r'\d+', '', text)
    #remving punctuations and special characters
    text = re.sub(r'[^\w\s]', '', text)
    #spliting text into indiv. words
    words = text.split()
    #remove stop words by filtering out the stopwords from the words set
    words = [word for word in words if word not in MANUAL_STOPWORDS ]
    #joining the words back into a single string
    text = ' '.join(words)
    #replace multiple spaces with a single space
    text = re.sub(r'\s+', ' ', text).strip()
    return text

#building the interface
st.title("Hate Speech Detection")
st.write("Prototype Version v --V1.0")
st.write("This detects toxic comments using a bias-mitigated Logistic Regression model.")

user_input = st.text_area("Enter Your comment here:", height=100)

if st.button("Analyze"):
    if user_input.strip() == "":
        st.warning("Please enter a comment to analyze.")
    else:
        cleaned_input = clean_text(user_input)
        prediction = pipeline.predict([cleaned_input])[0]
        probs = pipeline.predict_proba([cleaned_input])[0]
        confidence = probs[prediction]
        
        st.divider()
        if prediction == 1:
            st.error(f"Hate Speech Detected with {confidence*100:.2f}% confidence.")
        else:
            st.success(f"No Hate Speech Detected with {confidence*100:.2f}% confidence.")
