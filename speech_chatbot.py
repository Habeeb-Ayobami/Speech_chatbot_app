import nltk
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import warnings
import streamlit as st
import numpy as np
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import string
import speech_recognition as sr
import time

warnings.filterwarnings('ignore')
lemmatizer = nltk.stem.WordNetLemmatizer()

# Download required NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt_tab', quiet=True)

# Load and preprocess data
@st.cache_data
def load_data():
    data = pd.read_csv('Samsung Dialog.txt', sep=':', header=None)
    
    cust = data.loc[data[0] == 'Customer']
    sales = data.loc[data[0] == 'Sales Agent']
    
    sales = sales[1].reset_index(drop=True)
    cust = cust[1].reset_index(drop=True)
    
    new_data = pd.DataFrame()
    new_data['Question'] = cust
    new_data['Answer'] = sales
    
    return new_data

# Define text preprocessing function
def preprocess_text(text):
    sentences = nltk.sent_tokenize(text)
    preprocessed_sentences = []
    
    for sentence in sentences:
        tokens = [lemmatizer.lemmatize(word.lower()) 
                 for word in nltk.word_tokenize(sentence) 
                 if word.isalnum()]
        preprocessed_sentence = ' '.join(tokens)
        preprocessed_sentences.append(preprocessed_sentence)
    
    return ' '.join(preprocessed_sentences)

# Speech recognition function
def transcribe_speech():
    r = sr.Recognizer()
    
    try:
        with sr.Microphone() as source:
            with st.spinner('Silence please, calibrating background noise...'):
                time.sleep(1)
            
            r.adjust_for_ambient_noise(source, duration=1)
            st.info("🎤 Speak now...")
            
            audio_text = r.listen(source, timeout=5)
            
            with st.spinner('Transcribing your voice to text...'):
                time.sleep(1)
            
            text = r.recognize_google(audio_text)
            return text
    except sr.WaitTimeoutError:
        return "Timeout: No speech detected."
    except sr.UnknownValueError:
        return "Sorry, I could not understand the audio."
    except sr.RequestError:
        return "Sorry, there was an error with the speech recognition service."
    except Exception as e:
        return f"Error: {str(e)}"

# Chatbot response function
def get_chatbot_response(user_input, new_data, tfidf_vectorizer, corpus, 
                         bot_greeting, bot_farewell, human_greeting, human_exit):
    user_input_lower = user_input.lower()
    
    # Check for greetings
    if user_input_lower in human_greeting:
        return random.choice(bot_greeting)
    
    # Check for exit phrases
    elif user_input_lower in human_exit:
        return random.choice(bot_farewell)
    
    # Process query
    else:
        pro_user_input = preprocess_text(user_input)
        vect_user = tfidf_vectorizer.transform([pro_user_input])
        similarity_scores = cosine_similarity(vect_user, corpus)
        most_similar_index = np.argmax(similarity_scores)
        
        # Check if similarity is too low
        max_similarity = np.max(similarity_scores)
        if max_similarity < 0.1:
            return "I'm sorry, I don't have information about that. Could you please rephrase your question?"
        
        return new_data['Answer'].iloc[most_similar_index]

# Main application
def main():
    st.markdown("<h1 style='color: #0C2D57; text-align: center; font-family: geneva'>🤖 SPEECH-ENABLED CHATBOT</h1>", 
                unsafe_allow_html=True)
    st.markdown("<h4 style='margin: -30px; color: #F11A7B; text-align: center; font-family: cursive'>Built By Mosaku Habeeb</h4>", 
                unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Project information
    st.header('📋 Project Background', divider=True)
    st.write("""
    A speech-enabled organizational chatbot that uses Natural Language Processing (NLP) 
    to process company FAQs and provide answers. Now with voice input capability!
    
    **Features:**
    - 💬 Text-based chat interface
    - 🎤 Voice input using speech recognition
    - 🤖 Intelligent response matching using TF-IDF and cosine similarity
    """)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Load data and initialize models
    try:
        new_data = load_data()
        
        # Preprocess questions
        new_data['tokenized Questions'] = new_data['Question'].apply(preprocess_text)
        xtrain = new_data['tokenized Questions'].to_list()
        
        # Vectorize corpus
        tfidf_vectorizer = TfidfVectorizer()
        corpus = tfidf_vectorizer.fit_transform(xtrain)
        
        # Bot responses
        bot_greeting = [
            'Hello User! Do you have any questions?',
            'Hey you! Tell me what you want',
            'I am like a genie in a bottle. Hit me with your question.',
            'Hi! How can I help you today?'
        ]
        
        bot_farewell = [
            'Thanks for your usage... bye.',
            'I hope you had a good experience.',
            'Have a great day and keep enjoying Samsung.'
        ]
        
        human_greeting = ['hi', 'hello', 'good day', 'hey', 'hola']
        human_exit = ['thank you', 'thanks', 'bye bye', 'goodbye', 'quit']
        
        # Create two columns for layout
        col1, col2 = st.columns([2, 1])
        
        with col2:
            st.image('downloadBOt.jpeg', use_column_width=True)
        
        with col1:
            st.subheader("💬 Chat Interface")
            
            # Input method selection
            input_method = st.radio(
                "Choose input method:",
                ["Text", "Voice"],
                horizontal=True
            )
            
            user_input = None
            
            if input_method == "Text":
                # Text input
                user_input = st.chat_input('Type your question here...')
                
            else:
                # Voice input
                st.write("Click the button below to speak:")
                if st.button("🎤 Start Recording", type="primary"):
                    user_input = transcribe_speech()
                    if user_input and not user_input.startswith(("Error", "Sorry", "Timeout")):
                        st.success(f"You said: **{user_input}**")
                    else:
                        st.error(user_input)
                        user_input = None
            
            # Process user input
            if user_input:
                # Display user message
                with st.chat_message("user"):
                    st.write(user_input)
                
                # Get and display bot response
                bot_response = get_chatbot_response(
                    user_input, new_data, tfidf_vectorizer, corpus,
                    bot_greeting, bot_farewell, human_greeting, human_exit
                )
                
                with st.chat_message("assistant"):
                    st.write(bot_response)
        
        # Conversation history in session state
        if 'conversation_history' not in st.session_state:
            st.session_state.conversation_history = []
        
        if user_input:
            st.session_state.conversation_history.append({
                'user': user_input,
                'bot': bot_response
            })
        
        # Display conversation history
        if st.session_state.conversation_history:
            with st.expander("📜 Conversation History"):
                for i, exchange in enumerate(st.session_state.conversation_history[-5:]):
                    st.write(f"**You:** {exchange['user']}")
                    st.write(f"**Bot:** {exchange['bot']}")
                    st.divider()
    
    except FileNotFoundError:
        st.error("⚠️ Error: 'Samsung Dialog.txt' file not found. Please ensure the file is in the same directory.")
    except Exception as e:
        st.error(f"⚠️ An error occurred: {str(e)}")

if __name__ == "__main__":
    main()