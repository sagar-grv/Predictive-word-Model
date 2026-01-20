import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import nltk
from nltk.tokenize import word_tokenize
from collections import Counter
import os
import random

# Ensure NLTK data is downloaded
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

# Configuration
SEQUENCE_LENGTH = 4
EMBED_DIM = 64
HIDDEN_DIM = 128
LR = 0.005
EPOCHS = 20
MODEL_PATH = 'predictive_keyboard_model.pth'
DATA_FILE = 'sherlock-holm.es_stories_plain-text_advs.txt'

class PredictiveKeyboard(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=128):
        super(PredictiveKeyboard, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        x = self.embedding(x)
        output, _ = self.lstm(x)
        output = self.fc(output[:, -1, :])  # last LSTM output
        return output

@st.cache_resource
def load_and_prepare_data(filepath):
    """
    Loads data, builds vocabulary, and returns necessary components.
    Cached to avoid reloading on every interaction.
    """
    if not os.path.exists(filepath):
        st.error(f"Data file not found: {filepath}")
        return None, None, None, None

    with open(filepath, 'r', encoding='utf-8') as f:
        text = f.read().lower()

    tokens = word_tokenize(text)
    word_counts = Counter(tokens)
    vocab = sorted(word_counts, key=word_counts.get, reverse=True)
    
    word2idx = {word: idx for idx, word in enumerate(vocab)}
    idx2word = {idx: word for word, idx in word2idx.items()}
    vocab_size = len(vocab)
    
    return tokens, word2idx, idx2word, vocab_size

@st.cache_resource
def load_model(vocab_size, model_path, _tokens, _word2idx):
    """
    Loads the model, training it if necessary.
    Cached to avoid reloading/retraining.
    """
    model = PredictiveKeyboard(vocab_size, EMBED_DIM, HIDDEN_DIM)
    
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path))
        model.eval()
    else:
        st.info("Training new model... This might take a minute.")
        # Prepare data for training
        data = []
        for i in range(len(_tokens) - SEQUENCE_LENGTH):
            input_seq = _tokens[i:i + SEQUENCE_LENGTH - 1]
            target = _tokens[i + SEQUENCE_LENGTH - 1]
            data.append((input_seq, target))
            
        def encode(seq): return [_word2idx[word] for word in seq]
        
        encoded_data = []
        for input_seq, target in data:
             encoded_data.append((torch.tensor(encode(input_seq)), torch.tensor(_word2idx[target])))
        
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for epoch in range(EPOCHS):
            total_loss = 0
            random.shuffle(encoded_data)
            subset = encoded_data[:10000]
            
            for input_seq, target in subset:
                input_seq = input_seq.unsqueeze(0)
                output = model(input_seq)
                loss = criterion(output, target.unsqueeze(0))

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            
            progress = (epoch + 1) / EPOCHS
            progress_bar.progress(progress)
            status_text.text(f"Epoch {epoch+1}/{EPOCHS}, Loss: {total_loss:.4f}")
            
        torch.save(model.state_dict(), model_path)
        st.success(f"Model saved to {model_path}")
        model.eval()
        
    return model

def suggest_next_words(model, text_prompt, word2idx, idx2word, top_k=3):
    tokens_p = word_tokenize(text_prompt.lower())
    if len(tokens_p) < SEQUENCE_LENGTH - 1:
         return [f"Please enter at least {SEQUENCE_LENGTH - 1} words."]

    input_seq = tokens_p[-(SEQUENCE_LENGTH - 1):]
    # Robust encoding handling OOV
    encoded_seq = [word2idx.get(word, 0) for word in input_seq] 
    input_tensor = torch.tensor(encoded_seq).unsqueeze(0)

    with torch.no_grad():
        output = model(input_tensor)
        probs = F.softmax(output, dim=1).squeeze()
        top_indices = torch.topk(probs, top_k).indices.tolist()

    return [idx2word[idx] for idx in top_indices]


# --- Streamlit App UI ---
st.title("Predictive Keyboard Model")
st.write("Enter a sequence of words to get suggestions for the next word.")

# Load resources
tokens, word2idx, idx2word, vocab_size = load_and_prepare_data(DATA_FILE)

if tokens and word2idx:
    model = load_model(vocab_size, MODEL_PATH, tokens, word2idx)

    # Input
    user_input = st.text_input("Input Text", placeholder=f"Type at least {SEQUENCE_LENGTH-1} words (e.g., 'i love my')...")

    if user_input:
        suggestions = suggest_next_words(model, user_input, word2idx, idx2word)
        
        st.subheader("Suggestions:")
        cols = st.columns(len(suggestions))
        for i, word in enumerate(suggestions):
            with cols[i]:
                st.info(word)
else:
    st.error("Could not load data. Please check if the text file exists.")
