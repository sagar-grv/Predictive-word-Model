import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import nltk
from nltk.tokenize import word_tokenize
from collections import Counter
import gradio as gr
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

def load_data(filepath):
    print(f"Loading data from {filepath}...")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Data file not found: {filepath}")
    with open(filepath, 'r', encoding='utf-8') as f:
        text = f.read().lower()
    return text

def build_vocab(text):
    print("Tokenizing text...")
    tokens = word_tokenize(text)
    print(f"Total Tokens: {len(tokens)}")
    
    word_counts = Counter(tokens)
    vocab = sorted(word_counts, key=word_counts.get, reverse=True)
    
    word2idx = {word: idx for idx, word in enumerate(vocab)}
    idx2word = {idx: word for word, idx in word2idx.items()}
    
    return tokens, word2idx, idx2word, len(vocab)

def prepare_data(tokens, sequence_length, word2idx):
    print("Preparing sequences...")
    data = []
    # optimize loop slightly for large lists
    length = len(tokens)
    for i in range(length - sequence_length):
        input_seq = tokens[i:i + sequence_length - 1]
        target = tokens[i + sequence_length - 1]
        data.append((input_seq, target))
    
    def encode(seq): return [word2idx[word] for word in seq]
    
    # Check if we should convert all at once or lazily. 
    # For now, following notebook style but keeping it simple.
    # To save memory/time on startup, we might regenerate this only if training is needed.
    return data, encode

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

def train_model(model, data, encode, word2idx, epochs=20):
    print("Starting training...")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    
    # Pre-encode data for training efficiency
    # Random shuffle and limit as per notebook for speed? 
    # Notebook used: for input_seq, target in encoded_data[:10000]:
    # We will replicate that behavior for consistency and speed.
    
    print("Encoding data for training (subset)...")
    encoded_data = []
    # Use a subset of data if it's huge, or full data if we have time. 
    # The notebook limited to 10000 samples per epoch loop explicitly.
    # We will encode all first, then shuffle and slice in the loop.
    
    for input_seq, target in data:
         encoded_data.append((torch.tensor(encode(input_seq)), torch.tensor(word2idx[target])))
    
    for epoch in range(epochs):
        total_loss = 0
        random.shuffle(encoded_data)
        
        # Notebook limited to 10000 for speed
        subset = encoded_data[:10000] 
        
        for input_seq, target in subset:
            input_seq = input_seq.unsqueeze(0)
            output = model(input_seq)
            loss = criterion(output, target.unsqueeze(0))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")
    
    return model

def main():
    # 1. Load Data
    try:
        text = load_data(DATA_FILE)
    except FileNotFoundError as e:
        print(e)
        return

    # 2. Build Vocab
    tokens, word2idx, idx2word, vocab_size = build_vocab(text)
    
    # 3. Initialize Model
    model = PredictiveKeyboard(vocab_size, EMBED_DIM, HIDDEN_DIM)
    
    # 4. Check for existing weights
    if os.path.exists(MODEL_PATH):
        print(f"Loading existing model from {MODEL_PATH}")
        model.load_state_dict(torch.load(MODEL_PATH))
    else:
        print("No existing model found. Training new model...")
        raw_data, encode = prepare_data(tokens, SEQUENCE_LENGTH, word2idx)
        train_model(model, raw_data, encode, word2idx, EPOCHS)
        torch.save(model.state_dict(), MODEL_PATH)
        print(f"Model saved to {MODEL_PATH}")
        
        # We need the encode function for prediction too
        global _encode_ref 
        _encode_ref = encode

    # Helper for prediction (need to recreate encode if we didn't train)
    if 'encode' not in locals():
        def encode(seq): return [word2idx.get(word, 0) for word in seq] # handling OOV roughly

    def suggest_next_words(model, text_prompt, top_k=3):
        model.eval()
        tokens_p = word_tokenize(text_prompt.lower())
        if len(tokens_p) < SEQUENCE_LENGTH - 1:
            return [f"Input should be at least {SEQUENCE_LENGTH - 1} words long."]

        input_seq = tokens_p[-(SEQUENCE_LENGTH - 1):]
        # Robust encoding handling unknown words
        encoded_seq = [word2idx.get(word, 0) for word in input_seq] 
        input_tensor = torch.tensor(encoded_seq).unsqueeze(0)

        with torch.no_grad():
            output = model(input_tensor)
            probs = F.softmax(output, dim=1).squeeze()
            top_indices = torch.topk(probs, top_k).indices.tolist()

        return [idx2word[idx] for idx in top_indices]

    def predict_next_words_gradio(text_prompt):
        try:
            suggestions = suggest_next_words(model, text_prompt)
            return ", ".join(suggestions)
        except Exception as e:
            return f"Error: {str(e)}"

    # 5. Launch Gradio
    print("Launching Gradio Interface...")
    iface = gr.Interface(
        fn=predict_next_words_gradio,
        inputs=gr.Textbox(lines=2, placeholder=f"Type at least {SEQUENCE_LENGTH-1} words..."),
        outputs="text",
        title="Predictive Keyboard",
        description="Enter a sequence of words and get suggestions for the next word."
    )
    iface.launch(share=False)

if __name__ == "__main__":
    main()
