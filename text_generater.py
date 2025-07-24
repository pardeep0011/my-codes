# Text Generator using LSTM - Jupyter Notebook Format

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
import random

# Step 1: Sample Corpus (You can replace this with custom topic-based data)
data = """
Artificial Intelligence is transforming the world. 
Machine learning allows systems to learn from data. 
Neural networks mimic the structure of the human brain. 
Deep learning improves with more layers and data. 
ChatGPT can generate human-like conversations. 
Natural Language Processing is a core part of AI. 
"""

# Step 2: Tokenize the Text
tokenizer = Tokenizer()
corpus = data.lower().split("\n")
tokenizer.fit_on_texts(corpus)
total_words = len(tokenizer.word_index) + 1

# Step 3: Create input sequences
input_sequences = []
for line in corpus:
    token_list = tokenizer.texts_to_sequences([line])[0]
    for i in range(2, len(token_list) + 1):
        n_gram_seq = token_list[:i]
        input_sequences.append(n_gram_seq)

# Step 4: Pad sequences and split into input and label
max_len = max(len(x) for x in input_sequences)
input_sequences = np.array(pad_sequences(input_sequences, maxlen=max_len, padding='pre'))
X = input_sequences[:, :-1]
y = tf.keras.utils.to_categorical(input_sequences[:, -1], num_classes=total_words)

# Step 5: Build the Model
model = Sequential()
model.add(Embedding(total_words, 64, input_length=max_len - 1))
model.add(LSTM(100))
model.add(Dense(total_words, activation='softmax'))
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# Step 6: Train the Model
model.fit(X, y, epochs=200, verbose=0)

# Step 7: Generate Text
def generate_text(seed_text, next_words=20):
    for _ in range(next_words):
        token_list = tokenizer.texts_to_sequences([seed_text])[0]
        token_list = pad_sequences([token_list], maxlen=max_len - 1, padding='pre')
        predicted = model.predict(token_list, verbose=0)
        predicted_word_index = np.argmax(predicted)
        output_word = tokenizer.index_word.get(predicted_word_index, '')
        if output_word == '':
            break
        seed_text += " " + output_word
    return seed_text

# Step 8: Try it Out!
user_prompt = "machine learning"
print("Generated Text:\n", generate_text(user_prompt, next_words=30))
