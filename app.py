import pickle

# Load model & vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Take user input
text = input("Enter your sentence: ")

# Convert text
text_vector = vectorizer.transform([text])

# Predict
prediction = model.predict(text_vector)

print("Sentiment:", prediction[0])