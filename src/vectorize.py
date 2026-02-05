from sklearn.feature_extraction.text import TfidfVectorizer
from preprocess import clean_text

# Vectorizes text to TF-IDF format
# Vector of word frequencies
def vectorize_texts(texts):

    # preprocess the document
    # clean text 
    cleaned = [clean_text(t) for t in texts]

    # create the TF-IDF model
    vectorizer = TfidfVectorizer()

    # learns the vocab from all docs
    # converts each document into vectors
    vectors = vectorizer.fit_transform(cleaned)

    # return matrix of cleaned TF-IDF vectors
    return vectors


