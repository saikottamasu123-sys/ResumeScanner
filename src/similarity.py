from sklearn.metrics.pairwise import cosine_similarity

# Computes similarity between resume vectors and 
# job description vector
def compute_similarity(resume_vectors, jd_vector):

    # Get matrix 
    scores = cosine_similarity(resume_vectors, jd_vector)

    # Flatten matrix to 1D vector
    return scores.flatten()