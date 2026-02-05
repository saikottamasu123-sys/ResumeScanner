import os
from vectorize import vectorize_texts
from similarity import compute_similarity

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "data")
RESUME_DIR = os.path.join(DATA_DIR, "resumes")
JOB_DESC_PATH = os.path.join(DATA_DIR, "job_description.txt")

def load_files(folder):
    texts = []
    filenames = []
    for fname in os.listdir(folder):
        with open(os.path.join(folder, fname), "r", encoding="utf-8") as f:
            texts.append(f.read())
            filenames.append(fname)
    return texts, filenames

def main():
    resumes, resume_names = load_files(RESUME_DIR)

    with open(JOB_DESC_PATH, "r", encoding="utf-8") as f:
        job_desc = f.read()

    all_texts = resumes + [job_desc]
    vectors = vectorize_texts(all_texts)

    resume_vectors = vectors[:-1]
    jd_vector = vectors[-1]

    scores = compute_similarity(resume_vectors, jd_vector)

    ranked = sorted(zip(resume_names, scores), key=lambda x: x[1], reverse=True)

    print("\nResume Match Rankings:\n")
    for name, score in ranked:
        print(f"{name}: {score:.3f}")

if __name__ == "__main__":
    main()
