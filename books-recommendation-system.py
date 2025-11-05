import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="📚 Book Recommender", layout="centered")


# -------------------------------------------
# 1️⃣ Load dataset
# -------------------------------------------
@st.cache_data
def load_data():
    # Change path to your CSV file
    csv_path = "books.csv"  # <--- put your CSV file name here
    df = pd.read_csv(csv_path)

    # Basic cleaning
    df['title'] = df['title'].fillna('')
    df['authors'] = df['authors'].fillna('')
    df['publisher'] = df['publisher'].fillna('')

    # Combine text columns
    df['text_features'] = (df['title'] + " " + df['authors'] + " " + df['publisher']).str.lower()
    return df

df = load_data()

# -------------------------------------------
# 2️⃣ Create TF-IDF and similarity matrix
# -------------------------------------------
@st.cache_resource
def compute_similarity(data):
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(data['text_features'])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    return cosine_sim

cosine_sim = compute_similarity(df)

# -------------------------------------------
# 3️⃣ Recommendation function
# -------------------------------------------
def recommend_books(title, n=5):
    title = title.lower()
    matches = df[df['title'].str.lower().str.contains(title, na=False)]

    if matches.empty:
        st.warning("❌ Book not found. Try typing a smaller keyword from the title.")
        return []

    idx = matches.index[0]
    actual_title = df.loc[idx, 'title']
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:n+1]
    book_indices = [i[0] for i in sim_scores]

    recommendations = df.iloc[book_indices][['title', 'authors']]
    return actual_title, recommendations

# -------------------------------------------
# 4️⃣ Streamlit UI
# -------------------------------------------

st.title("📚 Book Recommendation System")
st.write("Find books similar to the one you like!")

book_input = st.text_input("Enter a book title (or part of it):")

if st.button("Get Recommendations"):
    if not book_input.strip():
        st.warning("Please enter a book title.")
    else:
        result = recommend_books(book_input)
        if result:
            actual_title, recs = result
            st.success(f"Top recommendations for: **{actual_title}**")
            st.table(recs)
