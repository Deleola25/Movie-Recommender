import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.title("🎬 Movie Recommendation System")

# --- Load dataset ---
@st.cache_data
def load_data():
    df = pd.read_csv("movie_dataset.csv")
    features = ['keywords', 'cast', 'genres', 'director']

    for feature in features:
        df[feature] = df[feature].fillna('')

    def combine_features(row):
        return row['keywords'] + " " + row['cast'] + " " + row['genres'] + " " + row['director']

    df["combined_features"] = df.apply(combine_features, axis=1)
    df["title"] = df["title"].str.lower()

    return df

df = load_data()

# --- Create Model ---
@st.cache_resource
def create_model(data):
    cv = CountVectorizer()
    count_matrix = cv.fit_transform(data["combined_features"])
    cosine_sim = cosine_similarity(count_matrix)
    return cosine_sim

cosine_sim = create_model(df)

# --- User Input ---
movie_name = st.text_input("Enter a movie name:")

if st.button("Recommend"):

    movie_name = movie_name.lower()

    if movie_name in df["title"].values:
        movie_index = df[df.title == movie_name].index[0]

        similar_movies = list(enumerate(cosine_sim[movie_index]))
        sorted_similar_movies = sorted(similar_movies, key=lambda x: x[1], reverse=True)

        st.subheader("Top 5 Recommendations:")

        for movie in sorted_similar_movies[1:6]:
            title = df.iloc[movie[0]]["title"]
            st.write("•", title.title())

    else:
        st.error("Movie not found ❌")
