🎬 Movie Recommendation System (Streamlit App)

This is a simple and interactive Movie Recommendation Web App built with Streamlit and Scikit-learn.

The app recommends 5 similar movies based on content similarity using:

Keywords

Cast

Genres

Director

It uses Natural Language Processing (NLP) and Cosine Similarity to find related movies.

🚀 How It Works

The dataset (movie_dataset.csv) is loaded.

Important features (keywords, cast, genres, director) are combined into one column.

CountVectorizer converts text into numerical form.

Cosine Similarity calculates similarity between movies.

When a user enters a movie name, the app:

Finds that movie

Calculates similarity scores

Returns the top 5 most similar movies

🛠 Technologies Used

Python

Streamlit

Pandas

Scikit-learn