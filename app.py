import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
movies = pd.read_csv("movies.csv")

# Select required columns
movies = movies[['title', 'genres']]

# Fill missing values
movies['genres'] = movies['genres'].fillna('')

# Convert genres into vectors
cv = CountVectorizer(stop_words='english')

vectors = cv.fit_transform(movies['genres'])

# Similarity matrix
similarity = cosine_similarity(vectors)

# Recommendation function
def recommend(movie_name):

    movie_name = movie_name.lower()

    matches = movies[movies['title'].str.lower().str.contains(movie_name)]

    if matches.empty:
        print("Movie not found!")
        return

    movie_index = matches.index[0]

    distances = similarity[movie_index]

    movie_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    print(f"\nRecommended movies for '{movies.iloc[movie_index].title}':\n")

    for movie in movie_list:
        print(movies.iloc[movie[0]].title)

# User input
movie_name = input("Enter movie name: ")

recommend(movie_name)