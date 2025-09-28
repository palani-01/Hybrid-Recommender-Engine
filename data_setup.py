import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import random

def create_mock_data():
    """Generates a synthetic dataset for movie/title recommendations."""
    np.random.seed(42)
    N = 100 # Number of mock titles
    
    # 1. Title Metadata (Features)
    df = pd.DataFrame({
        'title_id': [i + 1 for i in range(N)],
        'title': [f'Movie {i+1} - ' + random.choice(['Drama', 'Action', 'Comedy', 'Sci-Fi']) for i in range(N)],
        'genre': np.random.choice(['Action', 'Comedy', 'Drama', 'Sci-Fi', 'Thriller'], N),
        'category': np.random.choice(['Movie', 'Series'], N),
        'release_year': np.random.randint(1990, 2024, N),
        'imdb_rating': np.round(np.random.uniform(5.0, 9.5, N), 1),
        'user_rating': np.round(np.random.uniform(3.0, 5.0, N), 1),
        'age_group': np.random.choice(['G', 'PG', 'PG-13', 'R'], N),
        'description': [f"A thrilling adventure about {random.choice(['space travel', 'a lost treasure', 'a detective'])}." for i in range(N)]
    })
    
    # Create the combined feature text for Content-Based Filtering
    def combine_features(row):
        return f"{row['title']} {row['genre']} {row['category']} {row['description']}"
    df['combined_features'] = df.apply(combine_features, axis=1)

    # 2. User Data (Used to simulate interest and history)
    user_data = pd.DataFrame({
        'user_id': [1, 2, 3, 4, 5],
        'age': np.random.randint(18, 50, 5),
        'interest': np.random.choice(['Action', 'Comedy', 'Drama', 'Sci-Fi'], 5),
        # Simulating previous purchases/views using title_ids
        'history': [
            [1, 2, 3, 4, 5],         # User 1: Action-focused history
            [50, 51, 52],           # User 2: Comedy-focused history
            [90, 91, 92, 93, 94],   # User 3: Drama/Sci-Fi history
            [],
            []
        ]
    })
    
    # Save the dataframes
    df.to_csv('titles.csv', index=False)
    user_data.to_csv('users.csv', index=False)
    
    return df, user_data

def generate_and_save_model(df):
    """Generates the Content-Based (TF-IDF/Cosine Similarity) model."""
    print("Generating TF-IDF Matrix...")
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df['combined_features'])
    
    print("Generating Cosine Similarity Matrix...")
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

    # Save the similarity matrix and the title-to-index mapping
    with open('model_data.pkl', 'wb') as f:
        pickle.dump({
            'cosine_sim': cosine_sim,
            'indices': pd.Series(df.index, index=df['title_id']).to_dict()
        }, f)
    
    print("\n✅ Data and Model Setup Complete.")

if __name__ == '__main__':
    print("--- Starting Data and Model Setup ---")
    titles_df, users_df = create_mock_data()
    print("Titles and Users data saved to CSV.")
    
    generate_and_save_model(titles_df)