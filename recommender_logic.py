import pandas as pd
import numpy as np
import pickle
import ast

# --- 1. Load Assets ---

# --- 1. Load Assets ---

try:
    titles_df = pd.read_csv('titles.csv')
    users_df = pd.read_csv('users.csv')
    
    # --- FIX: Convert the 'history' column from string (e.g., "[1, 2, 3]") to list ---
    # This is the crucial step to resolve the TypeError
    users_df['history'] = users_df['history'].apply(ast.literal_eval)
    # --------------------------------------------------------------------------------
    
    with open('model_data.pkl', 'rb') as f:
        model_data = pickle.load(f)
    
    COSINE_SIM = model_data['cosine_sim']
    TITLE_INDICES = model_data['indices']
    
except FileNotFoundError:
    print("Error: titles.csv or model_data.pkl not found. Run data_setup.py first.")
    exit()

# --- 2. Content-Based Recommendation (Metadata-based) ---

def content_based_recs(title_id, top_n=10):
    """Recommends titles based on similarity of their metadata."""
    if title_id not in TITLE_INDICES:
        return []
        
    idx = TITLE_INDICES[title_id]
    sim_scores = list(enumerate(COSINE_SIM[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:top_n+1]  # Exclude itself
    
    # Get the final score and the title ID
    results = []
    for i, score in sim_scores:
        results.append({
            'title_id': titles_df.iloc[i]['title_id'],
            'score': score
        })
    return results

# --- 3. Collaborative Filtering Recommendation (History-based) ---

def collaborative_recs(user_id, top_n=10):
    """Simulates collaborative filtering by prioritizing items similar users have viewed."""
    user = users_df[users_df['user_id'] == user_id].iloc[0]
    user_history_ids = user['history']
    
    # Simple logic: prioritize the genre most frequent in the user's history
    # For a real project, this would be a complex Matrix Factorization model.
    if not user_history_ids:
        # Default to highest rated Sci-Fi if no history
        return titles_df[titles_df['genre'] == 'Sci-Fi'].nlargest(top_n, 'imdb_rating')[['title_id']].to_dict('records')
        
    # Get the genres of the user's history
    history_genres = titles_df[titles_df['title_id'].isin(user_history_ids)]['genre'].mode()
    
    if history_genres.empty:
        return []

    # Get the most common genre
    target_genre = history_genres.iloc[0]
    
    # Recommend the highest rated titles in that genre *not* in history
    recommendations = titles_df[
        (titles_df['genre'] == target_genre) & 
        (~titles_df['title_id'].isin(user_history_ids))
    ].nlargest(top_n, 'imdb_rating')
    
    # Simple score: use the title's user rating as a proxy for collaborative score
    results = []
    for _, row in recommendations.iterrows():
        results.append({
            'title_id': row['title_id'],
            'score': row['user_rating'] / 5.0  # Normalize to 0-1 range
        })
    return results

# --- 4. Hybrid Recommendation (Combining Scores) ---

def get_hybrid_recommendations(user_id, viewed_title_id, cb_weight=0.6, cf_weight=0.4, top_n=10):
    """Combines Content-Based and Collaborative Filtering scores."""
    
    # 1. Get initial recommendation lists
    cb_recs = content_based_recs(viewed_title_id, top_n * 2)
    cf_recs = collaborative_recs(user_id, top_n * 2)

    # 2. Combine scores into a dictionary
    combined_scores = {}

    # Apply Content-Based scores
    for rec in cb_recs:
        combined_scores[rec['title_id']] = rec['score'] * cb_weight

    # Apply Collaborative scores (Additive model for simplicity)
    for rec in cf_recs:
        current_score = combined_scores.get(rec['title_id'], 0)
        combined_scores[rec['title_id']] = current_score + (rec['score'] * cf_weight)

    # 3. Final Ranking and Filtering
    final_recs = sorted(
        combined_scores.items(), 
        key=lambda item: item[1], 
        reverse=True
    )
    
    # Convert to final list of titles
    final_list = []
    for title_id, score in final_recs:
        # Prevent recommending the item the user just viewed
        if title_id != viewed_title_id:
            title_details = titles_df[titles_df['title_id'] == title_id].iloc[0]
            final_list.append({
                'id': title_id,
                'title': title_details['title'],
                'genre': title_details['genre'],
                'imdb_rating': title_details['imdb_rating'],
                'hybrid_score': round(score, 4)
            })

    return final_list[:top_n]