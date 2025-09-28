import streamlit as st
import pandas as pd
from recommender_logic import titles_df, users_df, get_hybrid_recommendations

# --- Load Data for UI ---
# Load only the necessary user info for the selection box
user_options = users_df[['user_id', 'age', 'interest']].to_dict('records')
user_map = {f"User {u['user_id']} (Age: {u['age']}, Interest: {u['interest']})": u['user_id'] for u in user_options}

# Load titles for the selection box
title_options = titles_df[['title_id', 'title', 'imdb_rating']].to_dict('records')
title_map = {f"{t['title']} (ID: {t['title_id']})": t['title_id'] for t in title_options}

# --- Streamlit UI ---

st.set_page_config(layout="wide", page_title="Hybrid Recommender Engine")
st.title("🎬 Hybrid Movie/Title Recommendation Engine")
st.markdown("A demonstration of a system combining **Content-Based** and **Collaborative Filtering** methods.")
st.markdown("---")

# --- User Input Section ---
st.header("1. Select Context")

col1, col2 = st.columns(2)

with col1:
    user_selection = st.selectbox(
        "Select User Profile (Simulating User Details & History):",
        options=list(user_map.keys())
    )
    selected_user_id = user_map[user_selection]
    
    # Display the selected user's history
    history = users_df[users_df['user_id'] == selected_user_id]['history'].iloc[0]
    history_titles = titles_df[titles_df['title_id'].isin(history)]['title'].tolist()
    st.info(f"**Previous Views/Purchases:** {', '.join(history_titles) or 'None (Cold Start)'}")

with col2:
    title_selection = st.selectbox(
        "Simulate User Viewing This Title (Content-Based Seed):",
        options=list(title_map.keys())
    )
    selected_title_id = title_map[title_selection]
    
    # Display the selected title's metadata
    title_meta = titles_df[titles_df['title_id'] == selected_title_id].iloc[0]
    st.info(f"**Title Metadata:** Genre: {title_meta['genre']}, IMDb: {title_meta['imdb_rating']}")

st.markdown("---")

# --- Recommendation Generation ---
st.header("2. Generate Hybrid Recommendations")

if st.button("RUN HYBRID RECOMMENDATION ENGINE", type="primary"):
    with st.spinner("Running Content-Based and Collaborative Models..."):
        # Run the core logic from recommender_logic.py
        recommendations = get_hybrid_recommendations(selected_user_id, selected_title_id, top_n=10)

    st.success("✅ Recommendations Generated!")
    st.markdown(f"### Top 10 Personalized Recommendations")
    
    if recommendations:
        # Convert to DataFrame for a clean table display
        recs_df = pd.DataFrame(recommendations)
        recs_df.index = recs_df.index + 1
        
        # Style the DataFrame to highlight the core score
        st.dataframe(
            recs_df.style.background_gradient(cmap='viridis', subset=['hybrid_score']),
            use_container_width=True,
            column_config={
                "id": "Title ID",
                "title": "Recommended Title",
                "genre": "Genre",
                "imdb_rating": "IMDb Rating",
                "hybrid_score": st.column_config.ProgressColumn(
                    "Hybrid Score (0-1)",
                    format="%.4f",
                    min_value=0,
                    max_value=recs_df['hybrid_score'].max() * 1.1 
                )
            }
        )
    else:
        st.warning("No recommendations could be generated for this combination.")