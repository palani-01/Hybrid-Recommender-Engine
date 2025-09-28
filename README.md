# Hybrid Recommendation Engine Project (Streamlit UI)

This project implements a hybrid recommendation system for a movie/title catalog, combining two main approaches:

1.  **Content-Based Filtering (Item-to-Item):** Recommends titles based on their metadata (Genre, Title, Rating) using TF-IDF and Cosine Similarity.
2.  **User-Based Collaborative Filtering (Simulated):** Recommends titles based on the viewing history of a similar simulated user.

The Streamlit UI allows for easy interaction to demonstrate how the system generates personalized recommendations based on the combined score.

### Setup Instructions

1.  **Clone the Repository:**
    `git clone <your-repo-url>`
    `cd hybrid-recommender-project`

2.  **Install Dependencies:**
    `pip install -r requirements.txt`

3.  **Generate Data and Model:**
    Run the setup script to create the mock data and the core similarity matrix. This must be run once before starting the app.
    `python data_setup.py`

4.  **Run the Streamlit App:**
    `streamlit run app.py`

5.  **Access the App:**
    The application will open in your browser, typically at `http://localhost:8501`.