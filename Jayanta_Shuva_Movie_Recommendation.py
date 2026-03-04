import pandas as pd
import numpy as np
import requests
import zipfile
import os
import difflib

# ----------------------------------------------------------------------------
# Documentation
# ----------------------------------------------------------------------------
# What it does:
# This script builds a Movie Recommendation Engine using the MovieLens 100k dataset.
# It automatically downloads the dataset if not present in the local directory.
# It uses an Item-Item Collaborative Filtering approach.
# You can input up to 5 movies. The engine will suggest up to 10 other movies.
# 
# What it doesn't do:
# It doesn't do User-User collaborative filtering or Deep Learning / Matrix Factorization.
# It doesn't handle users with 0 ratings or cold-start problems for newly added movies.
# It doesn't provide recommendations based on genres uniquely (content-based), but relies purely
# on user ratings (collaborative filtering). Over-relies on correlation which can be biased.
# 
# Algorithm & Assumptions:
# Uses Item-Item Collaborative Filtering with Pearson Correlation on a pivot table.
# Assumption 1: Users' past ratings are representative of their absolute preferences.
# Assumption 2: Movies are considered similar if they are rated similarly by the same users.
# Assumption 3: Only correlations calculated using at least 50 common ratings are considered
# valid to prevent spurious correlations between rarely rated movies.
#
# Bonus Explainability:
# For each suggested movie, it explains the recommendation by listing the movies
# from your input list that had the highest correlation with the suggested movie,
# and displays the exact similarity (Pearson correlation) score.
# ----------------------------------------------------------------------------

def download_and_extract_data():
    dataset_url = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
    zip_path = "ml-100k.zip"
    extract_folder = "ml-100k"
    
    if not os.path.exists(extract_folder):
        print("Downloading MovieLens 100k dataset...")
        try:
            response = requests.get(dataset_url)
            response.raise_for_status()
            with open(zip_path, 'wb') as f:
                f.write(response.content)
            
            print("Extracting dataset...")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(".")
            
            if os.path.exists(zip_path):
                os.remove(zip_path)
            print("Download and extraction completed successfully.")
        except Exception as e:
            print(f"Error downloading dataset: {e}")
            print("Please download manually from https://files.grouplens.org/datasets/movielens/ml-100k.zip and extract to 'ml-100k' folder.")
            exit(1)
    else:
        print("Dataset already exists locally.")

def load_data():
    print("Loading data...")
    if not os.path.exists('ml-100k/u.data') or not os.path.exists('ml-100k/u.item'):
        print("Error: ml-100k data files are missing. Please ensure the dataset was extracted correctly.")
        exit(1)
        
    # Load ratings
    # columns: user id | item id | rating | timestamp
    r_cols = ['user_id', 'item_id', 'rating', 'timestamp']
    ratings = pd.read_csv('ml-100k/u.data', sep='\t', names=r_cols, encoding='latin-1')
    
    # Load movies (items)
    m_cols = ['item_id', 'movie_title', 'release_date', 'video_release_date', 'IMDb_URL',
              'unknown', 'Action', 'Adventure', 'Animation', 'Children', 'Comedy', 'Crime',
              'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 'Horror', 'Musical', 'Mystery',
              'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western']
    movies = pd.read_csv('ml-100k/u.item', sep='|', names=m_cols, encoding='latin-1', usecols=['item_id', 'movie_title'])
    
    df = pd.merge(ratings, movies, on='item_id')
    return df, movies

def create_similarity_matrix(df):
    print("Building recommendation engine (calculating similarities)... This may take a few seconds.")
    # Create pivot table
    user_movie_ratings = df.pivot_table(index='user_id', columns='movie_title', values='rating')
    
    # Calculate item similarities using Pearson correlation
    # min_periods=50 ensures we only calculate correlation if at least 50 users rated both movies
    corr_matrix = user_movie_ratings.corr(method='pearson', min_periods=50)
    return corr_matrix, user_movie_ratings

def get_movie_input(all_movies):
    input_movies = []
    print("\n--- Movie Recommendation Engine ---")
    print("Please enter up to 5 movies you enjoy. (Type 'done' or simply press enter to finish early)")
    for i in range(5):
        user_input = input(f"Movie {i+1}: ").strip()
        if user_input.lower() == 'done' or not user_input:
            break
            
        # Match movie name
        matches = difflib.get_close_matches(user_input, all_movies, n=3, cutoff=0.5)
        if matches:
            if matches[0].lower() == user_input.lower():
                confirmed_movie = matches[0]
            else:
                print(f"Did you mean '{matches[0]}'? (y/n)")
                ans = input(">> ").lower()
                if ans == 'y':
                    confirmed_movie = matches[0]
                else:
                    if len(matches) > 1:
                        print(f"How about '{matches[1]}'? (y/n)")
                        ans2 = input(">> ").lower()
                        if ans2 == 'y':
                            confirmed_movie = matches[1]
                        else:
                            print("Skipping this input... Please try entering full movie name like 'Toy Story (1995)'")
                            continue
                    else:
                        print("Skipping this input...")
                        continue
                        
            if confirmed_movie not in input_movies:
                input_movies.append(confirmed_movie)
                print(f"Added: '{confirmed_movie}' to your favorites.")
            else:
                print("You already added this movie.")
        else:
            print("Movie not found in the database. Please try another one.")
    
    return input_movies

def generate_recommendations(input_movies, corr_matrix):
    if not input_movies:
        print("No movies were entered. Cannot generate recommendations.")
        return
        
    print(f"\nAnalyzing patterns based on {len(input_movies)} movie(s)...")
    print("Generating Top 10 Recommendations just for you...\n")
    # Series to store scores for candidate movies
    recommendation_scores = pd.Series(dtype=float)
    explainability_dict = {} # Map candidate_movie -> [(input_movie, correlation_score)]
    
    for input_movie in input_movies:
        if input_movie not in corr_matrix.columns:
            continue
            
        # Get similar movies and drop NaN
        similar_movies = corr_matrix[input_movie].dropna()
        
        # Loop through similar movies
        for candidate_movie, score in similar_movies.items():
            if candidate_movie in input_movies:
                continue # don't recommend the movies the user already input
                
            if score > 0: # Only consider positive correlations as suitable recommendations
                if candidate_movie not in recommendation_scores:
                    recommendation_scores[candidate_movie] = score
                    explainability_dict[candidate_movie] = [(input_movie, score)]
                else:
                    recommendation_scores[candidate_movie] += score
                    explainability_dict[candidate_movie].append((input_movie, score))
                    
    # Sort and get top 10
    top_10 = recommendation_scores.sort_values(ascending=False).head(10)
    
    if top_10.empty:
        print("Sorry, no good recommendations could be found based on those movies.")
        return
        
    # Print results
    print("====================================")
    print("      TOP 10 RECOMMENDATIONS")
    print("====================================")
    rank = 1
    for recommended_movie, total_score in top_10.items():
        print(f"{rank}. {recommended_movie}")
        # Explainability
        reasons = explainability_dict[recommended_movie]
        # Sort reasons by highest score
        reasons.sort(key=lambda x: x[1], reverse=True)
        reason_strs = []
        for input_movie, score in reasons[:2]: # Show up to top 2 reasons
            reason_strs.append(f"highly correlated with your favorite '{input_movie}' (similarity score: {score:.2f})")
        print(f"   ► Why? It was {' and '.join(reason_strs)}.")
        print()
        rank += 1
        
if __name__ == "__main__":
    # 1. Download data
    download_and_extract_data()
    
    # 2. Load data
    df, movies = load_data()
    all_movie_titles = movies['movie_title'].dropna().unique().tolist()
    
    # 3. Create model similarity mapping
    corr_matrix, _ = create_similarity_matrix(df)
    
    # 4. Get input from user and recommend
    inputted = get_movie_input(all_movie_titles)
    generate_recommendations(inputted, corr_matrix)
