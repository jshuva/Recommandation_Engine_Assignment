# Movie Recommendation Engine

This is a Movie Recommendation Engine I built using the MovieLens 100k dataset. It utilizes an Item-Item Collaborative Filtering approach to suggest movies based on my personal favorites.

## Author
* **First Name:** Jayanta Sarker
* **Last Name:** Shuva
* **A Number:** A00493308

## Overview

### What it does:
* Automatically downloads and extracts the `ml-100k` dataset if it is not found locally.
* Uses an **Item-Item Collaborative Filtering** algorithm utilizing Pearson Correlation.
* Prompts me to input up to 5 of my favorite movies.
* Includes intelligent fuzzy matching in case I typo a movie name.
* Recommends up to 10 undiscovered movies that I am likely to enjoy based on correlation with my inputs.
* **Bonus Feature:** Provides "explainability" by showing exactly *why* a movie was recommended, identifying which of my input movies had the highest correlation with the suggested movie along with the calculated correlation scores.

### What it doesn't do:
* It does not use User-User collaborative filtering, Deep Learning, or Matrix Factorization (like SVD).
* It does not act as a content-based recommender (it does not look at genres, directors, or cast). It relies purely on the ratings matrix.
* It does not handle "cold-start" scenarios well (e.g., brand new movies without ratings or users with zero ratings).

### Assumptions & Constraints:
* **Assumption 1:** A user's past ratings are absolute representations of their preferences.
* **Assumption 2:** Movies are considered similar if they are rated similarly by the same users.
* **Assumption 3:** To avoid spurious and volatile correlations between obscure movies, the model only calculates Pearson correlation for movie pairs that have been rated together by **at least 50 common users**.

## Requirements & Setup

This project uses `uv` as the package manager. Dependencies include `pandas`, `scikit-learn`, `requests`, and `numpy`.

To run the program securely using `uv`:
```bash
uv run Jayanta_Shuva_Movie_Recommendation.py
```
Alternatively, if using standard python:
```bash
python Jayanta_Shuva_Movie_Recommendation.py
```

## Input and Output Explanation

When running the application, it first downloads (if necessary) and loads the dataset. It then creates the similarity matrix. I am prompted to input up to 5 movies. The system attempts to match my input to the database utilizing fuzzy text matching. 

After gathering my inputs, it calculates scores for all other movies based on their similarity to my selected movies, sorts them, and presents the **Top 10 Recommendations** along with explanations on why they were selected.

### Example Console Output "Screenshot"

```console
d:\...>uv run Jayanta_Shuva_Movie_Recommendation.py
Downloading MovieLens 100k dataset...
Extracting dataset...
Download and extraction completed successfully.
Loading data...
Building recommendation engine (calculating similarities)... This may take a few seconds.

--- Movie Recommendation Engine ---
Please enter up to 5 movies you enjoy. (Type 'done' or simply press enter to finish early)
Movie 1: The Shawshank Redemption
Did you mean 'Shawshank Redemption, The (1994)'? (y/n)
>> y
Added: 'Shawshank Redemption, The (1994)' to your favorites.
Movie 2: The Godfather
Did you mean 'Godfather, The (1972)'? (y/n)
>> y
Added: 'Godfather, The (1972)' to your favorites.
Movie 3: The Matrix
Movie not found in the database. Please try another one.
Movie 4: The Good, the Bad and the Ugly
Did you mean 'Good, The Bad and The Ugly, The (1966)'? (y/n)
>> y
Added: 'Good, The Bad and The Ugly, The (1966)' to your favorites.
Movie 5: The Bridge on the River Kwai
Did you mean 'Bridge on the River Kwai, The (1957)'? (y/n)
>> y
Added: 'Bridge on the River Kwai, The (1957)' to your favorites.

Analyzing patterns based on 4 movie(s)...
Generating Top 10 Recommendations just for you...

====================================
      TOP 10 RECOMMENDATIONS
====================================
1. GoodFellas (1990)
   ► Why? It was highly correlated with your favorite 'Good, The Bad and The Ugly, The (1966)' (similarity score: 0.60) and highly correlated with your favorite 'Godfather, The (1972)' (similarity score: 0.42).

2. Chinatown (1974)
   ► Why? It was highly correlated with your favorite 'Good, The Bad and The Ugly, The (1966)' (similarity score: 0.47) and highly correlated with your favorite 'Bridge on the River Kwai, The (1957)' (similarity score: 0.41).

3. Magnificent Seven, The (1954)
   ► Why? It was highly correlated with your favorite 'Bridge on the River Kwai, The (1957)' (similarity score: 0.54) and highly correlated with your favorite 'Good, The Bad and The Ugly, The (1966)' (similarity score: 0.45).

4. Manchurian Candidate, The (1962)
   ► Why? It was highly correlated with your favorite 'Bridge on the River Kwai, The (1957)' (similarity score: 0.58) and highly correlated with your favorite 'Good, The Bad and The Ugly, The (1966)' (similarity score: 0.39).

5. Apocalypse Now (1979)
   ► Why? It was highly correlated with your favorite 'Godfather, The (1972)' (similarity score: 0.37) and highly correlated with your favorite 'Good, The Bad and The Ugly, The (1966)' (similarity score: 0.36).

6. Godfather: Part II, The (1974)
   ► Why? It was highly correlated with your favorite 'Godfather, The (1972)' (similarity score: 0.68) and highly correlated with your favorite 'Good, The Bad and The Ugly, The (1966)' (similarity score: 0.38).

7. Ben-Hur (1959)
   ► Why? It was highly correlated with your favorite 'Bridge on the River Kwai, The (1957)' (similarity score: 0.53) and highly correlated with your favorite 'Good, The Bad and The Ugly, The (1966)' (similarity score: 0.32).

8. Butch Cassidy and the Sundance Kid (1969)
   ► Why? It was highly correlated with your favorite 'Good, The Bad and The Ugly, The (1966)' (similarity score: 0.38) and highly correlated with your favorite 'Bridge on the River Kwai, The (1957)' (similarity score: 0.34).

9. Crimson Tide (1995)
   ► Why? It was highly correlated with your favorite 'Bridge on the River Kwai, The (1957)' (similarity score: 0.41) and highly correlated with your favorite 'Good, The Bad and The Ugly, The (1966)' (similarity score: 0.35).

10. Great Escape, The (1963)
   ► Why? It was highly correlated with your favorite 'Bridge on the River Kwai, The (1957)' (similarity score: 0.43) and highly correlated with your favorite 'Good, The Bad and The Ugly, The (1966)' (similarity score: 0.31).
```

### Non-Technical Explanation of the Results

So, what does that output actually mean?

1. **I picked some classics:** I chose well-regarded, somewhat gritty movies like *The Shawshank Redemption*, *The Godfather*, *The Good, the Bad and the Ugly*, and *The Bridge on the River Kwai*.
2. **The engine looked for patterns:** The algorithm essentially found thousands of other people who *also* loved those exact movies.
3. **It found what else those people liked:** The engine noticed that the people who rated my favorites highly also tended to give very high ratings to movies like *GoodFellas* and *Chinatown*. 
4. **The "Similarity Score":** The "similarity score" (like 0.60 for *GoodFellas*) is basically a percentage of agreement. A 0.60 means there is a very strong, positive trend in the database—when someone's rating for *The Good, the Bad and the Ugly* goes up, their rating for *GoodFellas* usually goes up too! 

In short: **Because a large group of people with taste very similar to mine loved "GoodFellas", the engine is betting that I will love it too.**
