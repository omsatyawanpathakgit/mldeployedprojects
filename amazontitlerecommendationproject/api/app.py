from pathlib import Path
from difflib import get_close_matches
import pickle

import pandas as pd
from flask import Flask, jsonify, request, send_file, send_from_directory
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


PROJECT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_DIR / "frontend"
DATAFRAME_PATH = PROJECT_DIR / "transformed_dataset_of_titles.pkl"
CSV_PATH = PROJECT_DIR / "amazon_prime_cleaned.csv"

app = Flask(__name__)

with DATAFRAME_PATH.open("rb") as file:
    titles_df = pickle.load(file)

catalog_df = pd.read_csv(CSV_PATH)
catalog_df["title_normalized"] = catalog_df["title"].astype(str).str.strip().str.lower()

titles_df = titles_df.copy()
titles_df["title_normalized"] = titles_df["title"].astype(str).str.strip().str.lower()
title_lookup = dict(
    zip(titles_df["title_normalized"], titles_df.index)
)
all_titles = titles_df["title"].tolist()

stemmer = PorterStemmer()


def stem_text(text):
    return " ".join(stemmer.stem(word) for word in str(text).lower().split())


stemmed_tags = titles_df["tags"].fillna("").apply(stem_text)
vectorizer = CountVectorizer(max_features=5000, stop_words="english")
tag_vectors = vectorizer.fit_transform(stemmed_tags)


def find_title(query):
    normalized = str(query).strip().lower()
    if not normalized:
        return None

    if normalized in title_lookup:
        return normalized, title_lookup[normalized]

    return None


def get_metadata(title):
    normalized = str(title).strip().lower()
    row = catalog_df.loc[catalog_df["title_normalized"] == normalized]
    if row.empty:
        return {}

    item = row.iloc[0]
    return {
        "type": str(item["type"]),
        "year": str(item["release_year"]),
        "rating": str(item["rating"]),
        "duration": str(item["duration"]),
        "genres": str(item["listed_in"]),
        "description": str(item["description"]),
    }


@app.get("/")
def index():
    return send_file(FRONTEND_DIR / "index.html")


@app.get("/assets/<path:filename>")
def assets(filename):
    return send_from_directory(PROJECT_DIR / "assets", filename)


@app.get("/api/suggestions")
def suggestions():
    query = str(request.args.get("q", "")).strip().lower()
    if not query:
        return jsonify([])

    starts_with = [
        title for title in all_titles
        if title.lower().startswith(query)
    ]
    contains = [
        title for title in all_titles
        if query in title.lower() and title not in starts_with
    ]
    return jsonify((starts_with + contains)[:10])


@app.post("/api/recommend")
def recommend():
    data = request.get_json(silent=True) or {}
    title = str(data.get("title", "")).strip()
    tags = str(data.get("tags", "")).strip()
    if not title:
        return jsonify({"error": "Please enter a title."}), 400

    found = find_title(title)
    if found is None:
        if not tags:
            return jsonify({
                "error": "No matching title was found.",
                "requires_tags": True,
                "suggestions": get_close_matches(title.lower(), all_titles, n=5, cutoff=0.45),
            }), 404

        stemmed_input = stem_text(tags)
        new_title_vector = vectorizer.transform([stemmed_input])
        distances = cosine_similarity(new_title_vector, tag_vectors)[0]
        scores = list(enumerate(distances))
        title_index = None
        selected_title = title
        selected_metadata = {
            "type": "Unknown title",
            "year": "",
            "rating": "",
            "duration": "",
            "genres": tags,
            "description": tags,
        }
    else:
        normalized_title, title_index = found
        selected_title = titles_df.loc[title_index, "title"]
        distances = cosine_similarity(tag_vectors[title_index], tag_vectors)[0]
        scores = list(enumerate(distances))
        selected_metadata = get_metadata(selected_title)

    scores.sort(key=lambda item: item[1], reverse=True)

    recommendations = []
    for index, score in scores:
        if index == title_index:
            continue

        recommended_title = titles_df.iloc[index]["title"]
        metadata = get_metadata(recommended_title)
        recommendations.append({
            "title": recommended_title,
            "score": round(float(score), 4),
            **metadata,
        })
        if len(recommendations) == 10:
            break

    return jsonify({
        "selected": {
            "title": selected_title,
            **selected_metadata,
        },
        "recommendations": recommendations,
    })


if __name__ == "__main__":
    app.run(debug=True)
