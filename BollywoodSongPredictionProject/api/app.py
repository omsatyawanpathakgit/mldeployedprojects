
import os
import cloudpickle

from flask import Flask, jsonify, render_template, request
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

app = Flask(
    __name__,
    template_folder=os.path.join(PROJECT_DIR, "frontend"),
)

# Load the already-exported recommendation function
with open(os.path.join(PROJECT_DIR, "recommendation.pkl"), "rb") as file:
    recommendation_function = cloudpickle.load(file)


# Access the variables captured by the exported function
model_globals = recommendation_function.__globals__

df_recommendation = model_globals["df_recommendation"]
similarity = model_globals["similarity"]
cv = model_globals["cv"]
vectors = model_globals["vectors"]

video_dataset = pd.read_csv(os.path.join(PROJECT_DIR, "songs_dataset.csv"))
video_dataset.columns = video_dataset.columns.str.strip()
video_titles = video_dataset["Song Title"].astype(str).str.strip().str.casefold()
recommendation_titles = (
    df_recommendation["Song Title"].astype(str).str.strip().str.casefold()
)
if not video_titles.reset_index(drop=True).equals(
    recommendation_titles.reset_index(drop=True)
):
    raise ValueError("Song video links do not match the recommendation dataset order.")

youtube_urls_by_title = dict(
    zip(video_titles, video_dataset["Youtube link"].fillna(""))
)


# Flask-compatible recommendation wrapper
def recommend_songs(song, song_tags=None, top_n=10):

    song = song.strip().lower()

    # CASE 1: Song exists in dataset
    if song in df_recommendation["Song Title"].str.lower().values:

        song_index = df_recommendation[
            df_recommendation["Song Title"].str.lower() == song
        ].index[0]

        distances = similarity[song_index]

    # CASE 2: Song does not exist in dataset
    else:

        if not song_tags or not song_tags.strip():
            return None

        song_tags = song_tags.strip().lower()

        # Transform manually entered tags
        new_song_vector = cv.transform([song_tags])

        # Calculate cosine similarity
        distances = cosine_similarity(
            new_song_vector, vectors
        )[0]

    # Sort recommendations
    songs_list = sorted(
        enumerate(distances),
        reverse=True,
        key=lambda x: x[1]
    )[:top_n]

    # Create recommendations DataFrame
    recommendations = df_recommendation.iloc[
        [item[0] for item in songs_list]
    ].copy()

    recommendations["Similarity Score"] = [
        round(float(item[1]), 3) for item in songs_list
    ]

    return recommendations[
        [
            "Song Title",
            "Movie",
            "Year of release",
            "Music director",
            "Singers",
            "Similarity Score"
        ]
    ]


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict_songs():

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({"error": "A JSON request body is required."}), 400

    song = data.get("song")

    if not isinstance(song, str) or not song.strip():
        return jsonify({"error": "Enter a song name."}), 400

    song_tags = data.get("song_tags")

    if song_tags is not None and not isinstance(song_tags, str):
        return jsonify({"error": "Song tags must be text."}), 400

    top_n = data.get("top_n", 10)

    if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n < 1:
        return jsonify({"error": "top_n must be a positive integer."}), 400

    recommendations = recommend_songs(song, song_tags, top_n)

    if recommendations is None:
        return jsonify({
            "error": "Song not found. Please enter song tags."
        }), 422

    prediction = recommendations.to_dict(orient="records")
    for song_recommendation in prediction:
        title_key = str(song_recommendation["Song Title"]).strip().casefold()
        song_recommendation["Youtube link"] = youtube_urls_by_title.get(title_key, "")

    return jsonify({
        "prediction": prediction
    })


if __name__ == "__main__":
    app.run(debug=True)
