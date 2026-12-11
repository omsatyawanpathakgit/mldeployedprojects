from flask import Flask, render_template, request, send_from_directory, url_for
import cloudpickle

from contextlib import redirect_stdout
import os
import io
import requests
import time
from unittest.mock import patch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dotenv_path = os.path.join(BASE_DIR, ".env")
if os.path.isfile(dotenv_path):
    from dotenv import load_dotenv

    load_dotenv(dotenv_path)

TMDB_API_BASE_URL = os.environ.get(
    "TMDB_API_BASE_URL",
    "https://api.themoviedb.org/3"
).rstrip("/")
TMDB_IMAGE_BASE_URL = os.environ.get(
    "TMDB_IMAGE_BASE_URL",
    "https://image.tmdb.org/t/p"
).rstrip("/")
TMDB_POSTER_SIZE = os.environ.get("TMDB_POSTER_SIZE", "w500")

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "frontend")
)

MODEL_PATH = os.path.join(BASE_DIR, "title_recommendation_system.pkl")

with open(MODEL_PATH, "rb") as file:
    recommend_title = cloudpickle.load(file)


class TagsRequired(Exception):
    pass


class PosterLookupError(Exception):
    pass


poster_cache = {}
tmdb_session = requests.Session()


def get_poster_url(title, access_token):
    cache_key = title.casefold()
    if cache_key in poster_cache:
        return poster_cache[cache_key]

    try:
        for attempt in range(2):
            try:
                response = tmdb_session.get(
                    TMDB_API_BASE_URL + "/search/multi",
                    params={"query": title},
                    timeout=10,
                    headers={
                        "Authorization": f"Bearer {access_token}",
                        "Accept": "application/json"
                    }
                )
                response.raise_for_status()
                data = response.json()
                break
            except (requests.ConnectionError, requests.Timeout) as error:
                if attempt == 1:
                    raise PosterLookupError(
                        f"Could not connect to TMDB: {error}"
                    ) from error
                time.sleep(0.25)
    except requests.HTTPError as error:
        status_code = error.response.status_code if error.response else "unknown"
        raise PosterLookupError(
            f"TMDB poster lookup failed with HTTP {status_code}. Check the access token."
        ) from error
    except requests.exceptions.JSONDecodeError as error:
        raise PosterLookupError("TMDB returned an invalid response.") from error

    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise PosterLookupError("TMDB returned an unexpected response.")

    poster_url = None
    for result in data["results"]:
        if (
            isinstance(result, dict)
            and result.get("media_type") in {"movie", "tv"}
            and result.get("poster_path")
        ):
            poster_url = (
                f"{TMDB_IMAGE_BASE_URL}/{TMDB_POSTER_SIZE}{result['poster_path']}"
            )
            break

    poster_cache[cache_key] = poster_url
    return poster_url


@app.route("/", methods=["GET", "POST"])
def home():
    recommendations = []
    searched_title = ""
    needs_tags = False
    poster_error = None

    if request.method == "POST":
        searched_title = request.form.get("title", "").strip()
        tags = request.form.get("tags", "").strip()

        if searched_title:
            output = io.StringIO()

            try:
                with redirect_stdout(output):
                    with patch(
                        "builtins.input",
                        return_value=tags if tags else None,
                        side_effect=None if tags else TagsRequired
                    ):
                        recommend_title(searched_title)
            except TagsRequired:
                needs_tags = True

            if not needs_tags:
                recommendation_titles = [
                    line.strip()
                    for line in output.getvalue().splitlines()
                    if line.strip()
                    and line.strip() != "RECOMMENDATIONS ARE:"
                    and not line.strip().startswith("Hmm.")
                ]
                access_token = os.environ.get("TMDB_ACCESS_TOKEN")
                if recommendation_titles and not access_token:
                    poster_error = (
                        "Poster artwork is not configured. Add TMDB_ACCESS_TOKEN "
                        "to the project .env file to enable it."
                    )

                for title in recommendation_titles:
                    poster_url = None
                    if access_token:
                        try:
                            poster_url = get_poster_url(title, access_token)
                        except PosterLookupError as error:
                            if poster_error is None:
                                poster_error = (
                                    "Some poster images could not be loaded: "
                                    f"{error}"
                                )
                    recommendations.append({
                        "title": title,
                        "poster_url": poster_url
                    })

    return render_template(
        "index.html",
        recommendations=recommendations,
        searched_title=searched_title,
        needs_tags=needs_tags,
        poster_error=poster_error
    )


@app.route("/about-us", methods=["GET"])
def about_us():
    return render_template(
        "about-us.html",
        author_name="Om Satyawan Pathak",
        author_image=url_for("owner_image")
    )


@app.route("/owners/owner.jpg", methods=["GET"])
def owner_image():
    return send_from_directory(os.path.join(BASE_DIR, "owners"), "owner.jpg")


if __name__ == "__main__":
    app.run(debug=True)
