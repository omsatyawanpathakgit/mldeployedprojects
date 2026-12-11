import hashlib
import os
from pathlib import Path
from urllib.request import urlopen


MODEL_URL = (
    "https://media.githubusercontent.com/media/"
    "omsatyawanpathakgit/mldeployedprojects/71ba103/"
    "AmazonPrimeMoviesRecommendation/title_recommendation_system.pkl"
)
MODEL_SIZE = 1138665305
MODEL_SHA256 = "209ebf47f143ef8e97869683061a8165a3c7e03e46174a5a52c8a5a618393be5"
CHUNK_SIZE = 8 * 1024 * 1024


def main():
    model_path = Path(__file__).resolve().parent / "title_recommendation_system.pkl"
    if model_path.is_file() and model_path.stat().st_size == MODEL_SIZE:
        print("Recommendation model is already present.")
        return

    temporary_path = model_path.with_suffix(".pkl.download")
    temporary_path.unlink(missing_ok=True)
    digest = hashlib.sha256()
    downloaded = 0

    print(f"Downloading recommendation model ({MODEL_SIZE:,} bytes).", flush=True)
    with urlopen(MODEL_URL, timeout=120) as response:
        content_length = response.headers.get("Content-Length")
        if content_length and int(content_length) != MODEL_SIZE:
            raise RuntimeError(
                f"Unexpected model size from source: {content_length} bytes."
            )

        with temporary_path.open("wb") as model_file:
            while True:
                chunk = response.read(CHUNK_SIZE)
                if not chunk:
                    break
                model_file.write(chunk)
                digest.update(chunk)
                downloaded += len(chunk)

    if downloaded != MODEL_SIZE:
        temporary_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Downloaded {downloaded} bytes; expected {MODEL_SIZE}."
        )

    if digest.hexdigest() != MODEL_SHA256:
        temporary_path.unlink(missing_ok=True)
        raise RuntimeError("Downloaded model failed SHA-256 verification.")

    os.replace(temporary_path, model_path)
    print("Recommendation model downloaded and verified.", flush=True)


if __name__ == "__main__":
    main()
