from flask import Flask, render_template, request
import json
import pickle
import os
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer
from groq import BadRequestError, RateLimitError
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

AI_API_KEY = os.getenv("GROQ_API_KEY")
if AI_API_KEY:
    os.environ["GROQ_API_KEY"] = AI_API_KEY




BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = Flask(__name__,
            template_folder=os.path.join(BASE_DIR, 'frontend'))


# Load the transformed dataset and rebuild the small vector model at startup.
with open(os.path.join(BASE_DIR, "transformed_dataset_of_titles.pkl"), "rb") as file:
    df_recommendation = pickle.load(file)

cv = CountVectorizer(max_features=5000, stop_words="english")
vectors = cv.fit_transform(
    df_recommendation["tags"].fillna("").astype(str)
)




@app.route('/', methods=['GET', 'POST'])
def recommend():

    predicted_titles = None
    title = ''
    title_not_found = False
    api_error = None
    cast_of_all_predicted_titles = {}


    if request.method == 'POST':

        title = request.form.get('title', '').strip().lower()
        title_tags = request.form.get('tags', '').strip().lower()

        if title:
            if not AI_API_KEY:
                api_error = "AI summaries are unavailable because GROQ_API_KEY is not configured."
                return render_template(
                    'recommendations.html',
                    predicted_titles=None,
                    title=title,
                    title_not_found=False,
                    api_error=api_error
                )

            if title in df_recommendation["title"].str.lower().values:
                title_index = df_recommendation[
                    df_recommendation["title"].str.lower() == title
                ].index[0]
                distances = cosine_similarity(
                    vectors[title_index], vectors
                )[0]
            else:
                title_not_found = True
                if title_tags:

                    if cv is None or vectors is None:
                        raise RuntimeError(
                            "Vectorizer or vectors not found in saved function."
                        )

                    new_title_vector = cv.transform([title_tags])

                    distances = cosine_similarity(
                        new_title_vector, vectors
                    )[0]

                else:
                    return render_template(
                        'recommendations.html',
                        predicted_titles=None,
                        title=title,
                        title_not_found=True,
                        api_error=None
                    )

            titles_list = sorted(
                list(enumerate(distances)),
                reverse=True,
                key=lambda x: x[1]
            )[:10]

            predicted_titles = [
                df_recommendation.iloc[i[0]]["title"]
                for i in titles_list
            ]

            prompt = (
                "Write a concise, factual story summary for each movie or TV title "
                "in the supplied list. Return only a JSON object whose keys are the "
                "exact title strings and whose values are the summaries. Include "
                "every title exactly once.\n\n"
                f"Titles: {json.dumps(predicted_titles, ensure_ascii=False)}"
            )
            unique_titles = list(dict.fromkeys(predicted_titles))
            llm = ChatGroq(
                model="openai/gpt-oss-20b",
                temperature=0.7,
                max_tokens=1200,
                model_kwargs={
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "title_summaries",
                            "strict": True,
                            "schema": {
                                "type": "object",
                                "properties": {
                                    predicted_title: {"type": "string"}
                                    for predicted_title in unique_titles
                                },
                                "required": unique_titles,
                                "additionalProperties": False
                            }
                        }
                    }
                }
            )

            try:
                response_content = llm.invoke(prompt).content
                if not isinstance(response_content, str):
                    raise TypeError("Expected the Groq response to be text.")

                summaries = json.loads(response_content)
                if not isinstance(summaries, dict):
                    raise ValueError("Expected a JSON object of title summaries.")

                for predicted_title in predicted_titles:
                    summary = summaries.get(predicted_title)
                    if not isinstance(summary, str) or not summary.strip():
                        raise ValueError(
                            f"Missing summary for title: {predicted_title}"
                        )
                    cast_of_all_predicted_titles[predicted_title] = summary.strip()
            except RateLimitError:
                app.logger.warning("Groq request rate limit reached.")
                return render_template(
                    'recommendations.html',
                    predicted_titles=None,
                    title=title,
                    title_not_found=False,
                    api_error="The AI summary service is temporarily rate-limited. Please wait briefly and try again."
                ), 503
            except BadRequestError:
                app.logger.exception("Groq rejected the summary request.")
                return render_template(
                    'recommendations.html',
                    predicted_titles=None,
                    title=title,
                    title_not_found=False,
                    api_error="The AI summary service could not process this request. Please try again."
                ), 502
            except (json.JSONDecodeError, TypeError, ValueError):
                app.logger.exception("Groq returned an invalid summary response.")
                return render_template(
                    'recommendations.html',
                    predicted_titles=None,
                    title=title,
                    title_not_found=False,
                    api_error="The AI summary service returned an invalid response. Please try again."
                ), 502

    return render_template(
        'recommendations.html',
        predicted_titles=predicted_titles,
        title=title,
        cast_of_all_predicted_titles=cast_of_all_predicted_titles,
        title_not_found=title_not_found,
        api_error=api_error
    )

if __name__ == '__main__':
    app.run(debug=True)
