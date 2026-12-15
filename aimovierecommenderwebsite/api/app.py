from flask import Flask, render_template, request
import pickle
import os
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer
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

            llm = ChatGroq(
                model="openai/gpt-oss-20b",
                temperature=0.7,
                max_tokens=500
            )

            predicted_titles = [
                df_recommendation.iloc[i[0]]["title"]
                for i in titles_list
            ]

            for i in predicted_titles:
                prompt = f"Summarize the story of this title (avaiable on Amazon Prime Video): {i}"
                response = llm.invoke(prompt)

                cast_of_all_predicted_titles[i] = response.content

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
