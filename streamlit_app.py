
import streamlit as st
import requests
import os

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Movie Box Office Revenue Predictor",
    page_icon="🎬",
    layout="wide"
)

# --------------------------------
# API CONFIGURATION
# --------------------------------

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000/predict")

# --------------------------------
# ORIGINAL LANGUAGE OPTIONS
# Full language name : Language code
# --------------------------------

languages = {
    "English": "en",
    "Hindi": "hi",
    "Kannada": "kn",
    "Telugu": "te",
    "Tamil": "ta",
    "Malayalam": "ml",
    "Marathi": "mr",
    "Bengali": "bn",
    "Gujarati": "gu",
    "Punjabi": "pa",
    "Urdu": "ur",
    "Japanese": "ja",
    "Korean": "ko",
    "Chinese": "zh",
    "French": "fr",
    "German": "de",
    "Spanish": "es",
    "Italian": "it",
    "Portuguese": "pt",
    "Russian": "ru",
    "Arabic": "ar",
    "Turkish": "tr",
    "Thai": "th",
    "Indonesian": "id",
    "Dutch": "nl",
    "Swedish": "sv",
    "Danish": "da",
    "Polish": "pl",
    "Greek": "el",
    "Hebrew": "he",
    "Persian": "fa",
    "Vietnamese": "vi",
    "Other": "other"
}

# --------------------------------
# APPLICATION TITLE
# --------------------------------

st.markdown(
    """
    <h1 style="text-align:center;">
        🎬 Movie Box Office Revenue Predictor
    </h1>

    <h4 style="text-align:center;">
        Machine Learning Project
    </h4>
    """,
    unsafe_allow_html=True
)

st.markdown("---")

st.write(
    "Enter the movie details below to predict "
    "its worldwide box office revenue."
)

# --------------------------------
# INPUT FORM
# --------------------------------

with st.form("movie_prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Movie Details")

        year = st.number_input(
            "Release Year",
            min_value=1900,
            max_value=2100,
            value=2024,
            step=1
        )

        genres = st.text_input(
            "Movie Genres",
            value="Action, Adventure"
        )

        rating = st.number_input(
            "Movie Rating",
            min_value=0.0,
            max_value=10.0,
            value=7.5,
            step=0.1
        )

    with col2:

        st.subheader("Additional Details")

        vote_count = st.number_input(
            "Vote Count",
            min_value=0,
            value=1000,
            step=1
        )

        # Full language name dropdown

        original_language_name = st.selectbox(
            "Original Language",
            options=list(languages.keys()),
            index=0
        )

        # Convert full name to language code

        original_language = languages[
            original_language_name
        ]

        production_countries = st.text_input(
            "Production Countries",
            value="United States of America"
        )

    st.markdown("---")

    submitted = st.form_submit_button(
        "🎬 Predict Box Office Revenue",
        use_container_width=True
    )

# --------------------------------
# PREDICTION
# --------------------------------

if submitted:

    if not genres.strip():
        st.error("Please enter movie genres.")

    elif not production_countries.strip():
        st.error("Please enter production countries.")

    else:

        # Data sent to FastAPI backend

        movie_data = {
            "year": int(year),
            "genres": genres,
            "rating": float(rating),
            "vote_count": int(vote_count),
            "original_language": original_language,
            "production_countries": production_countries
        }

        try:

            with st.spinner("Predicting movie revenue..."):

                response = requests.post(
                    API_URL,
                    json=movie_data,
                    timeout=30
                )

            if response.status_code == 200:

                result = response.json()

                if result.get("success"):

                    predicted_revenue = float(
                        result["predicted_revenue"]
                    )

                    st.success(
                        "Prediction completed successfully!"
                    )

                    st.markdown("## Prediction Result")

                    st.write(
                        "**Predicted Worldwide Box Office Revenue**"
                    )

                    st.markdown(
                        f"""
                        <h1 style="color:#00D084;">
                            ${predicted_revenue:,.2f}
                        </h1>
                        """,
                        unsafe_allow_html=True
                    )

                    st.info(
                        f"Selected Original Language: "
                        f"{original_language_name}"
                    )

                else:

                    st.error(
                        result.get(
                            "message",
                            "Prediction failed."
                        )
                    )

            else:

                st.error(
                    f"Backend Error: {response.status_code}"
                )

                st.write(response.text)

        except requests.exceptions.ConnectionError:

            st.error(
                "Cannot connect to the backend. "
                "Please start main.py first."
            )

        except requests.exceptions.Timeout:

            st.error(
                "The prediction request timed out. "
                "Please try again."
            )

        except Exception as e:

            st.error(f"An error occurred: {str(e)}")

# --------------------------------
# FOOTER
# --------------------------------

st.markdown("---")

st.markdown(
    """
    <p style="text-align:center;">
        🎬 Movie Box Office Revenue Predictor |
        Machine Learning Project
    </p>
    """,
    unsafe_allow_html=True
)
