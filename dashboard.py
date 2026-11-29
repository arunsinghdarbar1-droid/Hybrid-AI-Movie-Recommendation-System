import os
import requests
import streamlit as st
import pandas as pd

st.set_page_config(page_title='Hybrid Movie AI', page_icon='🎬', layout='wide')
st.title('🎬 Hybrid AI Movie Recommendations')
base = os.getenv('MOVIE_API_URL', 'http://127.0.0.1:8000')
def get(path, params=None):
    response = requests.get(base+path, params=params, timeout=30)
    response.raise_for_status()
    return response.json()
try:
    q = st.text_input('Search for a seed movie')
    options = get('/movies', {'q': q})
    titles = {str(m['title']) + ' #' + str(m['movieId']): m['movieId'] for m in options}
    title = st.selectbox('Seed movie (optional)', ['None'] + list(titles))
    user = st.number_input('MovieLens user ID (0 = guest)', min_value=0, value=0, step=1)
    weight = st.slider('Content-based weight', 0.0, 1.0, 0.5)
    genre = st.text_input('Genre filter (optional, e.g. Comedy)')
    n = st.slider('Number of results', 1, 30, 10)
    if st.button('Recommend'):
        params = {'weight': weight, 'limit': n}
        if user: params['user_id'] = user
        if title != 'None': params['movie_id'] = titles[title]
        if genre: params['genre'] = genre
        rows = get('/recommend', params)
        if rows:
            frame = pd.DataFrame(rows)
            st.dataframe(frame, hide_index=True)
            st.bar_chart(frame.set_index('title')['score'])
        else:
            st.info('No matching unseen movies.')
except requests.RequestException as exc:
    st.error(f'API unavailable or request failed: {exc}')
