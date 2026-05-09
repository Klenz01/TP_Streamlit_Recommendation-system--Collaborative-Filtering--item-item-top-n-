import streamlit as st
import pandas as pd
import recommender

st.title("My book recommendation app")

st.set_page_config(
    page_title='Système de recommandation de livres',
    layout='wide'
)

st.title('📚 Système de recommandation de livres')
st.markdown(
    'Application interactive utilisant le filtrage collaboratif item-item pour proposer des recommandations personnalisées.'
)

st.info(
    '📊 **Source des données :** Ce projet utilise le dataset Book-Crossing, accessible sur Kaggle : [Book Recommendation Dataset](https://www.kaggle.com/datasets/arashnic/book-recommendation-dataset).'
)

st.sidebar.header('Chargement de données')

mode = st.sidebar.radio(
    'Mode de recommandation',
    ['Utilisateur existant', 'Saisie manuelle']
)

st.sidebar.markdown('---')

st.sidebar.markdown('''
- Chargez vos propres CSV pour tester un autre jeu.
- Ou utilisez les données intégrées et notez quelques livres manuellement.
''')

uploaded_books = st.sidebar.file_uploader('Charger un fichier livres CSV', type=['csv'])
uploaded_ratings = st.sidebar.file_uploader('Charger un fichier de notes CSV', type=['csv'])

if uploaded_books is not None and uploaded_ratings is not None:
    try:
        books_df = pd.read_csv(uploaded_books)
        ratings_df = pd.read_csv(uploaded_ratings)
        recommender.load_books_and_ratings(books_df, ratings_df)
        st.sidebar.success('Jeu de données personnalisé chargé avec succès.')
    except Exception as exc:
        st.sidebar.error(f'Impossible de charger les fichiers: {exc}')


st.header('Préférences')

if mode == 'Utilisateur existant':
    users = recommender.get_all_user_ids()
    selected_user = st.selectbox('Choisir un utilisateur', users)
    n = st.slider('Nombre de recommandations', min_value=1, max_value=10, value=5)

    if selected_user is not None:
        user_ratings = recommender.get_user_ratings(selected_user)
        if user_ratings.empty:
            st.warning('Cet utilisateur n’a pas encore de notes enregistrées.')
        else:
            with st.expander('Notes de cet utilisateur'):
                st.dataframe(user_ratings.sort_values(ascending=False).to_frame(name='Note'))
    else:
        user_ratings = pd.Series(dtype=float)

    if st.button('Recommander'):
        recommendations = recommender.recommend_books(selected_user, n)
        st.subheader('Livres recommandés')
        if recommendations:
            top_book = user_ratings.sort_values(ascending=False).index[0]
            st.write(f'**Interprétation :** basé sur vos notes pour **{top_book}** et les similarités entre livres.')
            cols = st.columns(2)
            for index, rec in enumerate(recommendations, start=1):
                col = cols[index % 2]
                with col:
                    if rec['image']:
                        st.image(rec['image'], width=120)
                    st.markdown(f'**{index}. {rec["title"]}**')
                    st.write(f'Score de similarité : {rec["score"]}')
        else:
            st.warning('Aucune recommandation trouvée. Essayez de choisir un autre utilisateur ou d’ajouter des notes.')

else:
    st.write('Notez au moins 3 livres pour générer une recommandation personnalisée.')
    top_titles = recommender.top_manual_titles(25)
    manual_preferences = {}
    for i in range(1, 6):
        book_choice = st.selectbox(f'Livre #{i}', options=[''] + top_titles, key=f'book_{i}')
        rating_choice = st.slider(f'Note pour le livre #{i}', min_value=0, max_value=5, value=0, key=f'rating_{i}')
        if book_choice and rating_choice > 0:
            manual_preferences[book_choice] = rating_choice

    n = st.slider('Nombre de recommandations', min_value=1, max_value=10, value=5)
    if st.button('Recommander manuellement'):
        if len(manual_preferences) < 1:
            st.warning('Veuillez noter au moins un livre avec une note supérieure à 0.')
        else:
            recommendations = recommender.recommend_books_from_preferences(manual_preferences, n)
            if recommendations:
                best_book = max(manual_preferences.items(), key=lambda item: item[1])[0]
                st.write(f'**Interprétation :** Vous avez aimé **{best_book}**. Je recommande ces titres similaires.')
                cols = st.columns(2)
                for index, rec in enumerate(recommendations, start=1):
                    col = cols[index % 2]
                    with col:
                        if rec['image']:
                            st.image(rec['image'], width=120)
                        st.markdown(f'**{index}. {rec["title"]}**')
                        st.write(f'Score de similarité : {rec["score"]}')
            else:
                st.warning('Aucune recommandation trouvée. Essayez de noter quelques autres livres.')

st.markdown('---')
st.header('Diagnostic et explication')

with st.expander('Matrice utilisateur-livre (échantillon)'):
    user_item_sample = recommender.get_user_item_sample()
    if not user_item_sample.empty:
        st.dataframe(user_item_sample)
    else:
        st.write('Échantillon de matrice indisponible.')

with st.expander('Matrice de similarité item-item (livres populaires)'):
    popular_sample = recommender.popular_titles[:15]
    similarity_sample = recommender.get_similarity_sample(popular_sample)
    if not similarity_sample.empty:
        st.dataframe(similarity_sample)
    else:
        st.write('Aucune donnée pour afficher la matrice de similarité.')

with st.expander('Quelques exemples de livres similaires'):
    if mode == 'Utilisateur existant' and selected_user is not None:
        rated = recommender.get_user_ratings(selected_user)
        if not rated.empty:
            favorite = rated.sort_values(ascending=False).index[0]
            st.write(f'Livres les plus similaires à **{favorite}** :')
            similar_books = recommender.get_similar_books(favorite, n=5)
            for rec in similar_books:
                st.write(f'- {rec["title"]} (score {rec["score"]})')
    elif mode == 'Saisie manuelle' and manual_preferences:
        favorite = max(manual_preferences, key=manual_preferences.get)
        st.write(f'Livres les plus similaires à **{favorite}** :')
        similar_books = recommender.get_similar_books(favorite, n=5)
        for rec in similar_books:
            st.write(f'- {rec["title"]} (score {rec["score"]})')
    else:
        st.write('Sélectionnez un utilisateur ou notez des livres pour voir les similarités.')
