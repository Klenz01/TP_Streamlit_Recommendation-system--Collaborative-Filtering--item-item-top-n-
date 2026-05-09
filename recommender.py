import pandas as pd
import numpy as np
from scipy.sparse import coo_matrix
from sklearn.metrics.pairwise import cosine_similarity


def _normalize_books(books_df):
    return books_df.rename(columns={
        'ISBN': 'isbn',
        'Book-Title': 'title',
        'Book-Author': 'author',
        'Year-Of-Publication': 'year',
        'Publisher': 'publisher',
        'Image-URL-S': 'image_s',
        'Image-URL-M': 'image_m',
        'Image-URL-L': 'image_l'
    }).drop_duplicates(subset=['isbn']).reset_index(drop=True)


def _normalize_ratings(ratings_df):
    return ratings_df.rename(columns={
        'User-ID': 'user_id',
        'ISBN': 'isbn',
        'Book-Rating': 'rating'
    }).reset_index(drop=True)


def _build_sparse_matrix(merged_data):
    user_codes, user_index = pd.factorize(merged_data['user_id'])
    title_codes, title_index = pd.factorize(merged_data['title'])
    ratings = merged_data['rating'].astype(float)

    sparse_matrix = coo_matrix(
        (ratings, (user_codes, title_codes)),
        shape=(len(user_index), len(title_index))
    )

    return sparse_matrix.tocsr(), sparse_matrix.transpose().tocsr(), user_index, title_index


def load_books_and_ratings(books_df=None, ratings_df=None):
    global books, ratings, merged, user_item_sample, user_item_csr, item_user_csr
    global title_to_index, index_to_title, user_to_index, index_to_user, popular_titles

    books_data = pd.read_csv('books.csv') if books_df is None else books_df.copy()
    ratings_data = pd.read_csv('ratings.csv') if ratings_df is None else ratings_df.copy()

    books_data = _normalize_books(books_data)
    ratings_data = _normalize_ratings(ratings_data)

    merged_data = pd.merge(ratings_data, books_data, on='isbn', how='left')
    merged_data = merged_data.dropna(subset=['title'])
    merged_data = merged_data.drop_duplicates(subset=['user_id', 'title'])

    user_item_csr_local, item_user_csr_local, user_index, title_index = _build_sparse_matrix(merged_data)

    title_to_index = {title: idx for idx, title in enumerate(title_index)}
    index_to_title = {idx: title for idx, title in enumerate(title_index)}
    user_to_index = {user: idx for idx, user in enumerate(user_index)}
    index_to_user = {idx: user for idx, user in enumerate(user_index)}

    popular_titles = merged_data.groupby('title')['rating'].count().sort_values(ascending=False).index.tolist()

    sample_users = merged_data['user_id'].drop_duplicates().head(10).tolist()
    sample_titles = popular_titles[:10]
    user_item_sample = merged_data[
        merged_data['user_id'].isin(sample_users) & merged_data['title'].isin(sample_titles)
    ].pivot_table(index='user_id', columns='title', values='rating')

    books = books_data
    ratings = ratings_data
    merged = merged_data
    user_item_csr = user_item_csr_local
    item_user_csr = item_user_csr_local

    return {
        'books': books,
        'ratings': ratings,
        'merged': merged,
        'user_item_sample': user_item_sample,
        'user_item_csr': user_item_csr,
        'item_user_csr': item_user_csr,
        'popular_titles': popular_titles
    }


def get_book_image(title):
    row = books.loc[books['title'] == title]
    if row.empty:
        return None
    image = row.iloc[0]['image_m']
    return image if pd.notna(image) else None


def get_all_user_ids():
    return list(user_to_index.keys())


def get_user_item_sample():
    return user_item_sample.copy() if not user_item_sample.empty else pd.DataFrame()


def get_user_ratings(user_id):
    if user_id not in user_to_index:
        return pd.Series(dtype=float)
    user_rows = merged[merged['user_id'] == user_id]
    if user_rows.empty:
        return pd.Series(dtype=float)
    ratings_series = user_rows.set_index('title')['rating'].sort_values(ascending=False)
    return ratings_series


def _get_similar_items(title, n=5):
    if title not in title_to_index:
        return []

    item_id = title_to_index[title]
    item_vector = item_user_csr[item_id]
    if item_vector.nnz == 0:
        return []

    similarities = cosine_similarity(item_vector, item_user_csr, dense_output=True).flatten()
    similarities[item_id] = -1.0
    valid_count = len(similarities)
    top_k = min(n + 20, valid_count - 1)
    if top_k <= 0:
        return []

    candidate_ids = np.argpartition(-similarities, top_k)[:top_k]
    candidate_ids = candidate_ids[np.argsort(-similarities[candidate_ids])]

    recommendations = []
    for candidate_id in candidate_ids:
        if similarities[candidate_id] <= 0:
            continue
        recommendations.append({
            'title': index_to_title[candidate_id],
            'score': float(similarities[candidate_id]),
            'image': get_book_image(index_to_title[candidate_id])
        })
        if len(recommendations) >= n:
            break

    return recommendations


def _aggregate_item_scores(rated_items):
    scores = {}
    similarity_sums = {}

    for rated_title, rating in rated_items.items():
        if rating <= 0:
            continue

        similar_items = _get_similar_items(rated_title, n=30)
        for rec in similar_items:
            candidate_title = rec['title']
            similarity_score = rec['score']
            if candidate_title == rated_title:
                continue

            scores[candidate_title] = scores.get(candidate_title, 0.0) + similarity_score * rating
            similarity_sums[candidate_title] = similarity_sums.get(candidate_title, 0.0) + abs(similarity_score)

    for candidate_title in list(scores.keys()):
        if similarity_sums.get(candidate_title, 0) > 0:
            scores[candidate_title] /= similarity_sums[candidate_title]

    return scores


def _format_recommendations(scores, exclude_titles=None, n=5):
    exclude_titles = exclude_titles or []
    for title in exclude_titles:
        scores.pop(title, None)

    sorted_books = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:n]
    return [
        {
            'title': title,
            'score': round(score, 2),
            'image': get_book_image(title)
        }
        for title, score in sorted_books
    ]


def recommend_books(user_id, n=5):
    user_ratings = get_user_ratings(user_id)
    if user_ratings.empty:
        return []

    scores = _aggregate_item_scores(user_ratings.to_dict())
    return _format_recommendations(scores, exclude_titles=list(user_ratings.index), n=n)


def recommend_books_from_preferences(preferences, n=5):
    if not preferences:
        return []

    scores = _aggregate_item_scores(preferences)
    return _format_recommendations(scores, exclude_titles=list(preferences.keys()), n=n)


def get_similar_books(book_title, n=5):
    return _get_similar_items(book_title, n=n)


def get_similarity_sample(sample_titles):
    valid_titles = [title for title in sample_titles if title in title_to_index]
    if not valid_titles:
        return pd.DataFrame()

    indices = [title_to_index[title] for title in valid_titles]
    item_subset = item_user_csr[indices]
    similarity_matrix = cosine_similarity(item_subset, item_subset, dense_output=True)
    return pd.DataFrame(similarity_matrix, index=valid_titles, columns=valid_titles)


def top_manual_titles(limit=20):
    return popular_titles[:limit]


# Charger le jeu de données initial
load_books_and_ratings()