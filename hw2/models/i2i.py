"""Графовые и текстовые соседи, слабая разметка и модель релевантности."""
import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def top_indices(matrix, k):
    # Столбцы идут по исходному itemId, поэтому равные баллы разрешаются одинаково.
    order = np.argsort(-matrix, axis=1, kind='stable')[:, :k]
    return np.where(np.take_along_axis(matrix, order, axis=1) > 0, order, -1)


def build_lists(history, index, titles, bodies, neighbors, list_size):
    users, items = zip(*((u, index[i]) for u, row in enumerate(history)
                         for i, rating in row.items() if rating == 1 and i in index))
    n = len(index)
    interactions = sparse.csr_matrix((np.ones(len(items), dtype='float32'), (users, items)),
                                     shape=(len(history), n))
    # RP3beta: последние два шага пути user -> item -> user -> item.
    to_user = normalize(interactions.T, norm='l1', axis=1)
    to_item = normalize(interactions, norm='l1', axis=1)
    degree = np.asarray(interactions.sum(axis=0)).ravel()
    graph = (to_user @ to_item).toarray() * np.maximum(degree, 1) ** (-0.5)
    texts = [title + ' ' + title + ' ' + body[:450] for title, body in zip(titles, bodies)]
    word = TfidfVectorizer(sublinear_tf=True, min_df=2, max_df=.85, dtype=np.float32)
    vectors = word.fit_transform(texts)
    lexical = (vectors @ vectors.T).toarray()
    title_vectors = word.transform(titles)
    title_cos = (title_vectors @ title_vectors.T).toarray()
    np.fill_diagonal(graph, 0)
    np.fill_diagonal(lexical, 0)
    by_graph, by_text = top_indices(graph, neighbors), top_indices(lexical, neighbors)

    # Reciprocal rank fusion. Менее длинные списки дополнены маской, не статьями.
    dest = np.full((n, list_size), -1, dtype=int)
    retrieval = np.zeros_like(dest, dtype='float32')
    for s, (graph_row, text_row) in enumerate(zip(by_graph, by_text)):
        scores = {}
        for row in (graph_row, text_row):
            for rank, j in enumerate(row, start=1):
                if j >= 0:
                    scores[j] = scores.get(j, 0.) + 1 / (20 + rank)
        best = sorted(scores, key=lambda j: (-scores[j], j))[:list_size]
        dest[s, :len(best)] = best
        retrieval[s, :len(best)] = [scores[j] for j in best]
    src = np.arange(n)[:, None]
    features = np.stack([lexical[src, dest], title_cos[src, dest], graph[src, dest],
                         graph[dest, src], retrieval], axis=-1)
    return dest, retrieval, features


def pair_labels(dest, titles, bodies, seed):
    # Два независимых от оценок пользователей текстовых представления.
    char = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=2, dtype=np.float32)
    cv = char.fit_transform(titles)
    title_sim = (cv @ cv.T).toarray()[np.arange(len(titles))[:, None], dest]
    body = TfidfVectorizer(min_df=2, max_df=.65, sublinear_tf=True, dtype=np.float32)
    tail = body.fit_transform([b[450:] for b in bodies])
    latent = normalize(TruncatedSVD(n_components=96, algorithm='arpack', random_state=seed).fit_transform(tail))
    body_sim = np.einsum('ij,kj->ik', latent, latent)[np.arange(len(titles))[:, None], dest]
    if not np.isfinite(body_sim).all() or np.max(np.abs(body_sim)) > 1.0001:
        raise ValueError('Некорректный косинус в LSA-представлении.')
    return (title_sim >= .18) | (body_sim >= .55)


def fit_relevance(dest, features, labels, seed):
    n = len(dest)
    src = np.arange(n)[:, None]
    folds = np.random.default_rng(seed).integers(10, size=(n, n), dtype=np.uint8)
    fold = folds[np.minimum(src, dest), np.maximum(src, dest)]
    fit = (dest >= 0) & (fold < 6)
    calibration = (dest >= 0) & (fold >= 6) & (fold < 8)
    holdout = (dest >= 0) & (fold >= 8)
    model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, learning_rate=.08,
                                           early_stopping=False, random_state=seed)
    model.fit(features[fit], labels[fit])
    scores = model.predict_proba(features.reshape(-1, features.shape[-1]))[:, 1].reshape(dest.shape)
    threshold = np.quantile(scores[calibration], .35)
    return scores, (dest >= 0) & (scores >= threshold), holdout, threshold
