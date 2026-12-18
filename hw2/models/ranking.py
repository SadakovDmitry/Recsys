"""Ранжирование наблюдаемых оценок и сборка персональных рекомендаций."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


def encode_context(history, index, uid, seed, max_anchors):
    seen = np.zeros(len(index), dtype=bool)
    known = sorted(index[i] for i in history if i in index)
    seen[known] = True
    positive = sorted(index[i] for i, v in history.items() if v == 1 and i in index)
    rng = np.random.default_rng(np.random.SeedSequence([seed, uid % 2**64]))
    anchors = rng.permutation(positive)[:max_anchors].astype(int)
    return seen, anchors


def edges(context, dest, mask):
    seen, anchors = context
    row, col = np.where(mask[anchors] & ~seen[dest[anchors]])
    source = anchors[row]
    return source, col, dest[source, col]


def fit_boost(x, y, seed):
    model = HistGradientBoostingClassifier(max_iter=100, learning_rate=.07, max_leaf_nodes=15,
                                           l2_regularization=2, early_stopping=False, random_state=seed)
    return model.fit(np.concatenate(x), np.concatenate(y))


def observed_pairs(users, contexts, targets, dest, keep, pair_features):
    xx, yy = [], []
    for u in users:
        source, col, item = edges(contexts[u], dest, keep)
        y = targets[u][item]
        rated = y >= 0
        if rated.any():
            xx.append(pair_features[source[rated], col[rated]])
            yy.append(y[rated])
    return xx, yy


def user_pool(context, dest, mask, retrieval, rel, attr, log_likes, rate, limit):
    source, col, item = edges(context, dest, mask)
    candidates, inv, counts = np.unique(item, return_inverse=True, return_counts=True)

    def peak(values):
        out = np.zeros(len(candidates))
        np.maximum.at(out, inv, values)
        return out

    def mean(values):
        return np.bincount(inv, weights=values, minlength=len(candidates)) / counts

    r, a = rel[source, col], attr[source, col]
    retrieval_score = peak(retrieval[source, col]) + .008 * np.log1p(counts)
    # Один и тот же бюджет и порядок отбора до ранжирования.
    chosen = np.lexsort((candidates, -retrieval_score))[:limit]
    features = np.column_stack((peak(r), mean(r), peak(a), mean(a), np.log1p(counts),
                                retrieval_score, log_likes[candidates], rate[candidates]))
    return candidates[chosen], features[chosen]


def score_order(items, score):
    return items[np.lexsort((items, -score))]


def top_metrics(ranked, relevant, k):
    selected = ranked[:k]
    hits = np.fromiter((i in relevant for i in selected), dtype=float, count=len(selected))
    discount = 1 / np.log2(np.arange(k) + 2)
    return (np.dot(hits, discount[:len(hits)]) / discount[:min(k, len(relevant))].sum(),
            hits.sum() / len(relevant))
