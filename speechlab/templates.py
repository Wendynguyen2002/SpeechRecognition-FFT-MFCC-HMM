"""Mean-template and per-vowel K-means nearest centroid classifiers."""
import numpy as np
from sklearn.cluster import KMeans
from .data import VOWELS


def average_templates(features):
    """Each speaker/file has equal weight independent of duration."""
    models={}
    for label in VOWELS:
        files=[np.mean(f,axis=0) for f,y in features if y==label]
        if not files: raise ValueError(f'No examples for {label}')
        models[label]=np.mean(files, axis=0)
    return models


def kmeans_templates(features, k=2, seed=42):
    models={}
    for label in VOWELS:
        frames=np.vstack([f for f,y in features if y==label])
        if len(frames)<k: raise ValueError('Not enough frames')
        models[label]=KMeans(n_clusters=k, n_init=10, random_state=seed).fit(frames).cluster_centers_
    return models


def predict_euclidean(frames, models):
    """Teacher asks for mean test vector and minimum Euclidean distance."""
    test=np.mean(frames,axis=0)
    d={y:float(np.min(np.linalg.norm(np.atleast_2d(v)-test,axis=1))) for y,v in models.items()}
    return min(d,key=d.get),d
