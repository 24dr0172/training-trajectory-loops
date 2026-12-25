"""Compute weight distances from the Gram matrix of parameter changes."""
from legacy_geometry import anchored, step_gram

def distance(weights):
    return anchored(step_gram(weights))
