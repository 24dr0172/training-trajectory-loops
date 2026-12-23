"""Expose the archived weight distance calculation under its original laptop name."""
from legacy_geometry import anchored, step_gram

def distance(weights):
    return anchored(step_gram(weights))
