"""eegtda: topology of connectivity-state clouds in post-cardiac-arrest EEG.

See docs/plan.md for the agreed project plan and docs/pipeline.md for the stage map.
Heavy dependencies (mne, ripser, gudhi, kmapper, statsmodels) are imported lazily inside
functions so that the package imports quickly and the plumbing is testable without them.
"""

__version__ = "0.1.0"
