"""
Req-TF-IDF: Domain-Adapted Term-Weighting Foundation for Software Requirements Engineering.
"""

from .req_tfidf import (
    ReqTFIDFVectorizer,
    SoftwareReqVectorizer,
    PURE_RE_150_PRIORS,
    PURE_RE_600_PRIORS,
    ISO_IEC_25010_PRIORS,
    DEFAULT_MODAL_PRIORS,
    augment_re_structural_tokens,
)

__version__ = "1.1.0"
__author__ = "Umer Tanveer"
__license__ = "MIT"

__all__ = [
    "SoftwareReqVectorizer",
    "ReqTFIDFVectorizer",
    "PURE_RE_150_PRIORS",
    "PURE_RE_600_PRIORS",
    "ISO_IEC_25010_PRIORS",
    "DEFAULT_MODAL_PRIORS",
    "augment_re_structural_tokens",
    "RobustCorpusHarvester",
    "RequirementsHarvester",
]


def __getattr__(name: str):
    """Lazily load corpus harvester utilities so vectorizer imports stay lightweight."""
    if name in ("RobustCorpusHarvester", "RequirementsHarvester"):
        from .corpus_harvester import RobustCorpusHarvester
        return RobustCorpusHarvester
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals().keys()) + ["RobustCorpusHarvester", "RequirementsHarvester"])
