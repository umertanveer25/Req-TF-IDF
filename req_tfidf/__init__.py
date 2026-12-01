"""
Req-TF-IDF: Domain-Adapted Term-Weighting Foundation for Software Requirements Engineering.
"""

from .req_tfidf import (
    ReqTFIDFVectorizer,
    PURE_RE_150_PRIORS,
    PURE_RE_600_PRIORS,
    ISO_IEC_25010_PRIORS,
    DEFAULT_MODAL_PRIORS,
    augment_re_structural_tokens,
)
from .corpus_harvester import RobustCorpusHarvester

# Convenient alias
RequirementsHarvester = RobustCorpusHarvester

__version__ = "1.0.2"
__author__ = "Umer Tanveer"
__license__ = "MIT"

__all__ = [
    "ReqTFIDFVectorizer",
    "PURE_RE_150_PRIORS",
    "PURE_RE_600_PRIORS",
    "ISO_IEC_25010_PRIORS",
    "DEFAULT_MODAL_PRIORS",
    "augment_re_structural_tokens",
    "RobustCorpusHarvester",
    "RequirementsHarvester",
]
