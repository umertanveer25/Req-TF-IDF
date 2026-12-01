"""
Req-TF-IDF: Domain-Adapted Term-Weighting Foundation for Software Requirements Engineering.
"""

from .req_tfidf import (
    ReqTFIDFVectorizer,
    ISO_IEC_25010_PRIORS,
    DEFAULT_MODAL_PRIORS
)
from .corpus_harvester import RobustCorpusHarvester

# Convenient alias
RequirementsHarvester = RobustCorpusHarvester

__version__ = "1.0.1"
__author__ = "Umer Tanveer"
__license__ = "MIT"

__all__ = [
    "ReqTFIDFVectorizer",
    "ISO_IEC_25010_PRIORS",
    "DEFAULT_MODAL_PRIORS",
    "RobustCorpusHarvester",
    "RequirementsHarvester"
]
