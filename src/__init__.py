from .req_tfidf import (
    ReqTFIDFVectorizer,
    SoftwareReqVectorizer,
    PURE_RE_150_PRIORS,
    PURE_RE_600_PRIORS,
    ISO_IEC_25010_PRIORS,
    DEFAULT_MODAL_PRIORS,
    augment_re_structural_tokens,
)

__version__ = "1.1.1"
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
    if name in ("RobustCorpusHarvester", "RequirementsHarvester"):
        from .corpus_harvester import RobustCorpusHarvester
        return RobustCorpusHarvester
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals().keys()) + ["RobustCorpusHarvester", "RequirementsHarvester"])
