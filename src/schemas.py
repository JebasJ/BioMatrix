"""Validated observation and inference contracts shared by the pipeline and API."""

from typing import Literal

from pydantic import BaseModel, Field

Modality = Literal["audio", "image"]
Classification = Literal["known", "unknown", "noise", "ambiguous"]


class Observation(BaseModel):
    id: str
    modality: Modality
    source: str
    path: str
    group_id: str
    split: Literal["train", "validation", "test", "unlabelled"]
    labels: list[str] = Field(default_factory=list)
    kind: Literal["known", "unknown", "noise", "unlabelled"]
    offset: float = Field(default=0, ge=0)
    duration: float | None = Field(default=None, gt=0)
    timestamp: str | None = None
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    location_precision: str | None = None
    source_id: str | None = None
    license: str | None = None
    source_url: str | None = None
    annotation_strength: Literal["strong", "weak", "unlabelled"] = "strong"


class Candidate(BaseModel):
    species: str
    confidence: float = Field(ge=0, le=1)
    modalities: list[Modality] = Field(default_factory=list)


class Segment(BaseModel):
    start: float
    end: float
    classification: Classification
    candidates: list[Candidate] = Field(default_factory=list)
    novelty_score: float = Field(ge=0, le=1)
    noise_score: float = Field(ge=0, le=1)


class ImageRegion(BaseModel):
    box: list[float]
    category: str
    confidence: float = Field(ge=0, le=1)
    candidates: list[Candidate] = Field(default_factory=list)


class GlobalMatch(BaseModel):
    source: Literal["birdnet_v3_global", "perch_v2_global", "animalclap_open_vocab", "bioclip2_atlas"]
    source_label: str
    scientific_name: str
    common_name: str
    taxon_group: str
    score: float = Field(ge=-1, le=1)
    score_kind: Literal["raw_probability", "cosine_similarity"]
    in_trained_vocab: bool
    in_atlas: bool
    atlas_slug: str | None = None
    strong_match: bool
    corroborating_sources: list[str] = Field(default_factory=list)


class VisualHint(GlobalMatch):
    source: Literal["bioclip2_atlas"] = "bioclip2_atlas"
    source_label: str = "BioCLIP-2 (178 atlas)"
    score_kind: Literal["cosine_similarity"] = "cosine_similarity"
    in_atlas: bool = True
    scientific_name: str
    common_name: str
    atlas_slug: str
    in_trained_vocab: bool
    similarity: float = Field(ge=-1, le=1, description="Raw cosine, not a probability")


class LookalikeReview(BaseModel):
    competitor: VisualHint
    predicted_species: str
    cosine_margin: float


class ModalityEvidence(BaseModel):
    global_matches: list[GlobalMatch] = Field(default_factory=list)
    vision_version: str | None = None
    vision_class_count: int | None = Field(default=None, gt=0)
    zero_shot_hints: list[VisualHint] = Field(default_factory=list)
    corroboration_warning: LookalikeReview | None = None
    suppressed_reason: str | None = None
    modality: Modality
    classification: Classification
    candidates: list[Candidate] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)
    novelty_score: float = Field(ge=0, le=1)
    noise_score: float = Field(ge=0, le=1)
    quality: float = Field(ge=0, le=1)
    decision_margin: float | None = Field(default=None, ge=0, le=1)
    segments: list[Segment] = Field(default_factory=list)
    regions: list[ImageRegion] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class Prediction(BaseModel):
    classification: Classification
    candidates: list[Candidate] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)
    novelty_score: float = Field(ge=0, le=1)
    noise_score: float = Field(ge=0, le=1)
    investigation_priority: float = Field(ge=0, le=1)
    modalities: list[ModalityEvidence] = Field(default_factory=list)
    ecological_context: list[dict] = Field(default_factory=list)
    explanation: str
    explanation_source: str = "local evidence rules"
    conflict: bool = False
    confidence_cap: float | None = None
