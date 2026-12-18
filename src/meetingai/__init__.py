"""MeetingAI: Intelligent Meeting Assistant backend package."""

from meetingai.config import AMISplitConfig, MeetingAIConfig, load_config
from meetingai.pipeline import MeetingAIPipeline, process_meeting
from meetingai.schemas import (
    AudioFeatures,
    InvalidAudioError,
    PipelineRequest,
    PipelineResult,
    SpeakerTurn,
    TimeSegment,
    TranscriptEntry,
    VADConfig,
    format_timestamp,
)

__all__ = [
    "AMISplitConfig",
    "AudioFeatures",
    "InvalidAudioError",
    "MeetingAIConfig",
    "MeetingAIPipeline",
    "PipelineRequest",
    "PipelineResult",
    "SpeakerTurn",
    "TimeSegment",
    "TranscriptEntry",
    "VADConfig",
    "format_timestamp",
    "load_config",
    "process_meeting",
]
