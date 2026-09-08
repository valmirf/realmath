import abc

import numpy as np
from onnxruntime import InferenceSession

from aiboxlab.stm import resources


StructuredImageViews = list[list[list[np.ndarray]]]
StructuredBoundingBoxes = list[list[tuple[list[tuple[int, int]], int, float]]]  # (top_left, bottom_right, label, confidence)
StructuredPipelineOutput = list[list[tuple[list[tuple[int, int]], int, float, str]]]  # (top_left, bottom_right, label, confidence, extra_string)



class OnnxModel(abc.ABC):
    resource: str = ''
    def __init__(self, model_path: str | None = None) -> None:
        self.session = InferenceSession(model_path or resources.get(self.resource))
        self.model_input = self.session.get_inputs()[0]
        self.model_output = self.session.get_outputs()[0]

    def inference(self, image: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.model_input.name: image})[0]


class Preprocessor():
    """Handwriten Mathematical Expression Preprocessor"""
    
    @abc.abstractmethod
    def __call__(self, images: np.ndarray | StructuredImageViews) -> StructuredImageViews:
        """Preprocess an image"""


class Processor(OnnxModel):
    """Handwriten Mathematical Expression Processor"""
    @abc.abstractmethod
    def __call__(self, images: StructuredImageViews) -> StructuredImageViews:
        """Process image"""


class Detector(OnnxModel):
    """Handwriten Mathematical Expression Detector"""
    @abc.abstractmethod
    def __call__(self, image: np.ndarray | StructuredImageViews) -> tuple[StructuredImageViews, StructuredBoundingBoxes]:
        """Detect Mathematical Expression (vertical, horizontal and isolated)"""

class Transcriptor(OnnxModel):
    """Handwriten Mathematical Expression Transcriptor"""
    @abc.abstractmethod
    def __call__(self, image: tuple[StructuredImageViews, StructuredBoundingBoxes]) -> StructuredPipelineOutput:
        """Transcribe Text Objects"""


class Pipeline:
    def __init__(self, *pipeline: OnnxModel):
        self.pipeline = pipeline

    def __call__(self, image: np.ndarray) -> str:
        x = image
        for func in self.pipeline:
            x = func(x)
        return x

