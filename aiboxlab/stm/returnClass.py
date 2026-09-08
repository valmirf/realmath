from typing import Optional
from pydantic import BaseModel

# Coordinates of the points of a bounding box
class Point(BaseModel):
    x: int
    y: int

# Coordinates of a bounding box
class BoundingBoxCoordinate(BaseModel):
    top_left: Point
    bottom_right: Point

# Item returned by the API
class Item(BaseModel):
    bb_coordinates: BoundingBoxCoordinate
    label: str
    prediction: str
    id: int


class Box(BaseModel):
    xyxy: list
    conf: list
    cls: list

class Boxes(BaseModel):
    boxes: Box


class ModelInfos(BaseModel):
    modelType: str
    ckpt: str
    configPath: str = None
    dictPath: str = None
    resize: tuple | str = None
    matrixPath: Optional[str] = None  # This allows matrixPath to be a string or None

class YoloModelInfos(BaseModel):
    modelType: str
    ckpt: str
    configPath: str
    ckpt2: Optional[str] = None
    configPath2: Optional[str] = None

class ConfigYaml(BaseModel):
    api_version: str
    api_version_id: str
    api_version_description: str

    detector: YoloModelInfos
    
    isolated_transcriptor: ModelInfos
    vertical_transcriptor: ModelInfos
    horizontal_transcriptor: ModelInfos