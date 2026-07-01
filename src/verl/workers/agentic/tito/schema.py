from dataclasses import dataclass, field
from typing import List, Union, Dict, Optional, Any, Type

import numpy as np
from PIL.Image import Image
try:
    from sglang.srt.utils import ImageData
    _image_data_input_types: List[Type] = [Image, str, ImageData, Dict]
except ImportError:
    _image_data_input_types: List[Type] = [Image, str, Dict]

ImageDataInputItem = Union[*_image_data_input_types]
AudioDataInputItem = Union[str, Dict]
VideoDataInputItem = Union[str, Dict]

MultimodalDataInputItem = Union[
    ImageDataInputItem, VideoDataInputItem, AudioDataInputItem
]

MultimodalDataInputFormat = Union[
    List[List[MultimodalDataInputItem]],
    List[MultimodalDataInputItem],
    MultimodalDataInputItem,
]


@dataclass
class MessageItem:
    """
        /generate api
        refer to python/sglang/srt/managers/io_struct.py GenerateReqInput
    """
    # index in request.messages
    index: int
    # {"role": "xxx", "content": "xxx"}
    message: dict
    image_data: Optional[MultimodalDataInputFormat] = None
    video_data: Optional[MultimodalDataInputFormat] = None
    audio_data: Optional[MultimodalDataInputFormat] = None
    # The modalities of the image data [image, multi-images, video]
    modalities: Optional[List[str]] = None
    # output data
    token_ids: Optional[List[int]] = None
    logprobs: Optional[List[float]] = None
    # processor output
    processor_output: Optional[Any] = None
    # only assistant msg_item records routed_experts
    # records the newly added routed_experts for this turn
    routed_experts: Optional[np.ndarray] = None

    @property
    def role(self):
        return self.message["role"]

@dataclass
class ProcessedMessage:
    message: str
    image_data: Optional[Any] = None
    video_data: Optional[Any] = None
    audio_data: Optional[Any] = None
    modalities: List[str] = field(default_factory=list) 

@dataclass
class MessageProcessResult:
    processed_messages: List[ProcessedMessage]