"""2D 感知与开放词汇语义分割子包。"""

from .grounded_sam import (
    GroundedSAMSegmenter,
    downsample_grayscale_mask,
    is_box_in_roi,
    parse_phrase_label,
    save_mask_data,
)

__all__ = [
    "GroundedSAMSegmenter",
    "downsample_grayscale_mask",
    "is_box_in_roi",
    "parse_phrase_label",
    "save_mask_data",
]
