"""2D 感知后处理辅助函数（标签解析、ROI 过滤、掩码落盘）单元测试。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from semantic_map.perception.grounded_sam import (
    downsample_grayscale_mask,
    is_box_in_roi,
    parse_phrase_label,
    save_mask_data,
)


class TestGroundedSAMUtils(unittest.TestCase):
    """验证无需 GPU 依赖的 2D 分割后处理纯逻辑。"""

    def test_parse_phrase_label(self) -> None:
        self.assertEqual(parse_phrase_label("red fire box(0.78)"), ("red fire box", 0.78))
        self.assertEqual(parse_phrase_label("chair"), ("chair", None))
        # 包含括号的异常字符串也能稳健处理
        self.assertEqual(parse_phrase_label("box (small)(0.51)"), ("box (small)", 0.51))

    def test_is_box_in_roi(self) -> None:
        roi = (40, 200, 760, 690)
        self.assertTrue(is_box_in_roi([100, 250, 200, 350], roi))
        self.assertFalse(is_box_in_roi([0, 0, 20, 20], roi))

    def test_downsample_grayscale_mask_nearest_preserves_labels(self) -> None:
        mask = np.zeros((20, 20), dtype=np.uint8)
        mask[:, 10:] = 5
        down = downsample_grayscale_mask(mask, scale=0.5, method="nearest")
        self.assertEqual(down.shape, (10, 10))
        self.assertEqual(set(np.unique(down).tolist()), {0, 5})

    def test_save_mask_data_outputs_and_skips_unknown_label(self) -> None:
        img = np.zeros((32, 48, 3), dtype=np.uint8)
        mask_valid = np.zeros((1, 32, 48), dtype=bool)
        mask_valid[0, 5:15, 10:20] = True
        mask_unknown = np.ones((1, 32, 48), dtype=bool)

        name2val = {"background": 0, "chair": 4}
        with tempfile.TemporaryDirectory() as tmpdir:
            out = save_mask_data(
                output_dir=tmpdir,
                mask_list=[mask_valid, mask_unknown],
                label_list=["chair(0.82)", "cabinet desk(0.55)"],
                name_to_value=name2val,
                img_raw_rgb=img,
                frame_id=12345,
                side="left",
            )
            self.assertEqual(out.shape, (32, 48))
            self.assertEqual(int(out[10, 15]), 4)
            self.assertEqual(int(out[0, 0]), 0)

            root = Path(tmpdir)
            self.assertTrue((root / "left" / "mask" / "12345.png").is_file())
            self.assertTrue((root / "left" / "mask_color" / "12345.png").is_file())
            self.assertTrue((root / "left" / "raw_img" / "12345.jpg").is_file())
            legend = json.loads((root / "legend.json").read_text(encoding="utf-8"))
            self.assertEqual(len(legend), 2)


if __name__ == "__main__":
    unittest.main()
