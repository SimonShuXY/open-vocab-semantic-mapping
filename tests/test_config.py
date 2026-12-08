"""配置数据结构与 JSON 配置加载单元测试。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from semantic_map.config import ProjectConfig, load_config


class TestConfig(unittest.TestCase):
    """验证默认配置、文本提示词生成与配置覆写校验。"""

    def test_default_config_and_text_prompt(self) -> None:
        cfg = load_config(None)
        self.assertIsInstance(cfg, ProjectConfig)
        self.assertEqual(cfg.camera.model_type, "fisheye")
        self.assertEqual(cfg.model.roi, (40, 200, 760, 690))

        # 默认跳过 background(0) 与 floor(1)
        prompt = cfg.semantics.build_text_prompt()
        self.assertNotIn("background", prompt)
        self.assertNotIn("floor", prompt)
        self.assertIn("red fire box", prompt)
        self.assertTrue(prompt.endswith(" . "))

    def test_load_json_override(self) -> None:
        override = {
            "model": {"box_threshold": 0.35, "roi": [10, 20, 300, 400]},
            "mapping": {"floor_z_threshold": -0.45, "visualize": False},
            "camera": {"use_right_camera": True},
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "custom.json"
            cfg_path.write_text(json.dumps(override), encoding="utf-8")
            cfg = load_config(str(cfg_path))

        self.assertAlmostEqual(cfg.model.box_threshold, 0.35)
        self.assertEqual(cfg.model.roi, (10, 20, 300, 400))
        self.assertAlmostEqual(cfg.mapping.floor_z_threshold, -0.45)
        self.assertFalse(cfg.mapping.visualize)
        self.assertTrue(cfg.camera.use_right_camera)

    def test_unknown_key_raises_key_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "bad.json"
            cfg_path.write_text(json.dumps({"unknown_section": {}}), encoding="utf-8")
            with self.assertRaises(KeyError):
                load_config(str(cfg_path))


if __name__ == "__main__":
    unittest.main()
