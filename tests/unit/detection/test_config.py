"""Unit tests for detection YAML config loading."""

from __future__ import annotations

import unittest
from pathlib import Path

from tracer.detection.config import load_detection_config


class ConfigTests(unittest.TestCase):
    """Verify default.yaml parses cleanly into DetectionConfig."""

    def test_loads_default_yaml(self) -> None:
        cfg_path = Path("configs/detection/default.yaml")
        cfg = load_detection_config(cfg_path)
        self.assertEqual(cfg.splitting.protocol, "A")
        self.assertEqual(cfg.base_detector.m_top, 600)
        self.assertEqual(cfg.echo.num_crops, 8)
        self.assertEqual(cfg.spectral.num_radial_bins, 16)
        self.assertEqual(cfg.fusion.mode, "row4_base_echo_spectral")


if __name__ == "__main__":
    unittest.main()
