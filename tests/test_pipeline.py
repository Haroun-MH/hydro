import pandas as pd
import unittest
import numpy as np
from pathlib import Path

from src.validation import (
    validate_chronological_split,
    validate_multimodal_index,
    validate_timeseries,
)
from src.fusion import fuse
from src.alignment import build_multimodal_index


class PipelineQualityTests(unittest.TestCase):
    def test_timeseries_quality_report(self):
        data = pd.DataFrame(
        {
            "station_code": ["TEST", "TEST"],
            "datetime_utc": ["2026-01-01T00:00:00Z", "2026-01-01T00:10:00Z"],
            "H_m": [1.0, 1.1],
            "Q_m3_s": [2.0, 2.1],
            "H_m_missing": [False, True],
            "Q_m3_s_missing": [False, False],
        }
    )
        report = validate_timeseries(data, {"resample_frequency": "10min"})
        self.assertEqual(report["rows"], 2)
        self.assertEqual(report["missing_rate"]["H_m_missing"], 0.5)

    def test_timeseries_rejects_duplicate_timestamps(self):
        data = pd.DataFrame(
        {
            "station_code": ["TEST", "TEST"],
            "datetime_utc": ["2026-01-01T00:00:00Z"] * 2,
            "H_m": [1.0, 1.1],
            "Q_m3_s": [2.0, 2.1],
            "H_m_missing": [False, False],
            "Q_m3_s_missing": [False, False],
        }
    )
        with self.assertRaisesRegex(ValueError, "dupliqués"):
            validate_timeseries(data, {"resample_frequency": "10min"})

    def test_multimodal_index_requires_timeseries_keys(self):
        timeseries = pd.DataFrame({
            "station_code": ["TEST"],
            "datetime_utc": ["2026-01-01T00:00:00Z"],
        })
        index = pd.DataFrame({
            "datetime_utc": ["2026-01-01T00:10:00Z"],
            "station_code": ["TEST"],
            "image_present": [False],
            "image_path": [None],
        })
        with self.assertRaisesRegex(ValueError, "absents"):
            validate_multimodal_index(index, timeseries)

    def test_chronological_split_boundaries(self):
        timestamps = pd.Series([
            "2026-01-01T00:00:00Z",
            "2026-01-02T00:00:00Z",
            "2026-01-03T00:00:00Z",
        ])
        report = validate_chronological_split(
            timestamps,
            "2026-01-02T00:00:00Z",
            "2026-01-03T00:00:00Z",
        )
        self.assertEqual(report["rows"], 3)

    def test_fusion_output_dimensions_and_missing_mask(self):
        temporal = np.ones((2, 64), dtype=np.float32)
        image = np.full((2, 64), 5.0, dtype=np.float32)
        present = np.array([True, False])
        delta = np.array([0.0, 120.0])
        missing = np.zeros(64, dtype=np.float32)

        fused = fuse(temporal, image, present, delta, missing)

        self.assertEqual(fused.shape, (2, 129))
        np.testing.assert_array_equal(fused[1, 64:128], missing)

    def test_multimodal_index_marks_missing_images(self):
        import tempfile
        timeseries = pd.DataFrame({
            "datetime_utc": [
                "2026-01-01T00:00:00Z",
                "2026-01-01T00:10:00Z",
            ],
        })
        with tempfile.TemporaryDirectory() as directory:
            index = build_multimodal_index(
                timeseries,
                "TEST",
                Path(directory),
            )
        self.assertEqual(len(index), 2)
        self.assertFalse(index["image_present"].any())
