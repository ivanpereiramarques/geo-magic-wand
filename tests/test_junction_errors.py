import unittest
from unittest.mock import patch

from qgis.core import QgsGeometry
from geo_magic_wand import structural


class JunctionErrorTest(unittest.TestCase):
    def smooth_with_error(self, error):
        face = QgsGeometry.fromWkt("POLYGON ((0 0, 4 0, 4 3, 2 4, 0 3, 0 0))")
        fault = QgsGeometry.fromWkt("LINESTRING (0 0, 4 0)")
        ring = structural.coords(face.asPolygon()[0])
        with patch.object(structural, "coords", side_effect=[ring, error, error]):
            parts, changes = structural.soften_junctions([face], [fault], 1, None)
        self.assertEqual(changes, 0)
        self.assertTrue(parts[0].equals(face))

    def test_numeric_error_retains_face_and_reports_location(self):
        with self.assertLogs(structural.__name__, level="WARNING") as logs:
            self.smooth_with_error(ValueError("invalid coordinates"))
        self.assertIn("face 0, ring 0", logs.output[0])
        self.assertIn("invalid coordinates", logs.output[0])

    def test_unexpected_error_propagates(self):
        with self.assertRaisesRegex(RuntimeError, "unexpected failure"):
            self.smooth_with_error(RuntimeError("unexpected failure"))
