"""Run with the QGIS Python interpreter and QT_QPA_PLATFORM=offscreen."""
import os
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np
from osgeo import gdal, osr
from qgis.core import QgsApplication, QgsRasterLayer, QgsProject, QgsPointXY
from qgis.gui import QgsMapCanvas
from qgis.PyQt.QtWidgets import QMainWindow

from geo_magic_wand.plugin import GeoMagicWand


class TernaryClickTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QgsApplication([], False)
        cls.app.initQgis()

    def test_click_reuse_and_cancel(self):
        with tempfile.TemporaryDirectory() as tmp:
            uri = os.path.join(tmp, 'ternary.tif')
            ds = gdal.GetDriverByName('GTiff').Create(uri, 128, 128, 3, gdal.GDT_Float32)
            crs = osr.SpatialReference()
            crs.ImportFromEPSG(31983)
            ds.SetProjection(crs.ExportToWkt())
            ds.SetGeoTransform((500000, 10, 0, 7500000, 0, -10))
            y, x = np.indices((128, 128))
            expected = [(x + y * i).astype('float32') for i in (1, 2, 3)]
            for i, array in enumerate(expected, 1):
                ds.GetRasterBand(i).WriteArray(array)
            ds = None
            project = QgsProject.instance()
            layer = QgsRasterLayer(uri, 'RGB')
            project.addMapLayer(layer)
            self.addCleanup(project.removeAllMapLayers)
            window, canvas = QMainWindow(), QgsMapCanvas()
            iface = Mock()
            iface.mapCanvas.return_value = canvas
            iface.mainWindow.return_value = window
            canvas.setDestinationCrs(layer.crs())
            canvas.setExtent(layer.extent())
            wand = GeoMagicWand(iface)
            wand.build()
            wand.fail = Mock()
            for i in range(4):
                if i:
                    wand.add_raster()
                selector, weight, band, holder = wand.extra[i]
                selector.setLayer(layer)
                band.setValue(max(1,i))
                weight.setValue(100 if i else 0)
            wand.sl.setLayer(None)
            point = [QgsPointXY(500640, 7499360)]

            def wait():
                end = time.monotonic() + 15
                while wand.raster_task is not None and time.monotonic() < end:
                    self.app.processEvents()
                    time.sleep(.001)
                self.assertIsNone(wand.raster_task)
                wand.fail.assert_not_called()

            with patch('geo_magic_wand.raster_work.gdal.Open', wraps=gdal.Open) as opened:
                wand.apply_click(point, 'replace', False)
                self.assertIsNotNone(wand.raster_task)
                wait()
                context = wand.context
                self.assertEqual(opened.call_count, 1)
                for actual, original in zip(context['arrays'], expected):
                    np.testing.assert_array_equal(actual, original)
                wand.apply_click(point, 'add', False)
                self.assertIs(wand.context, context)
                self.assertEqual(opened.call_count, 1)
                saved = wand.history.current.copy()
                weight.setValue(71)
                wand.apply_click(point, 'replace', False)
                wand.cancel_raster_task()
                wait()
                self.assertIs(wand.context, context)
                np.testing.assert_array_equal(wand.history.current, saved)
            project.removeAllMapLayers()


if __name__ == '__main__':
    unittest.main()
