"""Run with the QGIS Python interpreter and QT_QPA_PLATFORM=offscreen."""
import csv
import os
import tempfile
import time
import unittest
from pathlib import Path
from string import Formatter
from xml.etree import ElementTree
from unittest.mock import Mock, patch

import numpy as np
from osgeo import gdal, osr
from qgis.core import QgsApplication, QgsRasterLayer, QgsProject, QgsPointXY, QgsVectorLayer
from qgis.PyQt.QtGui import QPalette, QColor
from qgis.gui import QgsMapCanvas, QgsCollapsibleGroupBox
from qgis.PyQt.QtWidgets import QMainWindow, QScrollArea, QCheckBox

from geo_magic_wand.plugin import GeoMagicWand
from geo_magic_wand.i18n import install, remove, text
from geo_magic_wand.presets import profile_options


class TernaryClickTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QgsApplication([], False)
        cls.app.initQgis()
        font = cls.app.font()
        font.setPointSize(10)
        cls.app.setFont(font)

    def test_compat_enums_with_qgis_api(self):
        from qgis.analysis import QgsGeometrySnapper
        from qgis.core import (
            QgsFeature, QgsField, QgsFieldConstraints, QgsGeometry,
        )
        from geo_magic_wand.compat import (
            CONSTRAINT_UNIQUE, DISTANCE_METERS, FIELD_EDIT, FIELD_INT,
            FIELD_PROVIDER, SNAP_CLOSEST,
        )

        layer = QgsVectorLayer(
            'LineString?crs=EPSG:32623&field=code:integer', 'fault', 'memory'
        )
        self.assertEqual(layer.crs().mapUnits(), DISTANCE_METERS)
        self.assertEqual(layer.fields().fieldOrigin(0), FIELD_PROVIDER)
        self.assertTrue(layer.startEditing())
        self.assertTrue(layer.addAttribute(QgsField('unit', FIELD_INT)))
        self.assertEqual(layer.fields().fieldOrigin(1), FIELD_EDIT)
        constraints = QgsFieldConstraints()
        constraints.setConstraint(CONSTRAINT_UNIQUE)
        self.assertTrue(constraints.constraints() & CONSTRAINT_UNIQUE)
        fault = QgsFeature(layer.fields())
        fault.setGeometry(QgsGeometry.fromWkt('LINESTRING (0 0, 4 0)'))
        self.assertTrue(layer.addFeature(fault))
        snapped = QgsGeometrySnapper(layer).snapGeometry(
            QgsGeometry.fromWkt('POINT (0.1 0.1)'), 0.5, SNAP_CLOSEST
        )
        self.assertAlmostEqual(snapped.distance(fault.geometry()), 0.0)

    def test_compact_dock(self):
        window, canvas = QMainWindow(), QgsMapCanvas()
        iface = Mock()
        iface.mapCanvas.return_value = canvas
        iface.mainWindow.return_value = window
        iface.addDockWidget.side_effect = window.addDockWidget
        window.setCentralWidget(canvas)
        window.resize(1366, 768)
        wand = GeoMagicWand(iface)
        wand.build()
        window.show()
        self.app.processEvents()
        sections = wand.dock.findChildren(QgsCollapsibleGroupBox)
        self.assertGreaterEqual(len(sections), 4)
        self.assertTrue(all(box.isCollapsed() for box in sections))
        self.assertTrue(all(w.isVisible() for w in (wand.tol, wand.smooth, wand.pick, wand.save)))
        scroll = wand.dock.findChild(QScrollArea)

        self.app.processEvents()
        self.assertLess(wand.dock.width(), 480)
        self.assertEqual(scroll.horizontalScrollBar().maximum(), 0)
        _, weight, _, holder = wand.extra[0]
        toggle = holder.findChild(QCheckBox)
        weight.setValue(37)
        toggle.click()
        self.assertEqual(weight.value(), 0)
        toggle.click()
        self.assertEqual(weight.value(), 37)
        window.close()

    def test_dark_palette_and_portuguese_controls(self):
        window, canvas = QMainWindow(), QgsMapCanvas()
        palette = window.palette()
        roles = QPalette.ColorRole
        palette.setColor(roles.Window, QColor('#262626'))
        palette.setColor(roles.WindowText, QColor('#eeeeee'))
        window.setPalette(palette)
        iface = Mock()
        iface.mapCanvas.return_value = canvas
        iface.mainWindow.return_value = window
        iface.addDockWidget.side_effect = window.addDockWidget
        window.setCentralWidget(canvas)
        window.resize(1366, 768)
        with patch('geo_magic_wand.plugin.install', side_effect=lambda: install('pt_BR')):
            wand = GeoMagicWand(iface)
        try:
            wand.build()
            window.show()
            self.app.processEvents()
            self.assertEqual(wand.pick.text(), 'Selecionar')
            self.assertEqual(wand.status.palette().color(roles.WindowText), QColor('#eeeeee'))
            idx = wand.profile.findData('high')
            wand.profile.setCurrentIndex(idx)
            wand.apply_profile(wand.profile.currentData())
            self.assertEqual(wand.grow_mode.currentIndex(), 3)
            self.assertEqual(wand.tol.value(), 85)
            self.assertIn('Anomalia alta', wand.status.text())
            scroll = wand.dock.findChild(QScrollArea)
            for group in wand.dock.findChildren(QgsCollapsibleGroupBox):
                group.setCollapsed(False)
                self.app.processEvents()
                self.app.processEvents()
                self.assertEqual(scroll.horizontalScrollBar().maximum(), 0, group.title())
                group.setCollapsed(True)
        finally:
            remove(wand.translator)
            window.close()

    def test_translation_catalogs(self):
        catalogs = Path(__file__).resolve().parents[1] / 'geo_magic_wand' / 'i18n'
        for locale, catalog in [('pt_BR', 'pt_BR'), ('en_GB', 'en'), ('de_DE', 'en')]:
            translator = install(locale)
            try:
                for msg in ElementTree.parse(catalogs / (catalog + '.ts')).iterfind('.//message'):
                    source = msg.findtext('source')
                    translated = text(source)
                    self.assertEqual(translated, msg.findtext('translation'))
                    def fields(template):
                        return sorted((k, f) for _, k, f, _ in Formatter().parse(template) if k is not None)
                    self.assertEqual(fields(source), fields(translated))
                self.assertEqual(profile_options()['high'][1], 3)
                self.assertEqual(profile_options()['high'][0],
                                 'Anomalia alta' if catalog == 'pt_BR' else 'High anomaly')
            finally:
                remove(translator)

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
            report = os.path.join(tmp, 'stats.csv')
            lang = install('pt_BR')
            try:
                with patch('geo_magic_wand.plugin.QFileDialog.getSaveFileName', return_value=(report, '')):
                    wand.export_stats()
                with open(report, encoding='utf-8-sig', newline='') as stream:
                    rows = list(csv.reader(stream, delimiter=';'))
                self.assertEqual(rows[0][1], 'Células válidas')
                self.assertEqual(len(rows), 4)
            finally:
                remove(lang)
            wand.attr_mode.setCurrentIndex(3)
            wand.insert()
            wand.fail.assert_not_called()
            target = wand.dest.currentLayer()
            self.assertIsInstance(target, QgsVectorLayer)
            self.assertTrue(target.isEditable())
            self.assertGreater(target.featureCount(), 0)
            target.undoStack().undo()
            self.assertEqual(target.featureCount(), 0)
            project.removeAllMapLayers()


if __name__ == '__main__':
    unittest.main()
