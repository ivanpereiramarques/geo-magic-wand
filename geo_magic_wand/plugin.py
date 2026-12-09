from .i18n import install, remove, text
from functools import wraps
from time import perf_counter
from .raster_work import measure, prepare_rasters, PreparationCanceled
import math
import json
import traceback
import csv
import os
from .vector_cut import (
    clicked_faces,
    finish_independent_block,
    close_neighbor_gaps,
)
from .barrier_graph import blocked_links, reachable, component_labels
from .advanced import (
    morphology,
    remove_component,
    similarity,
    contact_cost,
    route,
)
from .structural import manual_exact, protect_finish, finish_components
from scipy import ndimage as ndi
from .presets import DEFAULTS, profile_options, MODE_TOLERANCES
from .geometry_tools import SCALES, cut_keep, stats_rows
from .grid_plan import plan_grid, same_grid
import numpy as np
from osgeo import gdal, ogr, osr
from qgis.PyQt.QtCore import Qt, QTimer, QSettings, QSize, QLocale
from .compat import (
    GEOMETRY,
    LAYER_FILTER,
    DISTANCE_METERS,
    FIELD_PROVIDER,
    FIELD_EDIT,
    CONSTRAINT_UNIQUE,
    SNAP_CLOSEST,
    FIELD_INT,
    FIELD_DOUBLE,
)
from qgis.PyQt.QtGui import QColor, QIcon

try:
    from qgis.PyQt.QtGui import QAction
except ImportError:
    from qgis.PyQt.QtWidgets import QAction
from qgis.PyQt.QtWidgets import (
    QDockWidget,
    QWidget,
    QVBoxLayout,
    QFormLayout,
    QHBoxLayout,
    QSpinBox,
    QDoubleSpinBox,
    QComboBox,
    QCheckBox,
    QPushButton,
    QSizePolicy,
    QStyle,
    QLabel,
    QApplication,
    QScrollArea,
    QSlider,
    QGroupBox,
    QInputDialog,
    QDialog,
    QPlainTextEdit,
    QColorDialog,
    QFileDialog,
    QProgressDialog,
)
from qgis.core import (
    QgsApplication,
    QgsTask,
    QgsProject,
    QgsCoordinateTransform,
    QgsRectangle,
    QgsPointXY,
    QgsGeometry,
    QgsFeature,
    QgsFeatureRequest,
    QgsVectorLayer,
    QgsVectorLayerUtils,
    QgsWkbTypes,
    QgsMessageLog,
    Qgis,
    QgsRasterLayer,
    QgsField,
    QgsFillSymbol,
    QgsRendererCategory,
    QgsCategorizedSymbolRenderer,
)
from qgis.gui import (
    QgsCollapsibleGroupBox,
    QgsMapLayerComboBox,
    QgsMapTool,
    QgsRubberBand,
)
from qgis.analysis import QgsGeometrySnapper
from .engine import (
    features,
    refine,
    auto_domains,
    MaskHistory,
    cleanup_mask,
    brush_mask,
    cell_inside,
    click_problem,
    grow_adaptive,
    expanded_history,
)

MAX_CELLS = 3000000
PLUGIN_VERSION = '0.7.2'


def spin(lo, hi, val, suffix='', step=1):
    s = QSpinBox()
    s.setRange(lo, hi)
    s.setValue(val)
    s.setSuffix(suffix)
    s.setSingleStep(step)
    return s


class WandScrollArea(QScrollArea):
    def sizeHint(self):
        return QSize(468, 540)


class OptionsGroup(QgsCollapsibleGroupBox):
    def minimumSizeHint(self):
        size = super().minimumSizeHint()
        if self.isCollapsed():
            size.setWidth(
                self.fontMetrics().horizontalAdvance(self.title()) + 32
            )
        return size


def section(title):
    box = OptionsGroup(title)
    box.setSaveCollapsedState(False)
    box.setCollapsed(True)
    return box


def compact_combo(combo):
    combo.setSizeAdjustPolicy(
        QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
    )
    combo.setMinimumContentsLength(4)
    combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)


def selector(kind, optional=False):
    s = QgsMapLayerComboBox()
    s.setFilters(kind)
    s.setAllowEmptyLayer(optional)
    if optional:
        s.setLayer(None)
    return s


def transform(src, dst):
    return QgsCoordinateTransform(src, dst, QgsProject.instance())


def work_crs(canvas, k):
    for crs in (canvas.mapSettings().destinationCrs(), k.crs()):
        if (
            crs.isValid()
            and not crs.isGeographic()
            and crs.mapUnits() == DISTANCE_METERS
        ):
            return crs
    raise ValueError(
        text(
            'Set the project CRS to a projected CRS in metres, such as the '
            'local UTM zone.'
        )
    )


def to_extent(rect, src, dst):
    return (
        transform(src, dst).transformBoundingBox(rect)
        if src != dst
        else QgsRectangle(rect)
    )


def performance(message):
    QgsMessageLog.logMessage(
        message, text('Geo Magic Wand · performance'), Qgis.MessageLevel.Info
    )


def timed(stage):
    def decorate(function):
        @wraps(function)
        def measured(*args, **kwargs):
            records = []
            try:
                with measure(records, text(stage)):
                    return function(*args, **kwargs)
            finally:
                performance(records[0])

        return measured

    return decorate


def raster_source(layer, band):
    if not layer.crs().isValid():
        raise ValueError(text('Raster has no valid CRS: ') + layer.name())
    return layer.source(), layer.name(), layer.crs().toWkt(), band


def raster_worker(task, arguments, records):
    return prepare_rasters(
        *arguments, records, task.setProgress, task.isCanceled
    )


def memory_raster(grid):
    x0, y0, x1, y1, nx, ny, crs = grid
    d = gdal.GetDriverByName('MEM').Create('', nx, ny, 1, gdal.GDT_Byte)
    d.SetGeoTransform((x0, (x1 - x0) / nx, 0, y1, 0, -(y1 - y0) / ny))
    d.SetProjection(crs.toWkt())
    d.GetRasterBand(1).Fill(0)
    return d


def geometries(layer, grid, selected=False, exclude=None):
    if layer is None:
        return []
    crs = grid[-1]
    if not layer.crs().isValid():
        raise ValueError(
            text('Vector layer has no valid CRS: ') + layer.name()
        )
    rect = QgsRectangle(*grid[:4])
    query = to_extent(rect, crs, layer.crs())
    req = QgsFeatureRequest().setFilterRect(query).setNoAttributes()
    if selected and not layer.selectedFeatureCount():
        raise ValueError(
            text(
                'Select structures in the layer or clear the selected-only '
                'option.'
            )
        )
    ids = set(layer.selectedFeatureIds()) if selected else None
    tr = transform(layer.crs(), crs) if layer.crs() != crs else None
    out = []
    for f in layer.getFeatures(req):
        if f.id() == exclude or (ids is not None and f.id() not in ids):
            continue
        g = QgsGeometry(f.geometry())
        if g.isEmpty():
            continue
        if tr:
            g.transform(tr)
        if (
            not g.isGeosValid()
            and layer.geometryType() == GEOMETRY.PolygonGeometry
        ):
            g = g.makeValid()
        if not g.isEmpty():
            out.append(g)
    return out


def rasterize(geoms, grid, all_touched=True):
    d = memory_raster(grid)
    if not geoms:
        return d.ReadAsArray().astype(bool)
    v = ogr.GetDriverByName('Memory').CreateDataSource('')
    srs = osr.SpatialReference()
    srs.ImportFromWkt(grid[-1].toWkt())
    lyr = v.CreateLayer('geom', srs, ogr.wkbUnknown)
    for g in geoms:
        og = ogr.CreateGeometryFromWkb(bytes(g.asWkb()))
        if og is None:
            continue
        f = ogr.Feature(lyr.GetLayerDefn())
        f.SetGeometry(og)
        lyr.CreateFeature(f)
    code = gdal.RasterizeLayer(
        d,
        [1],
        lyr,
        burn_values=[1],
        options=['ALL_TOUCHED=TRUE'] if all_touched else [],
    )
    if code != 0:
        raise ValueError(text('Could not rasterize the geometries.'))
    return d.ReadAsArray().astype(bool)


def polygonize(mask, grid):
    d = memory_raster(grid)
    b = d.GetRasterBand(1)
    b.WriteArray(mask.astype(np.uint8))
    v = ogr.GetDriverByName('Memory').CreateDataSource('')
    lyr = v.CreateLayer('polygons', None, ogr.wkbPolygon)
    if gdal.Polygonize(b, b, lyr, -1, [], callback=None) != 0:
        raise ValueError(text('GDAL polygonization failed.'))
    gs = []
    for f in lyr:
        g = QgsGeometry()
        g.fromWkb(bytes(f.GetGeometryRef().ExportToWkb()))
        gs.append(g)
    if not gs:
        raise ValueError(text('No polygon was produced.'))
    return QgsGeometry.unaryUnion(gs) if len(gs) > 1 else gs[0]


def polygon_only(g):
    if g.isEmpty():
        return g
    if not g.isGeosValid():
        g = g.makeValid()
    if QgsWkbTypes.geometryType(g.wkbType()) == GEOMETRY.PolygonGeometry:
        return g
    gs = [
        p
        for p in g.asGeometryCollection()
        if QgsWkbTypes.geometryType(p.wkbType()) == GEOMETRY.PolygonGeometry
    ]
    return QgsGeometry.unaryUnion(gs) if gs else QgsGeometry()


def snap_lines(g, lines, crs, tol):
    if not lines or tol <= 0:
        return g, False
    lyr = QgsVectorLayer(
        'MultiLineString', text('Structural reference'), 'memory'
    )
    lyr.setCrs(crs)
    fs = []
    for line in lines:
        x = QgsGeometry(line)
        x.convertToMultiType()
        f = QgsFeature()
        f.setGeometry(x)
        fs.append(f)
    lyr.dataProvider().addFeatures(fs)
    lyr.updateExtents()
    snapper = QgsGeometrySnapper(lyr)
    out = snapper.snapGeometry(g, tol, SNAP_CLOSEST)
    if out.isEmpty() or not out.isGeosValid() or out.area() <= 0:
        return g, False
    return out, True


def crosses(g, lines, res):
    eps = max(0.001, res * 1e-5)
    inner = g.buffer(-eps, 5)
    return not inner.isEmpty() and any(
        line.intersects(inner) and line.intersection(inner).length() > eps
        for line in lines
    )


def polygonize_labels(labels, grid):
    d = memory_raster(grid)
    x0, y0, x1, y1, nx, ny, crs = grid
    src = gdal.GetDriverByName('MEM').Create('', nx, ny, 1, gdal.GDT_Int32)
    src.SetGeoTransform(d.GetGeoTransform())
    src.SetProjection(d.GetProjection())
    b = src.GetRasterBand(1)
    b.WriteArray(labels)
    mask = d.GetRasterBand(1)
    mask.WriteArray((labels > 0).astype(np.uint8))
    v = ogr.GetDriverByName('Memory').CreateDataSource('')
    lyr = v.CreateLayer('domains', None, ogr.wkbPolygon)
    lyr.CreateField(ogr.FieldDefn('class_id', ogr.OFTInteger))
    if gdal.Polygonize(b, mask, lyr, 0, [], callback=None) != 0:
        raise ValueError(text('Could not polygonize the AutoMap result.'))
    result = []
    for f in lyr:
        g = QgsGeometry()
        g.fromWkb(bytes(f.GetGeometryRef().ExportToWkb()))
        g = polygon_only(g)
        if not g.isEmpty():
            result.append((f.GetFieldAsInteger(0), g))
    return result


class WandTool(QgsMapTool):
    def __init__(self, owner):
        super().__init__(owner.canvas)
        self.owner = owner
        self.stroke = []

    def canvasPressEvent(self, e):
        o = self.owner
        self.stroke = []
        if o.draw_mode:
            return
        if e.button() == Qt.MouseButton.LeftButton and o.brush.isChecked():
            self.stroke = [e.mapPoint()]

    def canvasMoveEvent(self, e):
        o = self.owner
        if self.stroke and e.buttons() & Qt.MouseButton.LeftButton:
            self.stroke.append(e.mapPoint())
        if (
            o.draw_mode
            and o.draw_mode not in ('cut_pick', 'island_pick')
            and o.aoi_points
        ):
            o.render_aoi(e.mapPoint())

    def canvasReleaseEvent(self, e):
        o = self.owner
        if o.draw_mode == 'island_pick':
            if e.button() == Qt.MouseButton.LeftButton:
                o.finish_remove_island(e.mapPoint())
            elif e.button() == Qt.MouseButton.RightButton:
                o.abort_aoi()
            return
        if o.draw_mode == 'cut_pick':
            if e.button() == Qt.MouseButton.LeftButton:
                o.finish_cut(e.mapPoint())
            elif e.button() == Qt.MouseButton.RightButton:
                o.abort_aoi()
            return
        if o.draw_mode:
            if e.button() == Qt.MouseButton.LeftButton:
                o.aoi_points.append(e.mapPoint())
                o.render_aoi()
            elif e.button() == Qt.MouseButton.RightButton:
                o.finish_aoi()
            return
        if e.button() != Qt.MouseButton.LeftButton:
            self.stroke = []
            return
        mods = e.modifiers()
        op = (
            'subtract'
            if mods & Qt.KeyboardModifier.ControlModifier
            else (
                'add'
                if mods & Qt.KeyboardModifier.ShiftModifier or o.append_seed
                else 'replace'
            )
        )
        if o.brush.isChecked():
            pts = self.stroke + [e.mapPoint()]
            self.stroke = []
            o.apply_click(
                pts,
                (
                    'subtract'
                    if mods & Qt.KeyboardModifier.ControlModifier
                    or o.brush_remove.isChecked()
                    else 'add'
                ),
                True,
            )
        else:
            o.apply_click([e.mapPoint()], op, False)

    def keyPressEvent(self, e):
        o = self.owner
        k = e.key()
        ctrl = bool(e.modifiers() & Qt.KeyboardModifier.ControlModifier)
        if k == Qt.Key.Key_Escape:
            if o.draw_mode:
                o.abort_aoi()
            else:
                o.cancel_preview()
        elif o.draw_mode:
            if o.draw_mode in ('cut_pick', 'island_pick'):
                return
            if k in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                o.finish_aoi()
            elif k == Qt.Key.Key_Backspace and o.aoi_points:
                o.aoi_points.pop()
                o.render_aoi()
            else:
                super().keyPressEvent(e)
                return
        elif ctrl and k == Qt.Key.Key_Z:
            o.history_step(
                1 if e.modifiers() & Qt.KeyboardModifier.ShiftModifier else -1
            )
        elif ctrl and k == Qt.Key.Key_Y:
            o.history_step(1)
        elif k in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            o.insert()
        else:
            super().keyPressEvent(e)
            return
        e.accept()


class GeoMagicWand:
    def __init__(self, iface):
        self.translator = install()
        self.raster_task = None
        self.iface = iface
        self.canvas = iface.mapCanvas()
        self.dock = None
        self.tool = None
        self.previous_tool = None
        self.context = None
        self.history = None
        self.context_dirty = False
        self.aoi = None
        self.aoi_band = None
        self.draw_mode = False
        self.aoi_points = []
        self.append_seed = False
        self.edit_ref = None
        self.last_inserted = {}
        self.cut_geom = None
        self.draw_band = None
        self.vector_undo = None
        self.seed_band = None
        self.seed_log = []
        self.preview_color = QColor(255, 225, 0)
        self.applying_settings = False
        self.mode_tolerances = dict(MODE_TOLERANCES)
        self.active_grow_mode = DEFAULTS['grow_mode']
        self.last_op = None
        self.manual_lines = []
        self.manual_band = None
        self.preview = None
        self.seed = None
        self.seeds = []
        self.auto_result = None
        self.auto_mode = False
        self.result = None
        self.result_parts = None
        self.target_snapshot = None

    def initGui(self):
        self.action = QAction(
            QIcon(os.path.join(os.path.dirname(__file__), 'icon.png')),
            'Geo Magic Wand',
            self.iface.mainWindow(),
        )
        self.action.triggered.connect(self.show)
        self.iface.addPluginToMenu('&Geo Magic Wand', self.action)
        self.iface.addToolBarIcon(self.action)

    def unload(self):
        self.stop_tool()
        self.clear()
        self.raster_task = None  # Ignore completion after dock disposal.
        if self.seed_band is not None:
            self.canvas.scene().removeItem(self.seed_band)
            self.seed_band = None
        if self.draw_band is not None:
            self.canvas.scene().removeItem(self.draw_band)
            self.draw_band = None
        if self.aoi_band is not None:
            self.canvas.scene().removeItem(self.aoi_band)
            self.aoi_band = None
        if self.manual_band is not None:
            self.canvas.scene().removeItem(self.manual_band)
            self.manual_band = None
        if self.preview is not None:
            self.canvas.scene().removeItem(self.preview)
            self.preview = None
        if self.dock is not None:
            self.iface.removeDockWidget(self.dock)
            self.dock.deleteLater()
            self.dock = None
        self.iface.removePluginMenu('&Geo Magic Wand', self.action)
        self.iface.removeToolBarIcon(self.action)
        remove(self.translator)

    def show(self):
        if self.dock is None:
            self.build()
        self.dock.show()
        self.dock.raise_()

    def build(self):
        self.dock = QDockWidget(
            'Geo Magic Wand ' + PLUGIN_VERSION, self.iface.mainWindow()
        )
        self.dock.setObjectName('GeoMagicWandDock')
        scroll = WandScrollArea()
        scroll.setWidgetResizable(True)
        base = QWidget()
        layout = QVBoxLayout(base)
        form = QFormLayout()
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(3)
        settings = QHBoxLayout()
        self.reset_settings = QPushButton(text('Restore defaults'))
        self.reset_settings.setToolTip(
            text(
                'Restore parameters and mode tolerances and reset active '
                'weights to 100. Keep layers, work area, barriers and history.'
            )
        )
        self.reset_settings.clicked.connect(
            lambda: self.apply_settings(text('Default'), reset=True)
        )
        settings.addWidget(self.reset_settings)
        inputs_box = QGroupBox(text('Input rasters'))
        inputs_layout = QVBoxLayout(inputs_box)
        self.raster_form = QFormLayout()
        inputs_layout.addLayout(self.raster_form)
        hint = QLabel(text('Layer | band | weight (0 disables)'))
        hint.setWordWrap(True)
        inputs_layout.addWidget(hint)
        self.base_inputs = []
        self.extra = []
        self.add = QPushButton(text('+ Add raster'))
        self.add.clicked.connect(self.add_raster)
        inputs_layout.addWidget(self.add)
        layout.addWidget(inputs_box)
        self.add_raster()
        self.grid_info = QLabel(text('Last grid: —'))
        self.grid_info.setWordWrap(True)
        profiles = QHBoxLayout()
        self.profile = QComboBox()
        for key, (label, _) in profile_options().items():
            self.profile.addItem(label, key)
        profiles.addWidget(self.profile, 1)
        apply_profile = QPushButton(text('Apply profile'))
        apply_profile.setToolTip(
            text(
                'Switch the method and restore the tolerance saved for that '
                'mode.'
            )
        )
        apply_profile.clicked.connect(
            lambda: self.apply_profile(self.profile.currentData())
        )
        profiles.addWidget(apply_profile)
        layout.addLayout(form)
        self.grow_mode = QComboBox()
        self.grow_mode.addItems(
            [
                text('Similar values'),
                text('Relative similarity'),
                text('Similar proportions'),
                text('High anomaly'),
                text('Low anomaly'),
            ]
        )
        form.addRow(text('Selection mode'), self.grow_mode)
        self.grow_mode.setToolTip(
            text(
                'Proportions use positive channels. For anomalies, tolerance '
                'sets the fraction between the seed and background. Values of '
                '80–95% tend to include the margins. If the seed lacks the '
                'requested contrast, similarity uses a tolerance of up to 15%.'
            )
        )
        self.tol = spin(1, 100, 15, '%')
        self.tol_slider = QSlider(Qt.Orientation.Horizontal)
        self.tol_slider.setRange(1, 100)
        self.tol_slider.setValue(self.tol.value())
        tr = QHBoxLayout()
        tr.addWidget(self.tol_slider, 1)
        tr.addWidget(self.tol)
        form.addRow(text('Tolerance'), tr)
        limits = section(text('Contact constraints'))
        lf = QFormLayout(limits)
        layout.addWidget(limits)
        self.sl = selector(LAYER_FILTER.RasterLayer, True)
        lf.addRow(text('Auxiliary raster (optional)'), self.sl)
        self.sl.setToolTip(
            text(
                'Use slope, curvature, tilt derivative or a radiometric '
                'gradient. Contact adjustment uses the gradient of the '
                'auxiliary raster.'
            )
        )

        self.lines = selector(LAYER_FILTER.LineLayer, True)
        lf.addRow(text('Vector barriers (optional)'), self.lines)
        self.lines.setToolTip(
            text(
                'Fault traces, contacts or other barriers. Exact vector '
                'cutting is the default.'
            )
        )
        ar2 = QHBoxLayout()
        drawline = QPushButton(text('Draw barrier'))
        drawline.clicked.connect(self.start_barrier)
        erase_line = QPushButton(text('Clear barriers'))
        erase_line.clicked.connect(self.erase_barriers)
        ar2.addWidget(drawline)
        ar2.addWidget(erase_line)
        lf.addRow(ar2)
        dest_box = section(text('Work area and output'))
        df = QFormLayout(dest_box)
        layout.addWidget(dest_box)
        self.area = selector(LAYER_FILTER.PolygonLayer, True)
        df.addRow(text('Work area (optional)'), self.area)
        ar = QHBoxLayout()
        draw = QPushButton(text('Draw area'))
        draw.clicked.connect(self.start_aoi)
        erase = QPushButton(text('Clear drawn area'))
        erase.clicked.connect(self.erase_aoi)
        ar.addWidget(draw)
        ar.addWidget(erase)
        df.addRow(ar)
        self.dest = selector(LAYER_FILTER.PolygonLayer, True)
        df.addRow(text('Target layer'), self.dest)
        self.no_overlap = QCheckBox(text('Respect existing polygons'))
        self.no_overlap.setChecked(True)
        df.addRow(self.no_overlap)
        self.attr_mode = QComboBox()
        self.attr_mode.addItems(
            [
                text('Open form'),
                text('Copy selected feature and open form'),
                text('Copy last inserted feature and open form'),
                text('Insert without form'),
            ]
        )
        df.addRow(text('Feature attributes'), self.attr_mode)
        self.attr_mode.setToolTip(
            text(
                'For new polygons. To copy a selected feature, select exactly '
                'one in the target layer. Keys, unique fields, read-only '
                'fields and fields with defaults are excluded. Review the '
                'remaining attributes in the native QGIS form.'
            )
        )
        finish = section(text('Cartographic finishing'))
        ff = QFormLayout(finish)
        layout.addWidget(finish)
        self.scale = QComboBox()
        self.scale.addItem(text('Custom'), None)
        for n in SCALES:
            self.scale.addItem('1:' + QLocale().toString(n), n)
        self.scale.activated.connect(self.apply_scale)
        ff.addRow(text('Map scale'), self.scale)
        self.scale.setToolTip(
            text(
                'Editable suggestions. Tolerance and resolution stay '
                'unchanged.'
            )
        )
        self.simpl = QDoubleSpinBox()
        self.simpl.setRange(0, 500)
        self.simpl.setDecimals(1)
        self.simpl.setValue(DEFAULTS['simpl'])
        self.simpl.setSuffix(' m')
        self.simpl.setSingleStep(5)
        ff.addRow(text('Simplification'), self.simpl)
        self.smooth = QSlider(Qt.Orientation.Horizontal)
        self.smooth.setRange(0, 5)
        self.smooth.setValue(DEFAULTS['smooth'])
        self.smooth.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.smooth.setTickInterval(1)
        self.smooth_hint = QLabel()
        self.smooth_hint.setMinimumWidth(45)

        def describe_smooth(value):
            self.smooth_hint.setText(
                [
                    text('None'),
                    text('Light'),
                    text('Moderate'),
                    text('Medium'),
                    text('Strong'),
                    text('Very strong'),
                ][value]
                + f' ({value})'
            )

        describe_smooth(self.smooth.value())
        self.smooth.valueChanged.connect(describe_smooth)
        sh = QHBoxLayout()
        sh.addWidget(self.smooth, 1)
        sh.addWidget(self.smooth_hint)
        form.addRow(text('Smoothing'), sh)
        self.smooth.setToolTip(
            text(
                'Use 0 to 5 iterations. More iterations round unconstrained '
                'contacts while preserving alignment with structures.'
            )
        )
        self.holes = QDoubleSpinBox()
        self.holes.setDecimals(3)
        self.holes.setRange(0, 100000)
        self.holes.setSuffix(' ha')
        self.holes.setValue(DEFAULTS['holes'])
        ff.addRow(text('Fill holes up to'), self.holes)
        self.islands = QDoubleSpinBox()
        self.islands.setDecimals(3)
        self.islands.setRange(0, 100000)
        self.islands.setSuffix(' ha')
        self.islands.setValue(DEFAULTS['islands'])
        ff.addRow(text('Remove islands smaller than'), self.islands)
        self.advanced_panel = section(text('Advanced settings'))
        apl = QVBoxLayout(self.advanced_panel)
        af0 = QFormLayout()
        apl.addLayout(profiles)
        apl.addLayout(settings)
        apl.addLayout(af0)
        apl.addWidget(self.grid_info)
        layout.addWidget(self.advanced_panel)
        saved = QHBoxLayout()
        store = QPushButton(text('Save preset'))
        load = QPushButton(text('Load'))
        delete = QPushButton(text('Delete'))
        saved.addWidget(store)
        saved.addWidget(load)
        saved.addWidget(delete)
        apl.addLayout(saved)
        store.clicked.connect(self.save_custom)
        load.clicked.connect(self.load_custom)
        delete.clicked.connect(self.delete_custom)
        self.norm = QComboBox()
        self.norm.addItems(
            [
                text('Linear (P02–P98)'),
                text('Asinh + P02–P98 (compress high values)'),
            ]
        )
        af0.addRow(text('Normalization'), self.norm)
        self.radius = spin(0, 5, 1, ' px')
        af0.addRow(text('Local median radius'), self.radius)
        self.bg = spin(1, 99, 70, '%')
        af0.addRow(text('Background percentile (anomalies)'), self.bg)
        self.filter = QComboBox()
        self.filter.addItems(
            [text('No filter'), text('Median'), text('Gaussian')]
        )
        af0.addRow(text('Input filter'), self.filter)
        self.filter_radius = spin(1, 8, 1, ' px')
        self.filter_radius.setSpecialValueText(text('Auto (1 px)'))
        af0.addRow(text('Filter radius'), self.filter_radius)
        self.cell = spin(0, 2000, 0, ' m', 10)
        self.cell.setSpecialValueText(text('Auto (adaptive)'))
        self.cell.setToolTip(
            text(
                "Auto starts at the first raster's resolution and increases "
                'the cell size when the area exceeds the grid limit. The grid '
                'summary shows the effective resolution. Shift/Ctrl and '
                'history retain the grid. A plain click reassesses the extent.'
            )
        )
        af0.addRow(text('Working cell size'), self.cell)
        self.sw = spin(0, 100, 70, '%')
        af0.addRow(text('Auxiliary raster influence'), self.sw)
        self.sd = spin(0, 2000, 150, ' m', 25)
        af0.addRow(text('Contact adjustment distance'), self.sd)
        self.selected = QCheckBox(text('Selected structures only'))
        af0.addRow(self.selected)
        # Preserve internal mode indices for the 0.6.16 geometry code. Legacy
        # modes are no longer selectable.
        self.mode = QComboBox(self.advanced_panel)
        self.mode.addItems(
            [
                text('Ignore'),
                text('Barrier and snap'),
                text('Attraction (snap)'),
                text('Vector cut'),
            ]
        )
        self.mode.setCurrentIndex(3)
        self.mode.hide()
        self.use_structure = QCheckBox(text('Use vector barriers'))
        self.use_structure.setChecked(True)
        af0.addRow(self.use_structure)
        self.use_structure.toggled.connect(
            lambda yes: self.mode.setCurrentIndex(3 if yes else 0)
        )
        self.mode.currentIndexChanged.connect(
            lambda i: self.use_structure.setChecked(i != 0)
        )
        self.st = spin(0, 2000, 300, ' m', 25)
        self.st.setParent(self.advanced_panel)
        self.st.hide()  # parâmetro legado interno
        self.neighbor = spin(0, 500, 0, ' m', 5)
        af0.addRow(text('Extra reach near neighbours'), self.neighbor)
        self.neighbor.setToolTip(
            text(
                'At 0 m, automatic correction extends up to one cell. Larger '
                'values extend the search while retaining neighbouring '
                'polygons.'
            )
        )
        self.area_selected = QCheckBox(text('Use selected areas only'))
        af0.addRow(self.area_selected)
        interactive = section(text('Editing and preview tools'))
        il = QVBoxLayout(interactive)
        af = QFormLayout()
        il.addLayout(af)
        layout.addWidget(interactive)
        self.brush = QCheckBox(text('Brush (drag)'))
        af.addRow(self.brush)
        self.brush_remove = QCheckBox(text('Subtract with brush (or Ctrl)'))
        af.addRow(self.brush_remove)
        self.brush_radius = spin(1, 5000, 75, ' m', 10)
        af.addRow(text('Brush radius'), self.brush_radius)
        actions = QHBoxLayout()
        self.pick = QPushButton(text('Select'))
        self.pick.setToolTip(text('Click to start a selection'))
        self.pick.clicked.connect(lambda: self.start_tool(False))
        actions.addWidget(self.pick)
        self.more = QPushButton(text('Add'))
        self.more.setToolTip(text('Add to selection (Shift + click)'))
        self.more.clicked.connect(lambda: self.start_tool(True))
        actions.addWidget(self.more)
        h = QHBoxLayout()
        self.undo = QPushButton(text('Undo'))
        self.redo = QPushButton(text('Redo'))
        self.undo.clicked.connect(lambda: self.history_step(-1))
        self.redo.clicked.connect(lambda: self.history_step(1))
        h.addWidget(self.undo)
        h.addWidget(self.redo)
        actions.addLayout(h)
        self.reset_window = QPushButton(text('New selection / refresh window'))
        self.reset_window.clicked.connect(self.reset_work_window)
        il.addWidget(self.reset_window)
        self.live = QCheckBox(text('Recalculate on tolerance change'))
        self.live.setChecked(True)
        self.live.setToolTip(
            text('Clear to apply tolerance changes to the next click only.')
        )
        il.addWidget(self.live)
        self.tol_slider.valueChanged.connect(self.tol.setValue)
        self.tol.valueChanged.connect(self.tol_slider.setValue)
        self.live_timer = QTimer(self.dock)
        self.live_timer.setSingleShot(True)
        self.live_timer.setInterval(350)
        self.live_timer.timeout.connect(self.recalculate_last)
        self.tol.valueChanged.connect(self.remember_tolerance)
        self.tol.valueChanged.connect(self.schedule_last)
        self.grow_mode.currentIndexChanged.connect(self.change_grow_mode)
        self.recalc = QPushButton(text('Update preview geometry'))
        self.recalc.clicked.connect(self.calculate)
        il.addWidget(self.recalc)
        stats = QPushButton(text('Statistics'))
        stats.clicked.connect(self.show_stats)
        h = QHBoxLayout()
        for label, mode in [
            (text('Lasso + add'), 'lasso_add'),
            (text('Lasso − subtract'), 'lasso_subtract'),
        ]:
            b = QPushButton(label)
            b.clicked.connect(
                lambda checked=False, mode=mode: self.start_edit_draw(mode)
            )
            h.addWidget(b)
        il.addLayout(h)
        stats_export = QPushButton(text('Export statistics (CSV)'))
        stats_export.clicked.connect(self.export_stats)
        il.addWidget(stats_export)
        # Keep optional mask export in advanced options rather than a separate
        # tab.
        b = QPushButton(text('Export mask (GeoTIFF)'))
        b.clicked.connect(self.export_mask)
        apl.addWidget(b)
        color = QPushButton(text('Preview colour'))
        color.clicked.connect(self.choose_preview_color)
        il.addWidget(color)
        self.opacity = spin(0, 100, 22, '%')
        af.addRow(text('Preview opacity'), self.opacity)
        self.opacity.valueChanged.connect(self.update_preview_style)
        self.show_seeds = QCheckBox(text('Show session clicks'))
        il.addWidget(self.show_seeds)
        self.show_seeds.toggled.connect(self.render_seeds)
        self.area_live = QLabel(text('Preview area: —'))
        for w in (self.simpl, self.holes, self.islands):
            w.valueChanged.connect(self.mark_scale_custom)
        # Legacy algorithms retained internally for regression comparison, not
        # exposed.
        legacy = QWidget(self.dock)
        legacy.hide()
        self.classes = spin(2, 30, 8)
        self.passes = spin(0, 15, 3)
        self.auto_min = QDoubleSpinBox()
        self.auto_min.setRange(0, 100000)
        self.auto_min.setValue(1)
        self.morph_radius = spin(1, 5000, 100, ' m', 10)
        self.contact_width = spin(10, 10000, 300, ' m', 25)
        self.contact_closed = QCheckBox()
        self.sim_threshold = spin(1, 100, 60, '%')
        self.sim_min = QDoubleSpinBox()
        self.sim_min.setRange(0, 100000)
        self.sim_min.setValue(1)
        for w in (
            self.classes,
            self.passes,
            self.auto_min,
            self.morph_radius,
            self.contact_width,
            self.contact_closed,
            self.sim_threshold,
            self.sim_min,
        ):
            w.setParent(legacy)
            w.hide()
        # Footer outside scroll: keyboard shortcuts remain with the map tool.
        self.save = QPushButton(text('Confirm (Enter)'))
        self.save.clicked.connect(self.insert)
        self.save.setEnabled(False)
        self.cancel = QPushButton(text('Cancel (Esc)'))
        self.cancel.clicked.connect(self.cancel_preview)
        self.status = QLabel(
            text(
                'Ready. Shift adds, Ctrl subtracts. Ctrl+Z/Y undoes or redoes.'
            )
        )
        self.status.setWordWrap(True)
        layout.addStretch()
        layout.insertLayout(layout.indexOf(limits), actions)
        layout.insertWidget(layout.indexOf(limits), self.area_live)
        for button, icon in (
            (self.undo, 'SP_ArrowBack'),
            (self.redo, 'SP_ArrowForward'),
            (self.save, 'SP_DialogApplyButton'),
            (self.cancel, 'SP_DialogCancelButton'),
            (stats, 'SP_FileDialogDetailedView'),
        ):
            button.setToolTip(button.text())
            button.setAccessibleName(button.text())
            button.setIcon(
                button.style().standardIcon(
                    getattr(QStyle.StandardPixmap, icon)
                )
            )
            button.setText('')
            if button in (self.undo, self.redo):
                button.setFixedWidth(28)
        for combo in base.findChildren(QComboBox):
            compact_combo(combo)
        for fields in base.findChildren(QFormLayout):
            fields.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
            fields.setFieldGrowthPolicy(
                QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
            )
        scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        scroll.setWidget(base)
        panel = QWidget()
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll, 1)
        outer.addWidget(self.status)
        footer = QHBoxLayout()
        footer.addWidget(stats)
        footer.addWidget(self.save)
        footer.addWidget(self.cancel)
        outer.addLayout(footer)
        self.dock.setWidget(panel)
        self.iface.addDockWidget(
            Qt.DockWidgetArea.RightDockWidgetArea, self.dock
        )
        self.dock.visibilityChanged.connect(self.visibility)
        for widget in (self.sl, self.lines, self.dest, self.area):
            widget.layerChanged.connect(self.invalidate)
        for widget in (self.cell,):
            widget.valueChanged.connect(self.invalidate)
        for widget in (self.selected, self.no_overlap, self.area_selected):
            widget.toggled.connect(self.invalidate)
        self.mode.currentIndexChanged.connect(self.invalidate)
        self.norm.currentIndexChanged.connect(self.invalidate)
        self.filter.currentIndexChanged.connect(self.invalidate)
        self.filter_radius.valueChanged.connect(self.invalidate)
        self.preview = QgsRubberBand(self.canvas, GEOMETRY.PolygonGeometry)
        self.preview.setColor(QColor(255, 225, 0, 230))
        self.preview.setFillColor(QColor(255, 225, 0, 55))
        self.preview.setWidth(2)
        self.seed_band = QgsRubberBand(self.canvas, GEOMETRY.PointGeometry)
        self.seed_band.setColor(QColor(255, 255, 255))
        self.seed_band.setWidth(3)
        self.seed_band.hide()
        self.aoi_band = QgsRubberBand(self.canvas, GEOMETRY.PolygonGeometry)
        self.aoi_band.setColor(QColor(0, 220, 255, 230))
        self.aoi_band.setFillColor(QColor(0, 220, 255, 15))
        self.aoi_band.setWidth(2)
        self.manual_band = QgsRubberBand(self.canvas, GEOMETRY.LineGeometry)
        self.manual_band.setColor(QColor(255, 70, 70, 230))
        self.manual_band.setWidth(3)
        self.draw_band = QgsRubberBand(self.canvas, GEOMETRY.PolygonGeometry)
        self.draw_band.setColor(QColor(255, 90, 90, 230))
        self.draw_band.setFillColor(QColor(255, 90, 90, 30))
        self.draw_band.setWidth(2)
        self.update_history_buttons()

    def mark_scale_custom(self, *args):
        if not self.applying_settings:
            self.scale.setCurrentIndex(0)

    def apply_scale(self, *args):
        values = SCALES.get(self.scale.currentData())
        if values is None:
            return
        self.applying_settings = True
        try:
            self.simpl.setValue(values[0])
            self.islands.setValue(values[1])
            self.holes.setValue(values[2])
        finally:
            self.applying_settings = False
        self.status.setText(
            text(
                'Map scale applied. The suggested values are editable. '
                'Tolerance and cell size retained.'
            )
        )
        if self.history is not None:
            self.calculate()

    def custom_profiles(self):
        try:
            data = json.loads(
                QSettings().value(
                    'GeoMagicWand/customProfilesV05', '{}', type=str
                )
            )
            return data if isinstance(data, dict) else {}
        except (ValueError, TypeError):
            return {}

    def save_custom(self):
        name, ok = QInputDialog.getText(
            self.dock, text('Save preset'), text('Preset name:')
        )
        name = name.strip()
        if not ok or not name:
            return
        data = self.custom_profiles()
        if name in data:
            from qgis.PyQt.QtWidgets import QMessageBox

            answer = QMessageBox.question(
                self.dock,
                text('Replace preset'),
                text('Replace {0}?').format(name),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        values = {}
        for key in DEFAULTS:
            w = getattr(self, key)
            values[key] = (
                w.isChecked()
                if isinstance(w, QCheckBox)
                else (
                    w.currentIndex() if isinstance(w, QComboBox) else w.value()
                )
            )
        data[name] = values
        QSettings().setValue(
            'GeoMagicWand/customProfilesV05',
            json.dumps(data, ensure_ascii=False),
        )
        self.status.setText(
            text(
                'Preset saved in this QGIS profile. Layer choices and weights '
                'are excluded from presets.'
            )
        )

    def choose_custom(self, title):
        data = self.custom_profiles()
        if not data:
            self.status.setText(text('No custom presets saved.'))
            return None, data
        name, ok = QInputDialog.getItem(
            self.dock, title, text('Preset:'), sorted(data), 0, False
        )
        return (name if ok else None), data

    def load_custom(self):
        name, data = self.choose_custom(text('Load preset'))
        if name is not None:
            self.apply_settings(name, data[name])

    def delete_custom(self):
        name, data = self.choose_custom(text('Delete preset'))
        if name is not None:
            del data[name]
            QSettings().setValue(
                'GeoMagicWand/customProfilesV05',
                json.dumps(data, ensure_ascii=False),
            )
            self.status.setText(text('Preset deleted.'))

    def band_selector(self, layer):
        band = spin(1, 1, 1)
        band.setToolTip(text('Raster band number'))

        def update(*args):
            raster = layer.currentLayer()
            band.setMaximum(max(1, raster.bandCount()) if raster else 1)

        layer.layerChanged.connect(update)
        update()
        band.valueChanged.connect(self.invalidate)
        return band

    def add_raster(self):
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        layer = selector(LAYER_FILTER.RasterLayer, True)
        weight = spin(0, 100, 100)
        remove = QPushButton('×')
        enabled = QCheckBox()
        enabled.setToolTip(text('Enable raster'))
        enabled.setChecked(True)
        previous = [weight.value()]

        def weight_changed(value):
            if value:
                previous[0] = value
            enabled.setChecked(value > 0)

        enabled.toggled.connect(
            lambda active: weight.setValue(previous[0] if active else 0)
        )
        weight.valueChanged.connect(weight_changed)
        compact_combo(layer)
        remove.setFixedWidth(24)
        remove.setToolTip(text('Remove raster'))
        band = self.band_selector(layer)
        row.addWidget(enabled)
        row.addWidget(layer, 1)
        row.addWidget(band)
        row.addWidget(weight)
        row.addWidget(remove)
        item = (layer, weight, band, holder)
        self.extra.append(item)
        self.raster_form.addRow(holder)
        weight.setToolTip(
            text('Relative channel weight. Set to 0 to disable.')
        )

        def delete():
            self.extra.remove(item)
            self.raster_form.removeRow(holder)
            self.invalidate()
            if not self.extra:
                self.add_raster()

        remove.clicked.connect(delete)
        layer.layerChanged.connect(self.invalidate)
        weight.valueChanged.connect(self.invalidate)
        self.invalidate()

    def run_auto(self):
        if self.aoi is None and not self.area.currentLayer():
            self.status.setText(
                text(
                    'Draw or select a polygon of interest before running '
                    'AutoMap.'
                )
            )
            return
        self.clear()
        self.auto_mode = True
        self.stop_tool()
        self.calculate()

    def remember_tolerance(self, value):
        if not self.applying_settings:
            self.mode_tolerances[self.active_grow_mode] = value

    def change_grow_mode(self, index):
        if self.applying_settings or index not in MODE_TOLERANCES:
            return
        if index == self.active_grow_mode:
            return
        self.live_timer.stop()
        self.last_op = None
        self.mode_tolerances[self.active_grow_mode] = self.tol.value()
        self.active_grow_mode = index
        self.applying_settings = True
        try:
            self.tol.setValue(self.mode_tolerances[index])
        finally:
            self.applying_settings = False
        self.status.setText(
            text(
                'Method changed. Its saved tolerance applies to the next '
                'click. Current preview retained.'
            )
        )

    def apply_profile(self, name):
        self.grow_mode.setCurrentIndex(profile_options()[name][1])
        self.status.setText(
            text('Profile ')
            + self.profile.currentText()
            + text(
                ' applied. Only method and tolerance changed. Other settings '
                'and the preview were retained.'
            )
        )

    def apply_settings(self, name, custom=None, reset=False):
        if not reset and custom is None:
            self.apply_profile(name)
            return
        # Keep layer/band choices, active/disabled channels, AOI and manual
        # barriers.
        self.live_timer.stop()
        self.applying_settings = True
        try:
            values = dict(DEFAULTS)
            values.update(
                {k: v for k, v in custom.items() if k in DEFAULTS}
                if custom is not None
                else {}
            )
            self.scale.setCurrentIndex(0)
            if reset:
                self.mode_tolerances = dict(MODE_TOLERANCES)
            # Migrate old presets: indices 1 and 2 were retired snap modes.
            values['mode'] = 0 if values.get('mode') == 0 else 3
            for key, value in values.items():
                widget = getattr(self, key)
                if isinstance(widget, QCheckBox):
                    widget.setChecked(value)
                elif isinstance(widget, QComboBox):
                    widget.setCurrentIndex(value)
                else:
                    widget.setValue(value)
            for layer, weight, band in self.base_inputs + [
                (layer_selector, w, b)
                for layer_selector, w, b, h in self.extra
            ]:
                if reset and weight.value() > 0:
                    weight.setValue(100)
            self.active_grow_mode = self.grow_mode.currentIndex()
            self.mode_tolerances[self.active_grow_mode] = self.tol.value()
            if reset:
                self.profile.setCurrentIndex(0)
            self.append_seed = False
        finally:
            self.applying_settings = False
        self.last_op = None  # do not silently recalculate any previous click
        if self.edit_ref is not None:
            self.context_dirty = True
            self.status.setText(
                text(
                    'Preset applied. Feature editing retains the current '
                    'grid. Finish or cancel before changing inputs.'
                )
            )
            return
        if self.context is not None and self.history is not None:
            # Refresh inputs at the existing resolution, only if the entire
            # history fits.
            # A different requested cell size takes effect on the next new
            # selection.
            old = self.context
            grid = old['grid']
            self.context_dirty = True
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                fresh = self.prepare(QgsRectangle(*grid[:4]), grid)
                newgrid = fresh['grid']
                if newgrid[4:6] != grid[4:6] or any(
                    abs(a - b) > old['res'] * 1e-6
                    for a, b in zip(newgrid[:4], grid[:4])
                ):
                    raise ValueError(text('the work area extent changed'))
                used = np.bitwise_or.reduce(self.history.states, axis=0)
                allowed = fresh['base_valid'] & ~fresh['manual_block']
                # Historical clicks can legitimately precede temporary
                # barriers.
                allowed |= fresh['base_valid'] & old['manual_block']
                if np.any(used & ~np.packbits(allowed.ravel())):
                    raise ValueError(
                        text(
                            'some previous selections fall outside the new '
                            'valid mask'
                        )
                    )
                if fresh['target'] != old['target']:
                    raise ValueError(text('the target layer changed'))
                self.context = fresh
                self.context_dirty = False
                self.status.setText(
                    text('Profile ')
                    + name
                    + text(
                        ' applied. History and preview retained. New clicks '
                        'use the new parameters. The current cell size '
                        'applies until a new selection starts. Use the '
                        'preview button to update finishing.'
                    )
                )
            except Exception as e:
                self.context = old
                self.context_dirty = True
                self.status.setText(
                    text('Profile ')
                    + name
                    + text(
                        ' applied. Preview and history retained, but the '
                        'previous window could not be updated ('
                    )
                    + str(e)
                    + text(
                        '). Confirm the preview or start a new selection to '
                        'apply all parameters.'
                    )
                )
            finally:
                QApplication.restoreOverrideCursor()
        elif self.auto_result is not None:
            self.context_dirty = True
            self.status.setText(
                text('Profile ')
                + name
                + text(
                    ' applied. AutoMap result retained. Run again to apply '
                    'the new parameters.'
                )
            )
        else:
            self.status.setText(
                text('Profile ')
                + name
                + text(
                    ' applied. Layers, work area and barriers retained. '
                    'Activate the wand and click the map.'
                )
            )

    def invalidate(self, *args):
        self.cancel_raster_task()
        if self.applying_settings:
            return
        if self.context is not None or self.auto_result is not None:
            self.context_dirty = True
            self.status.setText(
                text(
                    'Configuration changed. A plain click starts a new '
                    'selection. Shift/Ctrl use the previous rasters and keep '
                    'the window fixed until the configuration is restored.'
                )
            )

    def visibility(self, visible):
        if not visible:
            self.stop_tool()

    def clear(self):
        self.cancel_raster_task()
        if hasattr(self, 'live_timer'):
            self.live_timer.stop()
        self.result = None
        self.result_parts = None
        self.auto_result = None
        self.context = None
        self.history = None
        self.context_dirty = False
        self.last_op = None
        self.edit_ref = None
        self.cut_geom = None
        self.draw_mode = False
        self.vector_undo = None
        self.seed_log = []
        if self.seed_band is not None:
            self.seed_band.reset(GEOMETRY.PointGeometry)
        if hasattr(self, 'area_live'):
            self.area_live.setText(text('Preview area: —'))
        if self.draw_band is not None:
            self.draw_band.reset(GEOMETRY.PolygonGeometry)
        if self.preview is not None:
            self.preview.reset(GEOMETRY.PolygonGeometry)
        if self.dock is not None:
            self.save.setEnabled(False)
            self.update_history_buttons()

    def cancel_preview(self):
        self.stop_tool()
        self.clear()
        self.auto_mode = False
        self.status.setText(text('Preview cancelled. No edits were saved.'))

    def reset_work_window(self):
        self.clear()
        self.auto_mode = False
        self.start_tool(False)
        self.status.setText(
            text(
                'Window reset. The next click uses the current extent or the '
                'specified work area.'
            )
        )

    def start_tool(self, append=False):
        self.draw_mode = False
        self.append_seed = append
        if self.draw_band is not None:
            self.draw_band.reset(GEOMETRY.PolygonGeometry)
        if self.tool is None:
            self.tool = WandTool(self)
        if self.canvas.mapTool() != self.tool:
            self.previous_tool = self.canvas.mapTool()
            self.canvas.setMapTool(self.tool)
        self.canvas.setFocus()
        self.status.setText(
            text(
                'Click: new | Shift: add | Ctrl: subtract | Ctrl+Z/Y: history '
                '| Enter: insert.'
            )
        )

    def stop_tool(self):
        if self.tool is not None and self.canvas.mapTool() == self.tool:
            if self.previous_tool is not None:
                self.canvas.setMapTool(self.previous_tool)
            else:
                self.canvas.unsetMapTool(self.tool)

    def start_aoi(self):
        self.start_tool(False)
        self.draw_mode = "area"
        self.aoi_points = []
        self.aoi_crs = self.canvas.mapSettings().destinationCrs()
        self.render_aoi()
        self.status.setText(
            text(
                'Draw the work area. Click vertices, right-click or press '
                'Enter to finish, or press Esc to cancel.'
            )
        )

    def render_aoi(self, hover=None):
        band = (
            self.manual_band
            if self.draw_mode == "barrier"
            else self.aoi_band if self.draw_mode == "area" else self.draw_band
        )
        band.reset(
            GEOMETRY.LineGeometry
            if self.draw_mode
            in ("barrier", "cut", "contact_route", "manual_contact")
            else GEOMETRY.PolygonGeometry
        )
        pts = self.aoi_points + ([hover] if hover is not None else [])
        for i, p in enumerate(pts):
            band.addPoint(p, i == len(pts) - 1)

    def restore_aoi(self):
        self.aoi_band.reset(GEOMETRY.PolygonGeometry)
        if self.aoi is not None:
            self.aoi_band.setToGeometry(self.aoi[0], self.aoi[1])
            self.aoi_band.show()

    def finish_aoi(self):
        try:
            if self.draw_mode == 'manual_contact':
                self.finish_manual_contact()
                return
            if self.draw_mode == 'contact_route':
                self.finish_contact_route()
                return
            if self.draw_mode in ('lasso_add', 'lasso_subtract', 'cut'):
                self.finish_edit_draw()
                return
            if self.draw_mode == 'barrier':
                if len(self.aoi_points) < 2:
                    raise ValueError(text('Draw at least two vertices.'))
                if self.canvas.mapSettings().destinationCrs() != self.aoi_crs:
                    raise ValueError(
                        text('The map CRS changed. Redraw the barrier.')
                    )
                g = QgsGeometry.fromPolylineXY(self.aoi_points)
                self.manual_lines.append((g, self.aoi_crs))
                self.draw_mode = False
                self.restore_barriers()
                self.refresh_barriers()
                self.status.setText(
                    text(
                        'Temporary barrier created. Preview updated and '
                        'history retained. New clicks respect the barrier.'
                    )
                )
                return
            if len(self.aoi_points) < 3:
                raise ValueError(text('Draw at least three vertices.'))
            pts = self.aoi_points + [self.aoi_points[0]]
            g = QgsGeometry.fromPolygonXY([pts])
            if not g.isGeosValid() or g.area() <= 0:
                raise ValueError(
                    text('Invalid polygon. Redraw without crossing edges.')
                )
            self.clear()
            self.aoi = (g, self.aoi_crs)
            self.draw_mode = False
            self.restore_aoi()
            self.status.setText(
                text(
                    'Work area set. The drawn area takes precedence over the '
                    'area layer. Activate the wand.'
                )
            )
        except Exception as e:
            self.fail(e)

    def abort_aoi(self):
        self.draw_mode = False
        self.aoi_points = []
        self.cut_geom = None
        self.draw_band.reset(GEOMETRY.PolygonGeometry)
        self.restore_aoi()
        self.restore_barriers()
        self.stop_tool()

    def start_edit_draw(self, mode):
        if self.auto_result is not None:
            self.status.setText(text('Cancel AutoMap before editing.'))
            return
        if mode != 'lasso_add' and (
            self.history is None or not self.history.current.any()
        ):
            self.status.setText(
                text('Create a selection before cutting or subtracting.')
            )
            return
        self.start_tool(True)
        self.draw_mode = mode
        self.aoi_points = []
        self.aoi_crs = self.canvas.mapSettings().destinationCrs()
        self.status.setText(
            text('Draw ')
            + (
                text('the cut line')
                if mode == 'cut'
                else text('the lasso polygon')
            )
            + text(
                '; right-click or press Enter to finish, or press Esc to '
                'cancel.'
            )
        )

    def finish_edit_draw(self):
        mode = self.draw_mode
        points = list(self.aoi_points)
        if self.canvas.mapSettings().destinationCrs() != self.aoi_crs:
            raise ValueError(text('The map CRS changed. Redraw the geometry.'))
        if mode == 'cut':
            if len(points) < 2:
                raise ValueError(text('Draw at least two vertices.'))
            self.cut_geom = (QgsGeometry.fromPolylineXY(points), self.aoi_crs)
            self.draw_mode = 'cut_pick'
            self.render_cut()
            self.status.setText(
                text('Click the side of the body to keep. Esc cancels.')
            )
            return
        if len(points) < 3:
            raise ValueError(text('Draw at least three vertices.'))
        g = QgsGeometry.fromPolygonXY([points + [points[0]]])
        if not g.isGeosValid() or g.area() <= 0:
            raise ValueError(
                text('Invalid lasso. Redraw without crossing edges.')
            )
        self.live_timer.stop()
        fresh = self.context is None
        if self.edit_ref is not None and self.context_dirty:
            raise ValueError(
                text(
                    'Inputs changed during editing. Confirm or cancel before '
                    'changing the grid.'
                )
            )
        if fresh:
            c = self.prepare()
            h = MaskHistory(c['valid'].shape)
        elif self.context['area'] is not None:
            c, h = self.context, self.history
        else:
            c, h = self.expand_context(self.context, points)
        crs = c['grid'][-1]
        if self.aoi_crs != crs:
            g.transform(transform(self.aoi_crs, crs))
        region = rasterize([g], c['grid'], False)
        if mode == 'lasso_add':
            region &= c['valid']
        if not region.any():
            raise ValueError(
                text(
                    'The lasso contains no eligible cells within the work '
                    'area.'
                )
            )
        if fresh:
            self.clear()
            self.auto_mode = False
        self.context = c
        self.history = h
        h.apply(region, 'add' if mode == 'lasso_add' else 'subtract')
        self.last_op = None
        self.draw_mode = False
        self.draw_band.reset(GEOMETRY.PolygonGeometry)
        self.update_history_buttons()
        self.render_selection()

    def render_cut(self):
        self.draw_band.reset(GEOMETRY.LineGeometry)
        self.draw_band.setToGeometry(*self.cut_geom)
        self.draw_band.show()

    def finish_cut(self, point):
        try:
            self.live_timer.stop()
            c = self.context
            if self.canvas.mapSettings().destinationCrs() != self.cut_geom[1]:
                raise ValueError(
                    text('The map CRS changed. Cancel and redraw.')
                )
            g, src = self.cut_geom
            g = QgsGeometry(g)
            crs = c['grid'][-1]
            if src != crs:
                g.transform(transform(src, crs))
            line = rasterize([g], c['grid'], True)
            rc = self.point_cells([point], c)[0]
            seed = tuple(int(math.floor(v)) for v in rc)
            mask = cut_keep(self.history.current, line, seed)
            self.history.apply(mask, 'replace')
            self.last_op = None
            self.draw_mode = False
            self.cut_geom = None
            self.draw_band.reset(GEOMETRY.PolygonGeometry)
            self.update_history_buttons()
            self.render_selection()
        except Exception as e:
            self.fail(e)

    def load_existing(self):
        try:
            target = self.dest.currentLayer()
            if target is None or target.selectedFeatureCount() != 1:
                raise ValueError(
                    text('Select exactly one feature in the target layer.')
                )
            if self.history is not None or self.auto_result is not None:
                raise ValueError(
                    text(
                        'Confirm or cancel the current preview before loading '
                        'a feature.'
                    )
                )
            f = next(target.getSelectedFeatures())
            g = QgsGeometry(f.geometry())
            if (
                g.isEmpty()
                or not g.isGeosValid()
                or QgsWkbTypes.hasZ(target.wkbType())
                or QgsWkbTypes.hasM(target.wkbType())
            ):
                raise ValueError(
                    text(
                        'Invalid or empty feature, or geometry with Z/M '
                        'coordinates.'
                    )
                )
            self.clear()
            self.auto_mode = False
            self.edit_ref = (target.id(), f.id(), QgsGeometry(g), target.crs())
            try:
                inputs = self.base_inputs + [
                    (layer_selector, w, b)
                    for layer_selector, w, b, h in self.extra
                ]
                active = [
                    layer_selector.currentLayer()
                    for layer_selector, w, b in inputs
                    if layer_selector.currentLayer() is not None
                    and w.value() > 0
                ]
                if not active:
                    raise ValueError(text('Select at least one raster.'))
                crs = work_crs(self.canvas, active[0])
                extent = to_extent(
                    self.canvas.extent(),
                    self.canvas.mapSettings().destinationCrs(),
                    crs,
                )
                extent.combineExtentWith(
                    to_extent(g.boundingBox(), target.crs(), crs)
                )
                c = self.prepare(extent)
                base = self.edit_base(c)
                h = MaskHistory(c['valid'].shape)
                h.states = [np.packbits(base.ravel())]
                self.context = c
                self.history = h
                self.start_tool(True)
                self.update_history_buttons()
                self.render_selection()
            except Exception:
                self.clear()
                raise
        except Exception as e:
            self.fail(e)

    def edit_original(self, crs):
        g = QgsGeometry(self.edit_ref[2])
        src = self.edit_ref[3]
        if src != crs:
            g.transform(transform(src, crs))
        return g

    def edit_base(self, c):
        return (
            rasterize([self.edit_original(c['grid'][-1])], c['grid'], False)
            & c['base_valid']
        )

    def show_stats(self):
        try:
            if self.live_timer.isActive():
                self.live_timer.stop()
                self.recalculate_last()
            if self.result is None or self.context is None:
                raise ValueError(
                    text(
                        'Create a selection preview before calculating '
                        'statistics.'
                    )
                )
            g, crs = self.result
            c = self.context
            mask = rasterize([g], c['grid'], False)
            rows = stats_rows(c['arrays'], c['input_names'], mask)

            def fmt(x):
                return '—' if x is None else f'{x:.7g}'

            lines = [
                text('Planar area: {0:.6f} km²').format(g.area() / 1e6),
                text('Planar perimeter: {0:.6f} km').format(g.length() / 1000),
                text('Cell size: {0:.3f} m · CRS: {1}').format(
                    c["res"], crs.authid()
                ),
                text(
                    'Raw values resampled to the grid, before normalization. '
                    'Current window only.'
                ),
                '',
                text('Raster\tValid N\tMin\tP10\tMedian\tMean\tP90\tMax'),
            ]
            lines.extend(
                '\t'.join([r[0], str(r[1])] + [fmt(x) for x in r[2:]])
                for r in rows
            )
            content = '\n'.join(lines)
            dlg = QDialog(self.dock)
            dlg.setWindowTitle(text('Selection statistics'))
            dlg.resize(760, 380)
            lay = QVBoxLayout(dlg)
            box = QPlainTextEdit(content)
            box.setReadOnly(True)
            lay.addWidget(box)
            copy = QPushButton(text('Copy statistics'))
            copy.clicked.connect(
                lambda: QApplication.clipboard().setText(content)
            )
            lay.addWidget(copy)
            close = QPushButton(text('Close'))
            close.clicked.connect(dlg.accept)
            lay.addWidget(close)
            dlg.exec()
        except Exception as e:
            self.fail(e)

    def erase_aoi(self):
        self.abort_aoi()
        self.clear()
        self.aoi = None
        self.restore_aoi()
        self.status.setText(text('Drawn work area removed.'))

    def update_history_buttons(self):
        if hasattr(self, 'undo'):
            self.undo.setEnabled(
                self.history is not None and self.history.can_undo
            )
            self.redo.setEnabled(
                self.history is not None and self.history.can_redo
            )

    def history_step(self, direction):
        self.live_timer.stop()
        if self.history is None:
            return
        self.last_op = None
        self.history.step(direction)
        self.calculate()
        self.canvas.setFocus()

    def point_cells(self, points, c):
        grid = c['grid']
        crs = grid[-1]
        cc = self.canvas.mapSettings().destinationCrs()
        res = c['res']
        tr = transform(cc, crs) if cc != crs else None
        pts = [tr.transform(p) if tr else p for p in points]
        return [
            ((grid[3] - p.y()) / res, (p.x() - grid[0]) / res) for p in pts
        ]

    def start_barrier(self):
        self.start_tool(False)
        self.draw_mode = 'barrier'
        self.aoi_points = []
        self.aoi_crs = self.canvas.mapSettings().destinationCrs()
        self.status.setText(
            text(
                'Click barrier vertices. Right-click or press Enter to finish.'
            )
        )

    def restore_barriers(self):
        if self.manual_band is None:
            return
        self.manual_band.reset(GEOMETRY.LineGeometry)
        for g, crs in self.manual_lines:
            self.manual_band.addGeometry(g, crs)
        self.manual_band.show()

    def manual_geoms(self, crs):
        gs = []
        for geom, src in self.manual_lines:
            g = QgsGeometry(geom)
            if src != crs:
                g.transform(transform(src, crs))
            gs.append(g)
        return gs

    def boundary_context(
        self, grid, mode, lines, existing, manual, legacy=False
    ):
        """
        Build one zero-width network for exact faults, temporary lines and
        occupied edges.
        """
        x0, y0, x1, y1, nx, ny, crs = grid
        res = (x1 - x0) / nx
        empty = np.zeros((ny, nx), bool)
        old_layer = (
            rasterize(lines, grid)
            if lines and (mode == 1 or (mode == 3 and legacy))
            else empty.copy()
        )
        old_manual = (
            rasterize(manual, grid) if legacy and manual else empty.copy()
        )
        occupied = (
            polygon_only(QgsGeometry.unaryUnion(existing))
            if existing
            else None
        )
        if existing and (occupied.isEmpty() or not occupied.isGeosValid()):
            raise ValueError(
                text('Invalid neighbouring polygons. Check the target layer.')
            )
        neighbor_lines = []
        if occupied is not None and not legacy:
            for poly in (
                occupied.asMultiPolygon()
                if occupied.isMultipart()
                else [occupied.asPolygon()]
            ):
                neighbor_lines.extend(
                    QgsGeometry.fromPolylineXY(ring)
                    for ring in poly
                    if len(ring) > 1
                )
        cut_lines = (
            []
            if legacy
            else (list(lines) if mode == 3 else [])
            + list(manual)
            + neighbor_lines
        )
        line_cells = rasterize(cut_lines, grid) if cut_lines else empty.copy()
        links = None
        if cut_lines:
            segments = []
            for line in cut_lines:
                linear = QgsGeometry(line)
                linear.convertToStraightSegment()
                parts = (
                    linear.asMultiPolyline()
                    if linear.isMultipart()
                    else [linear.asPolyline()]
                )
                for part in parts:
                    pts = [
                        ((p.x() - x0) / res, (y1 - p.y()) / res) for p in part
                    ]
                    segments.extend((*a, *b) for a, b in zip(pts, pts[1:]))
            links = blocked_links((ny, nx), segments)
        return dict(
            vector_cut=bool(cut_lines),
            cut_lines=cut_lines,
            links=links,
            line_cells=line_cells,
            layer_block=old_layer,
            manual_block=old_manual,
            structural_block=old_layer | old_manual,
            occupied=occupied,
            neighbor_lines=neighbor_lines,
        )

    def refresh_barriers(self):
        if self.context is None:
            return
        c = self.context
        manual = self.manual_geoms(c['grid'][-1])
        self.last_op = None
        # Only the temporary lines change. Do not change normalization or erase
        # history.
        b = self.boundary_context(
            c['grid'],
            c['mode'],
            c['lines'],
            c['existing'],
            manual,
            self.auto_mode or self.edit_ref is not None,
        )
        c.update(b)
        c['valid'] = c['base_valid'] & ~c['manual_block']
        if (
            self.history is not None
            and self.history.current.any()
            and not self.auto_mode
        ):
            self.render_selection()

    def erase_barriers(self):
        self.manual_lines = []
        self.restore_barriers()
        try:
            self.refresh_barriers()
            self.status.setText(
                text(
                    'Temporary barriers removed. History retained and preview '
                    'recalculated.'
                )
            )
        except Exception as e:
            self.fail(e)

    def expand_context(self, c, points, ready=None):
        rc = self.point_cells(points, c)
        if all(
            cell_inside(c['valid'].shape, tuple(int(math.floor(v)) for v in p))
            for p in rc
        ):
            return c, self.history
        if c['area'] is not None:
            raise ValueError(text('Click outside the work area extent.'))
        if self.context_dirty:
            raise ValueError(
                text(
                    'Inputs changed. Restore the previous configuration or '
                    'start a new selection before expanding.'
                )
            )
        old = c['grid']
        res = c['res']
        extent = QgsRectangle(*old[:4])
        crs = old[-1]
        cc = self.canvas.mapSettings().destinationCrs()
        tr = transform(cc, crs) if cc != crs else None
        for p in points:
            p = tr.transform(p) if tr else p
            extent.combineExtentWith(
                QgsRectangle(
                    p.x() - 20 * res,
                    p.y() - 20 * res,
                    p.x() + 20 * res,
                    p.y() + 20 * res,
                )
            )
        # Expand only as needed; zooming out alone must not allocate a huge
        # grid.
        if ready:

            def expanded(new):
                ready(*self.expanded_state(new, old, res))

            self.prepare(extent, old, ready=expanded)
            return None
        return self.expanded_state(self.prepare(extent, old), old, res)

    def expanded_state(self, new, old, res):
        ng = new['grid']
        ro = round((ng[3] - old[3]) / res)
        co = round((old[0] - ng[0]) / res)
        h = expanded_history(self.history, new['valid'].shape, ro, co)
        if self.edit_ref is not None:
            baseline = self.edit_base(new)
            baseline[
                ro: ro + self.history.shape[0],
                co: co + self.history.shape[1],
            ] = False
            packed = np.packbits(baseline.ravel())
            h.states = [state | packed for state in h.states]
        return new, h

    @timed('Region growing and selection constraints')
    def region_for(self, c, rc, brush):
        res = c['res']
        self._region_seed = None
        self._region_diagnostics = {}
        if brush:
            region = (
                brush_mask(
                    c['valid'].shape, rc, self.brush_radius.value() / res
                )
                & c['valid']
            )
            if not region.any():
                raise ValueError(
                    text('No valid cells within the brush radius.')
                )
            return region
        seed = tuple(int(math.floor(v)) for v in rc[0])
        why = click_problem(c, seed)
        if (
            why
            and c['mode'] == 3
            and cell_inside(c['valid'].shape, seed)
            and c['layer_block'][seed]
            and not c['manual_block'][seed]
            and not c['existing_block'][seed]
            and not c['area_block'][seed]
            and all(np.isfinite(a[seed]) for a in c['arrays'])
        ):
            row, col = rc[0]
            grid = c['grid']
            p = QgsPointXY(grid[0] + col * res, grid[3] - row * res)
            pg = QgsGeometry.fromPointXY(p)
            refs = [
                structure_line
                for structure_line in c['lines']
                if structure_line.distance(pg) <= 3 * res
            ]
            if any(
                structure_line.distance(pg) <= max(0.001, res * 1e-6)
                for structure_line in refs
            ):
                raise ValueError(
                    text(
                        'Click slightly to the desired side of the structure, '
                        'away from the line itself.'
                    )
                )
            candidates = []
            for r in range(
                max(0, seed[0] - 2), min(c['valid'].shape[0], seed[0] + 3)
            ):
                for k in range(
                    max(0, seed[1] - 2), min(c['valid'].shape[1], seed[1] + 3)
                ):
                    if not c['valid'][r, k]:
                        continue
                    dist = math.hypot(r + 0.5 - row, k + 0.5 - col)
                    if dist > 2.0:
                        continue
                    q = QgsPointXY(
                        grid[0] + (k + 0.5) * res, grid[3] - (r + 0.5) * res
                    )
                    segment = QgsGeometry.fromPolylineXY([p, q])
                    if any(
                        structure_line.intersects(segment)
                        for structure_line in refs
                    ):
                        continue
                    candidates.append((dist, r, k))
            if candidates:
                _, r, k = min(candidates)
                seed = (r, k)
                why = None
        links = c.get('links')
        exact_edge = (
            links is not None
            and cell_inside(c['valid'].shape, seed)
            and c['line_cells'][seed]
        )
        if why and not (
            exact_edge
            and c['existing_block'][seed]
            and not c['area_block'][seed]
            and not c['structural_block'][seed]
            and all(np.isfinite(a[seed]) for a in c['arrays'])
        ):
            raise ValueError(why)
        if exact_edge:
            # Actual click and its raster centre may be on opposite sides.
            row, col = rc[0]
            grid = c['grid']
            p = QgsPointXY(grid[0] + col * res, grid[3] - row * res)
            pg = QgsGeometry.fromPointXY(p)
            refs = [
                structure_line
                for structure_line in c['cut_lines']
                if structure_line.distance(pg) <= 3 * res
            ]
            occupied = c.get('occupied')
            if occupied is not None and occupied.intersects(pg):
                raise ValueError(
                    text(
                        'Click outside the mapped polygon on the side to add.'
                    )
                )
            if any(
                structure_line.distance(pg) <= max(0.001, res * 1e-6)
                for structure_line in refs
            ):
                raise ValueError(
                    text('Click slightly to the desired side of the barrier.')
                )
            candidates = []
            for r in range(
                max(0, seed[0] - 2), min(c['valid'].shape[0], seed[0] + 3)
            ):
                for k in range(
                    max(0, seed[1] - 2), min(c['valid'].shape[1], seed[1] + 3)
                ):
                    if not c['valid'][r, k] or links[2][r, k]:
                        continue
                    d = math.hypot(r + 0.5 - row, k + 0.5 - col)
                    if d > 2.0:
                        continue
                    q = QgsPointXY(
                        grid[0] + (k + 0.5) * res, grid[3] - (r + 0.5) * res
                    )
                    seg = QgsGeometry.fromPolylineXY([p, q])
                    if any(
                        structure_line.intersects(seg)
                        for structure_line in refs
                    ):
                        continue
                    candidates.append((d, r, k))
            if not candidates:
                raise ValueError(
                    text(
                        'No valid cell centre on the clicked side. Reduce the '
                        'working cell size.'
                    )
                )
            _, r, k = min(candidates)
            seed = (r, k)
        mode = ['absolute', 'relative', 'composition', 'high', 'low'][
            self.grow_mode.currentIndex()
        ]
        valid = c['valid'] if links is None else c['valid'] & ~links[2]
        region = grow_adaptive(
            c['filtered'],
            c['raw_weights'],
            c['bands'],
            c['weights'],
            valid,
            seed,
            self.tol.value() / 100,
            self.radius.value(),
            mode,
            self.bg.value(),
            links,
            diagnostics=self._region_diagnostics,
        )
        if c['slope'] is not None and self.sw.value() and self.sd.value():
            region = refine(
                region,
                valid,
                c['slope'],
                seed,
                self.sd.value() / res,
                self.sw.value() / 100,
                links,
            )
        if c.get('vector_cut'):
            # Verify each click separately, before it enters cumulative
            # history.
            # The halo is only a geometric envelope; it is never selection
            # evidence.
            # A dangling line cannot partition a polygon; a true route around
            # its
            # tip therefore remains possible. A fully cut face cannot inherit
            # cells on its other side through raster discretization.
            envelope = region | (
                ndi.binary_dilation(
                    region, structure=ndi.generate_binary_structure(2, 2)
                )
                & c['line_cells']
                & (c['valid'] | c['existing_block'])
                & ~c['area_block']
                & ~c['structural_block']
            )
            body = polygon_only(polygonize(envelope, c['grid']))
            grid = c['grid']
            row, col = seed
            point = QgsGeometry.fromPointXY(
                QgsPointXY(
                    grid[0] + (col + 0.5) * res, grid[3] - (row + 0.5) * res
                )
            )
            face = clicked_faces(body, c['cut_lines'], point, res)
            restricted = region & rasterize([face], grid, False)
            if not restricted[seed]:
                raise ValueError(
                    text(
                        'The structural face does not contain the clicked '
                        'cell.'
                    )
                )
            region = reachable(restricted, seed, links)
        self._region_seed = seed
        return region

    def apply_click(self, points, op, brush):
        if self.raster_task is not None:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.live_timer.stop()
            c = self.context if not self.auto_mode else None
            fresh = c is None
            if self.edit_ref is not None and op == 'replace':
                op = 'add'
            if self.edit_ref is not None and self.context_dirty:
                raise ValueError(
                    text(
                        'Inputs changed during feature editing. Confirm or '
                        'cancel before changing the grid.'
                    )
                )
            planned = None
            if c is not None and op == 'replace':
                # A normal click starts a selection in the current
                # viewport/AOI.
                # Only reuse the old lattice if the newly planned one matches.
                planned = self.plan_work_window()
                rc = self.point_cells(points, c)
                fresh = (
                    self.context_dirty
                    or not same_grid(c['grid'], planned['grid'])
                    or not cell_inside(
                        c['valid'].shape,
                        tuple(int(math.floor(v)) for v in rc[0]),
                    )
                )

            def ready(context, history):
                self.finish_click(context, history, points, op, brush, fresh)

            if fresh:
                self.prepare(
                    planned=planned,
                    ready=lambda new: ready(
                        new, MaskHistory(new['valid'].shape)
                    ),
                )
            else:
                state = self.expand_context(c, points, ready)
                if state is not None:
                    performance(
                        text('Click on existing grid: raster data reused')
                    )
                    ready(*state)
        except Exception as e:
            self.fail(e)
        finally:
            QApplication.restoreOverrideCursor()

    def finish_click(self, c, h, points, op, brush, fresh):
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            rc = self.point_cells(points, c)
            region = self.region_for(c, rc, brush)
            performance(
                text('Clicked region: {0:,} of {1:,} cells').format(
                    np.count_nonzero(region), region.size
                )
            )
            changed_window = (
                fresh and self.history is not None and not self.context_dirty
            )
            if fresh:
                self.clear()
                self.auto_mode = False
            self.context = c
            self.history = h
            before = h.current.copy()
            before_anchors = h.anchors
            before_index = h.index
            h.apply(
                region, op, anchor=self._region_seed if not brush else None
            )
            if op == 'replace' and not brush:
                self.seed_log = []
                self.render_seeds()
            self.last_op = None
            if not brush and (
                before_index != h.index
                or before_anchors != h.anchors
                or not np.array_equal(before, h.current)
            ):
                self.seed_log.append(
                    (
                        QgsPointXY(points[0]),
                        self.canvas.mapSettings().destinationCrs(),
                    )
                )
                self.render_seeds()
                self.last_op = (
                    h.index,
                    rc,
                    op,
                    np.packbits(before.ravel()),
                    before_anchors,
                )
            self.update_history_buttons()
            self.render_selection()
            if changed_window:
                self.status.setText(
                    self.status.text()
                    + text(' | New grid: previous history reset.')
                )
            if 'fallback_tolerance' in self._region_diagnostics:
                self.status.setText(
                    self.status.text()
                    + text(
                        ' | No directional contrast: similarity ({0:g}%).'
                    ).format(
                        self._region_diagnostics['fallback_tolerance'] * 100
                    )
                )
        except Exception as e:
            self.fail(e)
        finally:
            QApplication.restoreOverrideCursor()

    def schedule_last(self, *args):
        if (
            not self.applying_settings
            and self.last_op is not None
            and self.live.isChecked()
        ):
            self.live_timer.start()

    def recalculate_last(self):
        if (
            self.last_op is None
            or self.history is None
            or not self.live.isChecked()
        ):
            return
        idx, rc, op, packed, before_anchors = self.last_op
        h = self.history
        if h.index != idx or self.context_dirty:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            region = self.region_for(self.context, rc, False)
            before = (
                np.unpackbits(packed, count=int(np.prod(h.shape)))
                .reshape(h.shape)
                .astype(bool)
            )
            new = (
                before | region
                if op == 'add'
                else before & ~region if op == 'subtract' else region
            )
            h.states[idx] = np.packbits(new.ravel())
            h.states = h.states[: idx + 1]
            h.anchor_states[idx] = h.next_anchors(
                before_anchors, new, op, self._region_seed
            )
            h.anchor_states = h.anchor_states[: idx + 1]
            self.update_history_buttons()
            self.render_selection()
            if 'fallback_tolerance' in self._region_diagnostics:
                self.status.setText(
                    self.status.text()
                    + text(
                        ' | No directional contrast: similarity ({0:g}%).'
                    ).format(
                        self._region_diagnostics['fallback_tolerance'] * 100
                    )
                )
        except Exception as e:
            self.fail(e)
        finally:
            QApplication.restoreOverrideCursor()

    def fail(self, e):
        self.status.setText(text('Error: ') + str(e))
        self.iface.messageBar().pushMessage(
            'Geo Magic Wand',
            str(e),
            level=Qgis.MessageLevel.Warning,
            duration=8,
        )
        QgsMessageLog.logMessage(
            traceback.format_exc(), 'Geo Magic Wand', Qgis.MessageLevel.Warning
        )

    def calculate(self):
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            if self.auto_mode:
                self.result = None
                self.result_parts = None
                self.auto_result = None
                self.preview.reset(GEOMETRY.PolygonGeometry)
                self.save.setEnabled(False)
                c = self.prepare()
                labels = auto_domains(
                    c['filtered'],
                    c['raw_weights'],
                    c['allowed'] & ~c['manual_block'],
                    self.classes.value(),
                    c['norm'],
                    self.passes.value(),
                    min_pixels=math.ceil(
                        self.auto_min.value() * 10000 / c['res'] ** 2
                    ),
                )
                self.show_auto(
                    labels,
                    c['grid'],
                    c['area'],
                    self.canvas.mapSettings().destinationCrs(),
                )
            elif self.history is not None:
                self.render_selection()
            self.update_history_buttons()
        except Exception as e:
            self.fail(e)
        finally:
            QApplication.restoreOverrideCursor()

    @timed('Grid planning')
    def plan_work_window(self, requested_extent=None, old_grid=None):
        inputs = self.base_inputs + [
            (layer_selector, w, b) for layer_selector, w, b, h in self.extra
        ]
        active = [
            (layer_selector.currentLayer(), w.value(), b.value())
            for layer_selector, w, b in inputs
            if layer_selector.currentLayer() is not None and w.value() > 0
        ]
        if not active:
            raise ValueError(text('Select at least one active raster.'))
        if len(active) > 20:
            raise ValueError(text('Up to 20 active rasters are supported.'))
        if len({(raster.id(), b) for raster, w, b in active}) != len(active):
            raise ValueError(
                text('Choose distinct raster and band combinations.')
            )
        ref = active[0][0]
        crs = (
            old_grid[-1]
            if old_grid is not None
            else work_crs(self.canvas, ref)
        )
        cc = self.canvas.mapSettings().destinationCrs()
        area = self.area.currentLayer()
        area_geoms = []
        area_union = None
        if self.aoi is not None:
            area_union = QgsGeometry(self.aoi[0])
            ac = self.aoi[1]
            if ac != crs:
                area_union.transform(transform(ac, crs))
            extent = area_union.boundingBox()
        elif area:
            if not area.crs().isValid():
                raise ValueError(text('Work area has no valid CRS.'))
            if (
                self.area_selected.isChecked()
                and not area.selectedFeatureCount()
            ):
                raise ValueError(text('Select work area polygons.'))
            tr = transform(area.crs(), crs) if area.crs() != crs else None
            fs = (
                area.getSelectedFeatures()
                if self.area_selected.isChecked()
                else area.getFeatures()
            )
            for f in fs:
                g = QgsGeometry(f.geometry())
                if g.isEmpty():
                    continue
                if tr:
                    g.transform(tr)
                if not g.isGeosValid():
                    g = g.makeValid()
                area_geoms.append(g)
            if not area_geoms:
                raise ValueError(text('Work area has no geometries.'))
            area_union = polygon_only(QgsGeometry.unaryUnion(area_geoms))
            extent = area_union.boundingBox()
        else:
            extent = (
                requested_extent
                if requested_extent is not None
                else to_extent(self.canvas.extent(), cc, crs)
            )
        if old_grid is None:
            extent = extent.intersect(to_extent(ref.extent(), ref.crs(), crs))
        if extent.isEmpty():
            raise ValueError(
                text(
                    'The visible extent does not intersect the reference '
                    'raster.'
                )
            )
        if old_grid is not None:
            res = (old_grid[2] - old_grid[0]) / old_grid[4]
        elif self.cell.value():
            res = float(self.cell.value())
        else:
            ex = to_extent(ref.extent(), ref.crs(), crs)
            res = max(ex.width() / ref.width(), ex.height() / ref.height())
        requested_res = res
        auto_resolution = old_grid is None and self.cell.value() == 0
        x0, y0, nx, ny, res, adjusted = plan_grid(
            (
                extent.xMinimum(),
                extent.yMinimum(),
                extent.xMaximum(),
                extent.yMaximum(),
            ),
            res,
            MAX_CELLS,
            automatic=auto_resolution,
            origin=old_grid[:2] if old_grid is not None else None,
        )
        x1 = x0 + nx * res
        y1 = y0 + ny * res
        grid = (x0, y0, x1, y1, nx, ny, crs)
        return dict(
            active=active,
            grid=grid,
            res=res,
            area=area_union,
            requested_res=requested_res,
            adjusted=adjusted,
        )

    def prepare(
        self, requested_extent=None, old_grid=None, planned=None, ready=None
    ):
        started = perf_counter()
        plan = (
            planned
            if planned is not None
            else self.plan_work_window(requested_extent, old_grid)
        )
        active = plan['active']
        grid = plan['grid']
        res = plan['res']
        area_union = plan['area']
        requested_res = plan['requested_res']
        adjusted = plan['adjusted']
        x0, y0, x1, y1, nx, ny, crs = grid
        weights = [w for raster, w, b in active]
        mask_start = perf_counter()
        mode = self.mode.currentIndex()
        struct = self.lines.currentLayer()
        lines = (
            geometries(struct, grid, self.selected.isChecked())
            if mode and struct
            else []
        )
        target = self.dest.currentLayer()
        exclude = (
            self.edit_ref[1]
            if self.edit_ref is not None
            and target is not None
            and self.edit_ref[0] == target.id()
            else None
        )
        existing = (
            geometries(target, grid, exclude=exclude)
            if target and self.no_overlap.isChecked() and not self.auto_mode
            else []
        )
        b = self.boundary_context(
            grid,
            mode,
            lines,
            existing,
            self.manual_geoms(crs),
            self.auto_mode or self.edit_ref is not None,
        )
        existing_block = (
            rasterize(existing, grid, False)
            if existing
            else np.zeros((ny, nx), bool)
        )
        area_block = (
            ~rasterize([area_union], grid, False)
            if area_union is not None
            else np.zeros((ny, nx), bool)
        )
        blocked = b['layer_block'] | existing_block | area_block
        manual_block = b['manual_block']
        norm = 'asinh' if self.norm.currentIndex() else 'linear'
        allowed = ~blocked
        records = [
            text('Grid {0} × {1}, {2} band(s)').format(nx, ny, len(active)),
            text('geometries, barriers and masks = {0:.3f} s').format(
                perf_counter() - mask_start
            ),
        ]
        slope = self.sl.currentLayer()
        arguments = (
            [raster_source(raster, band) for raster, w, band in active],
            raster_source(slope, 1) if slope and not self.auto_mode else None,
            (grid[:4], nx, ny, crs.toWkt()),
            weights,
            norm,
            allowed,
            ['none', 'median', 'gaussian'][self.filter.currentIndex()],
            self.filter_radius.value(),
        )
        context = dict(
            grid=grid,
            res=res,
            area=area_union,
            existing_block=existing_block,
            area_block=area_block,
            input_names=[
                text('{0} (band {1})').format(raster.name(), band)
                for raster, w, band in active
            ],
            lines=lines,
            existing=existing,
            target=target.id() if target else None,
            mode=mode,
            no_overlap=self.no_overlap.isChecked(),
            raw_weights=weights,
            allowed=allowed,
            norm=norm,
            **b,
        )

        def complete(result):
            context.update(result)
            context['valid'] = result['base_valid'] & ~manual_block
            self.report_grid(res, nx, ny, adjusted, requested_res)
            performance(
                text('Total grid preparation = {0:.3f} s').format(
                    perf_counter() - started
                )
            )
            return context

        if ready is None:
            try:
                return complete(prepare_rasters(*arguments, records))
            finally:
                performance(' | '.join(records))

        self.start_raster_task(
            arguments,
            records,
            lambda result: ready(complete(result)),
            [raster for raster, w, band in active]
            + [
                layer
                for layer in (slope, struct, target, self.area.currentLayer())
                if layer
            ],
        )

    def cancel_raster_task(self):
        if self.raster_task is not None:
            self.raster_task.cancel()

    def start_raster_task(self, arguments, records, ready, layers):
        if self.raster_task is not None:
            raise ValueError(
                text(
                    'Wait until the current preparation finishes or '
                    'cancellation completes.'
                )
            )
        dialog = QProgressDialog(
            text('Preparing raster bands and grid…'),
            text('Cancel'),
            0,
            100,
            self.dock,
        )
        dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)

        def finished(error, result=None):
            performance(' | '.join(records))
            if self.raster_task is not task:
                return
            self.raster_task = None
            self.canvas.destinationCrsChanged.disconnect(task.cancel)
            dialog.canceled.disconnect(task.cancel)
            dialog.hide()
            dialog.deleteLater()
            try:
                if task.isCanceled() or isinstance(error, PreparationCanceled):
                    self.status.setText(text('Preparation cancelled.'))
                elif error is not None:
                    raise error
                else:
                    ready(result)
            except Exception as exc:
                self.fail(exc)

        task = QgsTask.fromFunction(
            text('Geo Magic Wand · raster preparation'),
            raster_worker,
            on_finished=finished,
            arguments=arguments,
            records=records,
        )
        task.setDependentLayers(layers)
        self.canvas.destinationCrsChanged.connect(task.cancel)
        dialog.canceled.connect(task.cancel)
        task.progressChanged.connect(
            lambda value: (
                dialog.setValue(int(value))
                if self.raster_task is task
                else None
            )
        )
        self.raster_task = task
        dialog.show()
        QgsApplication.taskManager().addTask(task)

    def report_grid(self, res, nx, ny, adjusted, requested_res):
        self.grid_info.setText(
            text('Last grid: {0:.2f} m | {1:,} × {2:,} cells').format(
                res, nx, ny
            )
            + (
                text(
                    ' | Auto: increased from {0:.2f} m to fit the cell limit.'
                ).format(requested_res)
                if adjusted
                else ''
            )
        )
        if adjusted:
            self.iface.messageBar().pushMessage(
                'Geo Magic Wand',
                text(
                    'Cell size automatically increased from {0:.2f} to '
                    '{1:.2f} m for this extent. Use a smaller area for more '
                    'detail.'
                ).format(requested_res, res),
                level=Qgis.MessageLevel.Info,
                duration=8,
            )

    def render_structural_blocks(self, c):
        """
        Separate graph components BEFORE cleaning and finishing the geometry.
        """
        grid = c['grid']
        res = c['res']
        crs = grid[-1]
        cc = self.canvas.mapSettings().destinationCrs()
        lines = c['cut_lines']
        raw = self.history.current & c['valid']
        seeds = self.history.anchors
        labels, n = component_labels(raw, c['links'])
        slices = ndi.find_objects(labels)
        valid = c['base_valid'] & (~c['manual_block'] | raw)
        min_area = math.ceil(self.islands.value() * 10000 / res**2)
        max_hole = math.floor(self.holes.value() * 10000 / res**2)
        counts = np.bincount(labels.ravel(), minlength=n + 1)
        parts = []
        adjusted = 0
        cuts = 0
        discarded = 0
        skipped = 0
        existing_union = c['occupied']

        def constrained_finish(body, factor):
            g, _ = finish_components(
                body,
                self.simpl.value() * factor,
                math.floor(self.smooth.value() * factor + 0.5),
                polygon_only,
            )
            if c['mode'] == 1 and c['lines']:
                g, _ = protect_finish(body, g, c['lines'], res, polygon_only)
            if (
                c['mode'] in (1, 2)
                and c['lines']
                and factor
                and self.st.value() > 0
            ):
                tol = (
                    min(self.st.value(), 1.5 * res)
                    if c['mode'] == 1
                    else self.st.value()
                )
                snapped, ok = snap_lines(g, c['lines'], crs, tol * factor)
                if ok and (
                    c['mode'] == 2 or not crosses(snapped, c['lines'], res)
                ):
                    g = snapped
            if existing_union is not None:
                # Add only a temporary local connection before exact vector
                # cut.
                g = close_neighbor_gaps(
                    g,
                    body,
                    existing_union,
                    res,
                    self.neighbor.value(),
                    polygon_only,
                )
            return g

        def clip_finish(g):
            if c['area'] is not None:
                g = polygon_only(g.intersection(c['area']))
            if existing_union is not None:
                g = polygon_only(g.difference(existing_union))
            return g

        self.result = None
        self.result_parts = None
        self.preview.reset(GEOMETRY.PolygonGeometry)
        self.save.setEnabled(False)
        for tag, sl in enumerate(slices, 1):
            if sl is None or counts[tag] < max(1, min_area):
                continue
            # Two cells of padding suffice for the one-cell geometric halo.
            r0 = max(0, sl[0].start - 2)
            r1 = min(raw.shape[0], sl[0].stop + 2)
            k0 = max(0, sl[1].start - 2)
            k1 = min(raw.shape[1], sl[1].stop + 2)
            window = (slice(r0, r1), slice(k0, k1))
            local = labels[window] == tag
            local_valid = (
                valid[window]
                & ~c['links'][2][window]
                & ((labels[window] == 0) | local)
            )
            clean = cleanup_mask(local, local_valid, max_hole, 0)
            # Keep the structural halo temporary. Other blocks are not part of
            # this component's evidence or input to its cartographic finish.
            halo = (
                ndi.binary_dilation(
                    clean, structure=ndi.generate_binary_structure(2, 2)
                )
                & c['line_cells'][window]
                & (c['valid'][window] | c['existing_block'][window])
                & ~c['area_block'][window]
                & ~c['structural_block'][window]
            )
            envelope = clean | halo
            subgrid = (
                grid[0] + k0 * res,
                grid[3] - r1 * res,
                grid[0] + k1 * res,
                grid[3] - r0 * res,
                k1 - k0,
                r1 - r0,
                crs,
            )
            body = polygon_only(polygonize(envelope, subgrid))
            core = local & ~c['line_cells'][window]
            support = polygon_only(
                polygonize(core if core.any() else local, subgrid)
            )
            component_seeds = (
                []
                if seeds is None
                else [(r, k) for r, k in seeds if labels[r, k] == tag]
            )
            # A manual edit can leave a disconnected piece without a click.
            # Use an actual selected centre, not a cell in the structural halo.
            if not component_seeds:
                rr, kk = np.where(core if core.any() else local)
                if not len(rr):
                    continue
                i = len(rr) // 2
                component_seeds = [(int(rr[i]) + r0, int(kk[i]) + k0)]
            anchors = [
                QgsGeometry.fromPointXY(
                    QgsPointXY(
                        grid[0] + (k + 0.5) * res, grid[3] - (r + 0.5) * res
                    )
                )
                for r, k in component_seeds
            ]
            block, factor, ncuts, nremoved = finish_independent_block(
                body,
                support,
                lines,
                res,
                anchors,
                constrained_finish,
                polygon_only,
                clip_finish,
                junction_smooth=self.smooth.value() > 0,
            )
            adjusted += int(factor < 1)
            cuts += ncuts
            discarded += nremoved
            # Keep the first accepted face intact if free edges of separate
            # components overlap. A shared fault itself has zero area.
            if parts:
                previous = QgsGeometry.unaryUnion(parts)
                new = []
                for p in block:
                    if p.intersection(previous).area() > max(
                        1e-8, res**2 * 1e-10
                    ):
                        p = polygon_only(p.difference(previous))
                        skipped += 1
                    if not p.isEmpty():
                        new.extend(
                            p.asGeometryCollection()
                            if p.isMultipart()
                            else [p]
                        )
                block = new
            if any(not any(p.intersects(a) for p in block) for a in anchors):
                raise ValueError(
                    text(
                        'Block conflict: overlap prevention excluded a seed. '
                        'Reduce simplification or use a smaller cell.'
                    )
                )
            parts.extend(block)
        if not parts:
            self.status.setText(
                text(
                    'Selection empty after removing islands. Reduce the '
                    'minimum area or add cells.'
                )
            )
            return
        g = polygon_only(QgsGeometry.unaryUnion(parts))
        if g.isEmpty() or not g.isGeosValid():
            raise ValueError(text('Invalid final block geometry.'))
        self.result = (g, crs)
        self.result_parts = parts
        self.target_snapshot = c['target']
        self.area_live.setText(
            text('Preview area: {0:.3f} km²').format(g.area() / 1e6)
        )
        for i, part in enumerate(parts):
            mg = QgsGeometry(part)
            if crs != cc:
                mg.transform(transform(crs, cc))
            self.preview.addGeometry(mg, cc, i == len(parts) - 1)
        self.preview.show()
        self.save.setEnabled(True)
        self.status.setText(
            text(
                'Preview: {0:.3f} km² | cell {1:.1f} m | {2} independent '
                'faces | {3} boundary lines | {4} cuts | {5} discarded faces '
                '| {6} blocks with reduced finishing | {7} local overlaps '
                'clipped | {8} operations.'
            ).format(
                g.area() / 1e6,
                res,
                len(parts),
                len(lines),
                cuts,
                discarded,
                adjusted,
                skipped,
                self.history.index,
            )
        )

    @timed('Preview geometry and rendering')
    def render_selection(self):
        self.vector_undo = None
        self.area_live.setText(text('Preview area: —'))
        c = self.context
        grid = c['grid']
        res = c['res']
        crs = grid[-1]
        cc = self.canvas.mapSettings().destinationCrs()
        nx, ny = grid[4:6]
        lines = c['lines']
        mode = c['mode']
        area_union = c['area']
        existing = c['existing']
        if self.edit_ref is not None:
            self.render_existing(c)
            return
        if c.get('vector_cut'):
            self.render_structural_blocks(c)
            return
        mask = cleanup_mask(
            self.history.current,
            c['base_valid'] & (~c['manual_block'] | self.history.current),
            math.floor(self.holes.value() * 10000 / res**2),
            math.ceil(self.islands.value() * 10000 / res**2),
        )
        self.result = None
        self.result_parts = None
        self.preview.reset(GEOMETRY.PolygonGeometry)
        self.save.setEnabled(False)
        if not mask.any():
            self.status.setText(text('Empty selection. Undo or add regions.'))
            return
        initial = int(mask.sum())
        touches = bool(
            mask[0, :].any()
            or mask[-1, :].any()
            or mask[:, 0].any()
            or mask[:, -1].any()
        )
        g = polygon_only(polygonize(mask, grid))
        notes = []
        original = QgsGeometry(g)
        # Finish components independently: a bad island or one fault must not
        # cancel the cartographic finish of the entire selection.
        g, failed = finish_components(
            original, self.simpl.value(), self.smooth.value(), polygon_only
        )
        if failed:
            notes.append(
                text(
                    'Original boundary retained for {0} invalid component(s).'
                ).format(failed)
            )
        hard_lines = (
            lines + self.manual_geoms(crs)
            if mode in (1, 3) and not c.get('vector_cut')
            else self.manual_geoms(crs)
        )
        if hard_lines:
            g, protected = protect_finish(
                original, g, hard_lines, res, polygon_only
            )
            if protected:
                notes.append(
                    text(
                        'Protected the boundary along {0} segment(s) near '
                        'barriers.'
                    ).format(protected)
                )
        if mode in (1, 2) and lines:
            tol = float(self.st.value())
            if mode == 1:
                tol = min(tol, 1.5 * res)
            if tol > 0:
                out, ok = snap_lines(g, lines, crs, tol)
                if ok and mode == 1:
                    # Reject a snap that puts a reference line in the polygon
                    # interior.
                    inner = out.buffer(-max(0.001, res * 1e-5), 5)
                    if not inner.isEmpty() and any(
                        line.intersects(inner)
                        and line.intersection(inner).length()
                        > max(0.001, res * 1e-5)
                        for line in lines
                    ):
                        ok = False
                if ok:
                    g = out
                else:
                    notes.append(
                        text(
                            'Snap skipped because of invalid geometry or a '
                            'barrier crossing.'
                        )
                    )
        if area_union is not None:
            g = polygon_only(g.intersection(area_union))
        if existing:
            if self.neighbor.value() > 0:
                boundaries = []
                for obj in existing:
                    polys = (
                        obj.asMultiPolygon()
                        if obj.isMultipart()
                        else [obj.asPolygon()]
                    )
                    for poly in polys:
                        for ring in poly:
                            if len(ring) > 1:
                                boundaries.append(
                                    QgsGeometry.fromPolylineXY(ring)
                                )
                snapped, ok = snap_lines(
                    g, boundaries, crs, self.neighbor.value()
                )
                if ok:
                    if hard_lines:
                        snapped, _ = protect_finish(
                            g, snapped, hard_lines, res, polygon_only
                        )
                    g = snapped
                if area_union is not None:
                    g = polygon_only(g.intersection(area_union))
            union = QgsGeometry.unaryUnion(existing)
            if union.isEmpty():
                raise ValueError(
                    text('Could not union the existing polygons.')
                )
            g = polygon_only(g.difference(union))
        if g.isEmpty() or not g.isGeosValid() or g.area() <= 0:
            raise ValueError(
                text('Final geometry empty or invalid. Adjust the settings.')
            )
        self.result = (g, crs)
        self.target_snapshot = c['target']
        self.area_live.setText(
            text('Preview area: {0:.3f} km²').format(g.area() / 1e6)
        )
        mapgeom = QgsGeometry(g)
        if crs != cc:
            mapgeom.transform(transform(crs, cc))
        if self.result_parts is not None:
            for i, part in enumerate(self.result_parts):
                mg = QgsGeometry(part)
                if crs != cc:
                    mg.transform(transform(crs, cc))
                self.preview.addGeometry(
                    mg, cc, i == len(self.result_parts) - 1
                )
        else:
            self.preview.setToGeometry(mapgeom, cc)
        self.preview.show()
        self.save.setEnabled(True)
        if touches:
            notes.append(
                text(
                    'The region touches the window edge. If the area is not '
                    'fixed, pan and Shift-click beyond the edge to expand.'
                )
            )
        if initial <= 2:
            notes.append(
                text('Very small initial region. Check the tolerance.')
            )
        self.status.setText(
            text(
                'Preview: {0:.3f} km² | cell {1:.1f} m | {2} × {3} | {4} '
                'initial pixels | {5} operations in history. '
            ).format(g.area() / 1e6, res, nx, ny, initial, self.history.index)
            + ' '.join(notes)
        )

    def render_existing(self, c):
        grid = c['grid']
        crs = grid[-1]
        cc = self.canvas.mapSettings().destinationCrs()
        base = self.edit_base(c)
        mask = self.history.current
        self.result = None
        self.result_parts = None
        self.save.setEnabled(False)
        self.preview.reset(GEOMETRY.PolygonGeometry)
        g = self.edit_original(crs)
        added = mask & ~base
        removed = base & ~mask
        if removed.any():
            g = polygon_only(g.difference(polygonize(removed, grid)))
        if added.any():
            a = polygon_only(polygonize(added, grid))
            if c['area'] is not None:
                a = polygon_only(a.intersection(c['area']))
            if c['existing']:
                a = polygon_only(
                    a.difference(QgsGeometry.unaryUnion(c['existing']))
                )
            if not a.isEmpty():
                g = polygon_only(g.combine(a))
        if g.isEmpty() or not g.isGeosValid() or g.area() <= 0:
            raise ValueError(
                text(
                    'This edit would produce an empty or invalid geometry. '
                    'Undo the edit.'
                )
            )
        self.result = (g, crs)
        self.target_snapshot = c['target']
        self.area_live.setText(
            text('Preview area: {0:.3f} km²').format(g.area() / 1e6)
        )
        mg = QgsGeometry(g)
        if crs != cc:
            mg.transform(transform(crs, cc))
        self.preview.setToGeometry(mg, cc)
        self.preview.show()
        self.save.setEnabled(True)
        self.status.setText(
            text(
                'Editing feature {0}: {1:.3f} km². +{2} / −{3} cells. '
                'Original boundary retained outside edited cells. Vector '
                'finishing is disabled in this mode.'
            ).format(
                self.edit_ref[1],
                g.area() / 1e6,
                int(added.sum()),
                int(removed.sum()),
            )
        )

    def show_auto(self, labels, grid, area_union, cc):
        crs = grid[-1]
        gs = polygonize_labels(labels, grid)
        result = []
        for k, g in gs:
            if area_union is not None:
                g = polygon_only(g.intersection(area_union))
            if not g.isEmpty() and g.area() > 0:
                result.append((k, g))
        if not result:
            raise ValueError(text('AutoMap produced no domains.'))
        self.auto_result = (result, crs)
        # Show internal edges without dissolving them.
        subset = result[:3000]
        for i, (k, g) in enumerate(subset):
            mg = QgsGeometry(g)
            if crs != cc:
                mg.transform(transform(crs, cc))
            self.preview.addGeometry(mg, cc, i == len(subset) - 1)
        self.preview.show()
        self.save.setEnabled(True)
        self.status.setText(
            text(
                'AutoMap: {0} polygons, {1} classes. Export to a new '
                'temporary layer. The preview shows up to 3,000 features. '
                'This mode skips slope adjustment and snapping.'
            ).format(len(result), len(set(k for k, g in result)))
        )

    def insert_auto(self):
        gs, crs = self.auto_result
        layer = QgsVectorLayer(
            'MultiPolygon', 'Geo Magic Wand — AutoMap', 'memory'
        )
        layer.setCrs(crs)
        provider = layer.dataProvider()
        provider.addAttributes(
            [
                QgsField('class_id', FIELD_INT),
                QgsField('area_m2', FIELD_DOUBLE),
            ]
        )
        layer.updateFields()
        fs = []
        for k, g in gs:
            f = QgsFeature(layer.fields())
            g = QgsGeometry(g)
            g.convertToMultiType()
            f.setGeometry(g)
            f.setAttributes([int(k), g.area()])
            fs.append(f)
        ok, _ = provider.addFeatures(fs)
        if not ok:
            raise ValueError(text('Could not create the AutoMap layer.'))
        categories = []
        for i, k in enumerate(sorted({k for k, g in gs})):
            color = QColor.fromHsv((i * 137) % 360, 110, 225)
            symbol = QgsFillSymbol.createSimple(
                {
                    'color': color.name(),
                    'outline_color': '65,65,65,255',
                    'outline_width': '0.15',
                }
            )
            categories.append(
                QgsRendererCategory(
                    int(k), symbol, text('Domain {0}').format(k)
                )
            )
        layer.setRenderer(QgsCategorizedSymbolRenderer('class_id', categories))
        layer.updateExtents()
        QgsProject.instance().addMapLayer(layer)
        self.clear()
        self.auto_mode = False
        self.status.setText(
            text(
                'AutoMap layer created and styled by class_id. Export to '
                'GeoPackage. Class IDs require geological interpretation.'
            )
        )

    def insert(self):
        if self.live_timer.isActive():
            self.live_timer.stop()
            self.recalculate_last()
        if self.auto_result is not None:
            try:
                self.insert_auto()
            except Exception as e:
                self.fail(e)
            return
        if self.result is None:
            return
        try:
            g, crs = self.result
            g = QgsGeometry(g)
            target = self.dest.currentLayer()
            if (target.id() if target else None) != self.target_snapshot:
                raise ValueError(
                    text('Target layer changed. Recalculate the preview.')
                )
            if self.edit_ref is not None:
                self.update_existing(target, g, crs)
                return
            if target is None:
                if self.attr_mode.currentIndex() in (1, 2):
                    raise ValueError(
                        text(
                            'Choose an existing target layer to copy '
                            'attributes, or select Open form.'
                        )
                    )
                target = QgsVectorLayer(
                    'MultiPolygon', text('Geo Magic Wand — polygons'), 'memory'
                )
                target.setCrs(crs)
                QgsProject.instance().addMapLayer(target)
            parts = (
                [QgsGeometry(p) for p in self.result_parts]
                if self.result_parts is not None
                else [g]
            )
            tr = transform(crs, target.crs()) if target.crs() != crs else None
            checked = []
            for part in parts:
                if tr:
                    part.transform(tr)
                if self.no_overlap.isChecked() or (
                    self.context is not None and self.context['no_overlap']
                ):
                    others = []
                    for f in target.getFeatures(
                        QgsFeatureRequest()
                        .setFilterRect(part.boundingBox())
                        .setNoAttributes()
                    ):
                        x = f.geometry()
                        if not x.isEmpty():
                            others.append(
                                x if x.isGeosValid() else x.makeValid()
                            )
                    if others:
                        part = polygon_only(
                            part.difference(QgsGeometry.unaryUnion(others))
                        )
                if part.isEmpty() or not part.isGeosValid():
                    raise ValueError(
                        text(
                            'Empty or invalid geometry after overlap checking.'
                        )
                    )
                if QgsWkbTypes.hasZ(target.wkbType()) or QgsWkbTypes.hasM(
                    target.wkbType()
                ):
                    raise ValueError(
                        text(
                            'Target layers with Z/M coordinates are '
                            'unsupported.'
                        )
                    )
                if QgsWkbTypes.isMultiType(target.wkbType()):
                    part.convertToMultiType()
                    checked.append(part)
                else:
                    checked.extend(
                        part.asGeometryCollection()
                        if part.isMultipart()
                        else [part]
                    )
            parts = checked
            attr_mode = self.attr_mode.currentIndex()
            attrs = self.previous_attributes(target)
            if not target.isEditable() and not target.startEditing():
                raise ValueError(
                    text('Could not start editing the target layer.')
                )
            target.beginEditCommand('Geo Magic Wand')
            inserted = []
            try:
                for part in parts:
                    f = QgsVectorLayerUtils.createFeature(target, part, attrs)
                    if not target.addFeature(f):
                        raise ValueError(
                            text('The target layer rejected the feature.')
                        )
                    inserted.append(f.id())
            except Exception:
                target.destroyEditCommand()
                raise
            target.endEditCommand()
            self.last_inserted[target.id()] = inserted[-1]
            target.updateExtents()
            target.triggerRepaint()
            self.clear()
            self.dest.setLayer(target)
            self.status.setText(
                text(
                    'Polygon added to the edit session. Save your edits in '
                    'QGIS.'
                )
            )
            # The native form edits a feature already in the edit buffer. Keep
            # its
            # undo command separate from insertion; cancellation never discards
            # geometry.
            if attr_mode != 3 and self.editable_attribute_indices(
                target, copying=False
            ):
                try:
                    for fid in inserted:
                        feature = target.getFeature(fid)
                        if (
                            feature.isValid()
                            and not self.iface.openFeatureForm(
                                target, feature, False, True
                            )
                        ):
                            self.status.setText(
                                text(
                                    'Form cancelled. Polygons remain in the '
                                    'edit session. Use the attribute table or '
                                    'QGIS Undo.'
                                )
                            )
                            break
                except Exception as exc:
                    self.status.setText(
                        text(
                            'Polygons inserted, but the form could not be '
                            'opened: '
                        )
                        + str(exc)
                    )
                    self.iface.messageBar().pushMessage(
                        'Geo Magic Wand',
                        self.status.text(),
                        level=Qgis.MessageLevel.Warning,
                        duration=8,
                    )
            self.iface.messageBar().pushMessage(
                'Geo Magic Wand',
                text('Polygon inserted. Save your edits when ready.'),
                level=Qgis.MessageLevel.Success,
                duration=5,
            )
        except Exception as e:
            self.fail(e)

    def editable_attribute_indices(self, target, copying=True):
        fields = target.fields()
        pks = set(target.dataProvider().pkAttributeIndexes())
        result = []
        for i, field in enumerate(fields):
            origin = fields.fieldOrigin(i)
            if origin not in (FIELD_PROVIDER, FIELD_EDIT):
                continue
            if origin == FIELD_PROVIDER and fields.fieldOriginIndex(i) in pks:
                continue
            if target.editFormConfig().readOnly(i):
                continue
            if copying:
                if field.constraints().constraints() & CONSTRAINT_UNIQUE:
                    continue
                if target.defaultValueDefinition(i).isValid():
                    continue
            result.append(i)
        return result

    def previous_attributes(self, target):
        mode = self.attr_mode.currentIndex()
        if mode not in (1, 2):
            return {}
        if mode == 1:
            ids = target.selectedFeatureIds()
            if len(ids) != 1:
                raise ValueError(
                    text(
                        'To copy attributes, select exactly one feature in '
                        'the target layer or choose another attribute mode.'
                    )
                )
            fid = next(iter(ids))
        else:
            fid = self.last_inserted.get(target.id())
            if fid is None:
                raise ValueError(
                    text(
                        'This session has no previously inserted feature to '
                        'copy. Choose another attribute mode.'
                    )
                )
        f = target.getFeature(fid)
        if not f.isValid():
            raise ValueError(
                text(
                    'Reference feature no longer available. Choose another '
                    'attribute source.'
                )
            )
        return {i: f[i] for i in self.editable_attribute_indices(target)}

    def update_existing(self, target, g, crs):
        layer_id, fid, original, src = self.edit_ref
        if target is None or target.id() != layer_id:
            raise ValueError(text('The target layer changed during editing.'))
        current = target.getFeature(fid)
        if not current.isValid() or bytes(current.geometry().asWkb()) != bytes(
            original.asWkb()
        ):
            raise ValueError(
                text(
                    'The original feature has changed or was removed. Cancel '
                    'and reload it.'
                )
            )
        if crs != src:
            g.transform(transform(crs, src))
        # Preserve pre-existing overlaps; only prevent newly added overlap.
        if self.no_overlap.isChecked() or self.context['no_overlap']:
            others = [
                f.geometry()
                for f in target.getFeatures(
                    QgsFeatureRequest()
                    .setFilterRect(g.boundingBox())
                    .setNoAttributes()
                )
                if f.id() != fid and not f.geometry().isEmpty()
            ]
            if others:
                union = QgsGeometry.unaryUnion(
                    [x if x.isGeosValid() else x.makeValid() for x in others]
                )
                if union.isEmpty():
                    raise ValueError(text('Could not check for overlap.'))
                kept = polygon_only(g.intersection(original))
                added = polygon_only(g.difference(original).difference(union))
                g = (
                    added
                    if kept.isEmpty()
                    else (
                        kept
                        if added.isEmpty()
                        else polygon_only(kept.combine(added))
                    )
                )
        if g.isEmpty() or not g.isGeosValid():
            raise ValueError(text('Invalid edited geometry.'))
        if QgsWkbTypes.isMultiType(target.wkbType()):
            g.convertToMultiType()
        elif g.isMultipart():
            if len(g.asGeometryCollection()) != 1:
                raise ValueError(
                    text(
                        'The single-polygon target cannot accept disconnected '
                        'parts in this edit.'
                    )
                )
            g = g.asGeometryCollection()[0]
        if not target.isEditable() and not target.startEditing():
            raise ValueError(text('Could not start editing.'))
        target.beginEditCommand(text('Geo Magic Wand — edit feature'))
        try:
            if not target.changeGeometry(fid, g):
                raise ValueError(
                    text('The target layer rejected the geometry.')
                )
        except Exception:
            target.destroyEditCommand()
            raise
        target.endEditCommand()
        target.updateExtents()
        target.triggerRepaint()
        self.clear()
        self.status.setText(
            text(
                'Feature updated with original attributes. Save your edits '
                'manually.'
            )
        )

    def require_selection(self):
        if self.live_timer.isActive():
            self.live_timer.stop()
            self.recalculate_last()
        if (
            self.context is None
            or self.history is None
            or self.result is None
            or self.auto_result is not None
        ):
            raise ValueError(
                text('Create a wand preview before using this tool.')
            )
        return self.context

    def morph_action(self, operation):
        try:
            c = self.require_selection()
            self.live_timer.stop()
            self.last_op = None
            m = morphology(
                self.history.current,
                c['valid'],
                operation,
                self.morph_radius.value() / c['res'],
                c.get('links'),
            )
            self.history.apply(m, 'replace')
            self.update_history_buttons()
            self.render_selection()
        except Exception as e:
            self.fail(e)

    def start_remove_island(self):
        try:
            self.require_selection()
            self.start_tool(True)
            self.draw_mode = 'island_pick'
            self.status.setText(
                text('Click the fragment to remove. Esc cancels.')
            )
        except Exception as e:
            self.fail(e)

    def finish_remove_island(self, point):
        try:
            c = self.require_selection()
            self.live_timer.stop()
            rc = self.point_cells([point], c)[0]
            seed = tuple(int(math.floor(x)) for x in rc)
            self.history.apply(
                remove_component(self.history.current, seed, c.get('links')),
                'replace',
            )
            self.last_op = None
            self.draw_mode = False
            self.update_history_buttons()
            self.render_selection()
        except Exception as e:
            self.fail(e)

    def choose_preview_color(self):
        col = QColorDialog.getColor(
            self.preview_color, self.dock, text('Preview colour')
        )
        if col.isValid():
            self.preview_color = col
            self.update_preview_style()

    def update_preview_style(self, *args):
        if self.preview is None:
            return
        col = QColor(self.preview_color)
        col.setAlpha(230)
        self.preview.setColor(col)
        col.setAlpha(round(255 * self.opacity.value() / 100))
        self.preview.setFillColor(col)

    def render_seeds(self, *args):
        if self.seed_band is None:
            return
        self.seed_band.reset(GEOMETRY.PointGeometry)
        if not self.show_seeds.isChecked():
            self.seed_band.hide()
            return
        cc = self.canvas.mapSettings().destinationCrs()
        for i, (p, src) in enumerate(self.seed_log):
            pt = transform(src, cc).transform(p) if src != cc else p
            self.seed_band.addGeometry(
                QgsGeometry.fromPointXY(pt), cc, i == len(self.seed_log) - 1
            )
        if self.seed_log:
            self.seed_band.show()

    def start_manual_contact(self):
        try:
            self.require_selection()
            if self.edit_ref is not None:
                raise ValueError(
                    text(
                        'Manual vector snapping is unavailable while editing '
                        'an existing feature.'
                    )
                )
            if self.result_parts is not None and len(self.result_parts) > 1:
                raise ValueError(
                    text(
                        'The selection contains independent structural faces. '
                        'Confirm them or select one side for manual snapping.'
                    )
                )
            if not self.lines.currentLayer():
                raise ValueError(text('Choose a structural line layer.'))
            self.start_tool(True)
            self.draw_mode = 'manual_contact'
            self.aoi_points = []
            self.aoi_crs = self.canvas.mapSettings().destinationCrs()
            self.status.setText(
                text(
                    'Click two points on the yellow boundary near the same '
                    'fault, then right-click or press Enter. Set a sufficient '
                    'structural tolerance.'
                )
            )
        except Exception as e:
            self.fail(e)

    def finish_manual_contact(self):
        c = self.require_selection()
        if len(self.aoi_points) != 2:
            raise ValueError(
                text('Choose exactly two points on the boundary.')
            )
        if self.canvas.mapSettings().destinationCrs() != self.aoi_crs:
            raise ValueError(text('The map CRS changed. Redraw the geometry.'))
        self.live_timer.stop()
        self.last_op = None
        g, crs = self.result
        grid = c['grid']
        tr = transform(self.aoi_crs, crs) if self.aoi_crs != crs else None
        pts = [tr.transform(p) if tr else p for p in self.aoi_points]
        anchors = [np.array([p.x(), p.y()]) for p in pts]
        lines = geometries(
            self.lines.currentLayer(), grid, self.selected.isChecked()
        )

        def accept(out):
            if crosses(out, lines, c['res']):
                return False
            if (
                c['area'] is not None
                and out.difference(c['area']).area() > 1e-5
            ):
                return False
            if c['existing'] and any(
                out.intersection(x).area() > 1e-5 for x in c['existing']
            ):
                return False
            return True

        out = manual_exact(
            g, lines, anchors, float(self.st.value()), c['res'], accept
        )
        self.vector_undo = (QgsGeometry(g), crs)
        self.draw_mode = False
        self.draw_band.reset(GEOMETRY.LineGeometry)
        self.set_vector_preview(
            out,
            crs,
            text(
                'Segment snapped to structure. Confirm now or use Undo vector '
                'snap to revert. A new raster operation recalculates the '
                'preview.'
            ),
        )

    def set_vector_preview(self, g, crs, message):
        self.result_parts = None
        self.result = (g, crs)
        cc = self.canvas.mapSettings().destinationCrs()
        mg = QgsGeometry(g)
        if cc != crs:
            mg.transform(transform(crs, cc))
        self.preview.reset(GEOMETRY.PolygonGeometry)
        self.preview.setToGeometry(mg, cc)
        self.preview.show()
        self.save.setEnabled(True)
        self.area_live.setText(
            text('Preview area: {0:.3f} km²').format(g.area() / 1e6)
        )
        self.status.setText(message)

    def undo_vector_contact(self):
        if self.vector_undo is None:
            self.status.setText(text('No manual vector snap to undo.'))
            return
        g, crs = self.vector_undo
        self.vector_undo = None
        self.set_vector_preview(g, crs, text('Manual snap undone.'))

    def progress_dialog(self, title):
        dlg = QProgressDialog(title, text('Cancel'), 0, 100, self.dock)
        dlg.setWindowModality(Qt.WindowModality.ApplicationModal)
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        dlg.setValue(0)
        dlg.show()

        def update(f):
            dlg.setValue(max(0, min(100, int(100 * f))))
            QApplication.processEvents()
            if dlg.wasCanceled():
                raise ValueError(
                    text('Operation cancelled. No layer created.')
                )

        return dlg, update

    def start_contact_route(self):
        if self.auto_result is not None:
            self.status.setText(
                text('Confirm or cancel AutoMap before tracing contacts.')
            )
            return
        self.live_timer.stop()
        self.start_tool(True)
        self.draw_mode = 'contact_route'
        self.aoi_points = []
        self.aoi_crs = self.canvas.mapSettings().destinationCrs()
        self.status.setText(
            text(
                'Click contact anchors. Right-click or press Enter to '
                'calculate. Add intermediate points to guide the trace.'
            )
        )

    def finish_contact_route(self):
        if self.canvas.mapSettings().destinationCrs() != self.aoi_crs:
            raise ValueError(text('The map CRS changed. Redraw the geometry.'))
        closed = self.contact_closed.isChecked()
        anchors = list(self.aoi_points)
        if len(anchors) < (3 if closed else 2):
            raise ValueError(text('Too few anchors.'))
        if closed:
            anchors.append(anchors[0])
        dlg, update = self.progress_dialog(text('Tracing contacts…'))
        try:
            # Use current AOI or a padded extent around anchors, independent of
            # viewport.
            inputs = self.base_inputs + [
                (layer_selector, w, b)
                for layer_selector, w, b, h in self.extra
            ]
            ref = next(
                (
                    layer_selector.currentLayer()
                    for layer_selector, w, b in inputs
                    if layer_selector.currentLayer() and w.value() > 0
                ),
                None,
            )
            if ref is None:
                raise ValueError(text('Select an active raster.'))
            crs = work_crs(self.canvas, ref)
            tr = transform(self.aoi_crs, crs) if self.aoi_crs != crs else None
            ps = [tr.transform(p) if tr else p for p in anchors]
            xs = [p.x() for p in ps]
            ys = [p.y() for p in ps]
            pad = self.contact_width.value()
            ex = QgsRectangle(
                min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad
            )
            c = self.prepare(ex)
            grid = c['grid']
            crs = grid[-1]
            res = c['res']
            update(0.10)
            valid = (
                ~c['area_block']
                & ~c['existing_block']
                & ~rasterize(self.manual_geoms(crs), grid)
            )
            for a in c['arrays']:
                valid &= np.isfinite(a)
            bs, ws, _ = features(
                c['arrays'], c['raw_weights'], c['norm'], valid
            )
            struct = rasterize(c['lines'], grid) if c['lines'] else None
            cost = contact_cost(
                bs, ws, valid, c['slope'], self.sw.value() / 100, struct
            )
            update(0.22)
            rc = [
                (
                    int(math.floor((grid[3] - p.y()) / res)),
                    int(math.floor((p.x() - grid[0]) / res)),
                )
                for p in ps
            ]
            path = []
            count = len(rc) - 1
            for i in range(count):
                section = route(
                    cost,
                    rc[i],
                    rc[i + 1],
                    pad / res,
                    lambda f, i=i: update(0.22 + 0.74 * (i + f) / count),
                )
                path.extend(section if i == 0 else section[1:])
            xy = [
                QgsPointXY(
                    grid[0] + (col + 0.5) * res, grid[3] - (row + 0.5) * res
                )
                for row, col in path
            ]
            if closed:
                if xy[0] != xy[-1]:
                    xy.append(xy[0])
                g = QgsGeometry.fromPolygonXY([xy])
                kind = 'Polygon'
                if c['area'] is not None and not g.isEmpty():
                    g = polygon_only(g.intersection(c['area']))
            else:
                g = QgsGeometry.fromPolylineXY(xy)
                kind = 'LineString'
            if g.isEmpty() or not g.isGeosValid():
                raise ValueError(
                    text(
                        'Invalid or self-intersecting trace. Redraw the '
                        'anchors.'
                    )
                )
            if g.isMultipart():
                kind = 'Multi' + kind
            layer = QgsVectorLayer(
                kind, text('Geo Magic Wand — guided contact'), 'memory'
            )
            layer.setCrs(crs)
            f = QgsFeature()
            f.setGeometry(g)
            if not layer.dataProvider().addFeatures([f])[0]:
                raise ValueError(text('Could not create the contact layer.'))
            update(1)
            layer.updateExtents()
            QgsProject.instance().addMapLayer(layer)
            self.draw_mode = False
            self.draw_band.reset(GEOMETRY.LineGeometry)
            self.status.setText(
                text(
                    'Guided contact created in a temporary layer. Export to '
                    'GeoPackage. The trace uses the working resolution and '
                    'preserves the previous selection.'
                )
            )
        finally:
            dlg.close()

    def write_tif(self, path, array, grid, byte=False):
        # Create a temporary file first; avoid damaging a pre-existing target
        # on failure.
        import tempfile

        folder = os.path.dirname(os.path.abspath(path))
        fd, temp = tempfile.mkstemp(suffix='.tif', dir=folder)
        os.close(fd)
        os.unlink(temp)
        try:
            x0, y0, x1, y1, nx, ny, crs = grid
            ds = gdal.GetDriverByName('GTiff').Create(
                temp,
                nx,
                ny,
                1,
                gdal.GDT_Byte if byte else gdal.GDT_Float32,
                options=['COMPRESS=LZW', 'TILED=YES'],
            )
            if ds is None:
                raise ValueError(text('Could not create the GeoTIFF.'))
            ds.SetGeoTransform((x0, (x1 - x0) / nx, 0, y1, 0, -(y1 - y0) / ny))
            ds.SetProjection(crs.toWkt())
            b = ds.GetRasterBand(1)
            b.SetNoDataValue(255 if byte else -9999)
            if (
                b.WriteArray(
                    np.where(
                        np.isfinite(array), array, 255 if byte else -9999
                    ).astype(np.uint8 if byte else np.float32)
                )
                != 0
            ):
                raise ValueError(text('Could not write the raster.'))
            b.FlushCache()
            b = None
            ds.FlushCache()
            ds = None
            os.replace(temp, path)
        finally:
            if os.path.exists(temp):
                os.unlink(temp)

    def find_similar(self):
        try:
            c = self.require_selection()
            if self.context_dirty:
                raise ValueError(
                    text(
                        'Inputs changed. Start a new reference selection '
                        'using the desired area.'
                    )
                )
            if c['area'] is None:
                raise ValueError(
                    text(
                        'Define a polygonal work area and recreate the '
                        'reference selection.'
                    )
                )
            g, crs = self.result
            grid = c['grid']
            ref = rasterize([g], grid, False)
            valid = c['valid'] & ~rasterize(self.manual_geoms(crs), grid)
            path, _ = QFileDialog.getSaveFileName(
                self.dock,
                text('Save similarity raster (Cancel for polygons only)'),
                '',
                'GeoTIFF (*.tif)',
            )
            if path and not path.lower().endswith('.tif'):
                path += '.tif'
            dlg, update = self.progress_dialog(
                text('Searching for similar signatures…')
            )
            try:
                score = similarity(
                    c['bands'],
                    c['weights'],
                    valid,
                    ref,
                    lambda f: update(0.65 * f),
                )
                update(0.68)
                eligible = (score >= self.sim_threshold.value()) & ~ref
                # Polygonization with connected components removes small
                # targets without changing scores.
                from scipy import ndimage as ndi
                from .engine import CROSS

                labels, n = ndi.label(eligible, structure=CROSS)
                counts = np.bincount(labels.ravel())
                keep = counts >= max(
                    1, math.ceil(self.sim_min.value() * 10000 / c['res'] ** 2)
                )
                keep[0] = False
                labels = np.where(keep[labels], labels, 0).astype(np.int32)
                update(0.78)
                layer = QgsVectorLayer(
                    'MultiPolygon',
                    text('Geo Magic Wand — similar bodies'),
                    'memory',
                )
                layer.setCrs(crs)
                prov = layer.dataProvider()
                prov.addAttributes(
                    [
                        QgsField('target_id', FIELD_INT),
                        QgsField('area_ha', FIELD_DOUBLE),
                        QgsField('sim_mean', FIELD_DOUBLE),
                    ]
                )
                layer.updateFields()
                sums = np.bincount(
                    labels.ravel(),
                    weights=np.where(labels > 0, score, 0).ravel(),
                )
                nums = np.bincount(labels.ravel())
                fs = []
                for i, (k, geom) in enumerate(polygonize_labels(labels, grid)):
                    geom = polygon_only(geom.intersection(c['area']))
                    if geom.isEmpty():
                        continue
                    geom.convertToMultiType()
                    f = QgsFeature(layer.fields())
                    f.setGeometry(geom)
                    f.setAttributes(
                        [int(k), geom.area() / 10000, float(sums[k] / nums[k])]
                    )
                    fs.append(f)
                    if i % 100 == 0:
                        update(
                            0.78 + 0.17 * min(1, i / max(1, int(keep.sum())))
                        )
                if fs and not prov.addFeatures(fs)[0]:
                    raise ValueError(text('Could not create target features.'))
                update(1)
                if path:
                    self.write_tif(path, score, grid)
                    r = QgsRasterLayer(
                        path, text('Geo Magic Wand — similarity')
                    )
                    QgsProject.instance().addMapLayer(r)
                if fs:
                    layer.updateExtents()
                    QgsProject.instance().addMapLayer(layer)
                self.status.setText(
                    text(
                        '{0} similar targets outside the reference area. '
                        'Similarity is an index and does not estimate '
                        'lithological probability.'
                    ).format(len(fs))
                    + (text(' Raster saved.') if path else '')
                )
            finally:
                dlg.close()
        except Exception as e:
            self.fail(e)

    def export_mask(self):
        try:
            c = self.require_selection()
            path, _ = QFileDialog.getSaveFileName(
                self.dock, text('Save preview mask'), '', 'GeoTIFF (*.tif)'
            )
            if not path:
                return
            if not path.lower().endswith('.tif'):
                path += '.tif'
            g, crs = self.result
            a = rasterize([g], c['grid'], False).astype(np.float32)
            a[c['area_block']] = np.nan
            self.write_tif(path, a, c['grid'], True)
            self.status.setText(
                text(
                    'Mask exported on the current grid. 1 = selection, 0 = '
                    'outside selection, 255 = outside work area.'
                )
            )
        except Exception as e:
            self.fail(e)

    def export_stats(self):
        try:
            c = self.require_selection()
            path, _ = QFileDialog.getSaveFileName(
                self.dock, text('Save statistics'), '', 'CSV (*.csv)'
            )
            if not path:
                return
            if not path.lower().endswith('.csv'):
                path += '.csv'
            g, crs = self.result
            rows = stats_rows(
                c['arrays'], c['input_names'], rasterize([g], c['grid'], False)
            )
            with open(path, 'w', encoding='utf-8-sig', newline='') as f:
                w = csv.writer(f, delimiter=';')
                w.writerow(
                    [
                        text('Raster'),
                        text('Valid cells'),
                        text('Minimum'),
                        'P10',
                        text('Median'),
                        text('Mean'),
                        'P90',
                        text('Maximum'),
                        text('Area (km²)'),
                        text('Perimeter (km)'),
                        text('Cell size (m)'),
                        text('CRS'),
                    ]
                )
                w.writerows(
                    [
                        list(r)
                        + [
                            g.area() / 1e6,
                            g.length() / 1000,
                            c['res'],
                            crs.authid(),
                        ]
                        for r in rows
                    ]
                )
            self.status.setText(
                text(
                    'Statistics exported to CSV using raw values resampled to '
                    'the working grid.'
                )
            )
        except Exception as e:
            self.fail(e)
