"""Enum compatibility for QGIS 3 (Qt5) and QGIS 4 (Qt6)."""
from qgis.core import Qgis, QgsWkbTypes, QgsMapLayerProxyModel, QgsUnitTypes, QgsFields, QgsFieldConstraints
from qgis.analysis import QgsGeometrySnapper
from qgis.PyQt.QtCore import QT_VERSION_STR, QMetaType

# The enums moved from individual classes into Qgis across the 3.x series.
GEOMETRY = getattr(Qgis, 'GeometryType', QgsWkbTypes)
WKB = getattr(Qgis, 'WkbType', QgsWkbTypes)
LAYER_FILTER = getattr(Qgis, 'LayerFilter', QgsMapLayerProxyModel)
DISTANCE_METERS = Qgis.DistanceUnit.Meters if hasattr(Qgis, 'DistanceUnit') else QgsUnitTypes.DistanceMeters
FIELD_PROVIDER = Qgis.FieldOrigin.Provider if hasattr(Qgis, 'FieldOrigin') else QgsFields.OriginProvider
FIELD_EDIT = Qgis.FieldOrigin.Edit if hasattr(Qgis, 'FieldOrigin') else QgsFields.OriginEdit
CONSTRAINT_UNIQUE = QgsFieldConstraints.Constraint.ConstraintUnique if hasattr(QgsFieldConstraints, 'Constraint') else QgsFieldConstraints.ConstraintUnique
SNAP_CLOSEST = QgsGeometrySnapper.SnapMode.PreferClosest if hasattr(QgsGeometrySnapper, 'SnapMode') else QgsGeometrySnapper.PreferClosest
if QT_VERSION_STR.startswith('6'):
    FIELD_INT = QMetaType.Type.Int
    FIELD_DOUBLE = QMetaType.Type.Double
else:
    from qgis.PyQt.QtCore import QVariant
    FIELD_INT = QVariant.Int
    FIELD_DOUBLE = QVariant.Double
