"""
Plugin-scoped messages, using the QGIS interface language and Qt Linguist.
"""

from pathlib import Path

_translate = None


def install(locale=None):
    from qgis.PyQt.QtCore import QCoreApplication, QSettings, QTranslator
    from qgis.core import QgsApplication

    global _translate
    if locale is None:
        settings = QSettings()
        locale = (
            settings.value("locale/userLocale", "", type=str)
            if settings.value("locale/overrideFlag", False, type=bool)
            else ""
        )
        locale = locale or QgsApplication.locale()
    language = str(locale).replace("-", "_").lower().split("_")[0]
    catalog = "pt_BR" if language == "pt" else "en"
    translator = QTranslator()
    path = Path(__file__).with_name("i18n") / (catalog + ".qm")
    if not translator.load(str(path)):
        raise RuntimeError(
            "Missing Geo Magic Wand translation catalog: " + catalog
        )
    QCoreApplication.installTranslator(translator)
    _translate = QCoreApplication.translate
    return translator


def remove(translator):
    from qgis.PyQt.QtCore import QCoreApplication

    QCoreApplication.removeTranslator(translator)


def text(source):
    return _translate("GeoMagicWand", source) if _translate else source
