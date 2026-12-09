# Runtime dependencies and licenses

Geo Magic Wand 0.7.1 is distributed under GPL-3.0-only. Its ZIP contains the plugin source, translation catalogs, documentation and project metadata. Python, QGIS, Qt and the scientific libraries are supplied by the user's QGIS installation. The plugin uses the following public APIs.

| Component | Use in Geo Magic Wand | Upstream license and compatibility with GPLv3 |
| --- | --- | --- |
| QGIS / PyQGIS | Map layers, geometry, editing, tasks and interface | QGIS core carries a GPL-2.0-or-later grant, allowing use under GPLv3. [Core source notice](https://github.com/qgis/QGIS/blob/master/src/core/qgsapplication.cpp) |
| Qt Core, GUI and Widgets | Native controls, events and translations | The open-source Qt base modules support LGPL/GPL use. GPLv3 is compatible with their open-source LGPLv3 or GPLv3 terms. [Qt licensing](https://www.qt.io/development/open-source-lgpl-obligations) |
| PyQt5 / PyQt6 | Python access to Qt through qgis.PyQt | Riverbank offers GPLv3 and commercial licensing. The GPLv3 option is compatible with the plugin. [Riverbank](https://riverbankcomputing.com/software) |
| NumPy | Raster arrays, masks and numerical statistics | BSD-3-Clause, a permissive GPL-compatible license. [NumPy license](https://numpy.org/doc/stable/license.html) |
| SciPy | Image filters, connected components and sparse graph algorithms | Modified BSD (BSD-3-Clause), compatible with GPLv3. [SciPy license](https://github.com/scipy/scipy/blob/main/LICENSE.txt) |
| GDAL / OGR / OSR | Raster alignment, polygonization, vector I/O and coordinate reference systems | Primarily MIT, with BSD and other notices for individual files. The MIT/BSD terms are GPL-compatible. Optional drivers and linked libraries have their own terms. [GDAL license](https://gdal.org/en/stable/license.html) |
| Python 3 | Interpreter and standard library | PSF License Version 2 and applicable component notices. Modern Python releases are GPL-compatible. [Python license](https://docs.python.org/3/license.html) |

The compatibility review covers the plugin as packaged. Redistributing a complete QGIS environment or additional GDAL drivers requires consideration of the exact binaries, optional components and their upstream notices. Standard interface icons are requested from the running Qt style. Qt Linguist tools are used to compile the plugin's translation data at build time.
