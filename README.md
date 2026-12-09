# Geo Magic Wand

[![DOI](https://zenodo.org/badge/github/1489288674.svg)](https://doi.org/10.5281/zenodo.24991643)

Geo Magic Wand helps geologists delineate map units from geophysical and topographic raster data in QGIS. Click a seed cell to grow a connected region by similarity, relative response, compositional proportions, or high or low anomaly. Use fault traces and mapped contacts as barriers, inspect the preview, then insert the polygon into a QGIS edit session.

**Version 0.7.1 updates error handling during structural junction smoothing.** The plugin follows the QGIS interface language, with Brazilian Portuguese and English available. Other interface languages use English.

## Demonstration

Interactive geological mapping using geophysical raster data, including polygon generation and integration with native QGIS attribute forms.
https://github.com/user-attachments/assets/f887bfc0-8e74-4e83-b4da-734922ee2a18

## Install and map a unit

1. In the QGIS plugin manager, open **Install from ZIP** and select the versioned Geo Magic Wand archive. The QGIS Python environment must provide NumPy, SciPy and GDAL/OGR.
2. Open **Geo Magic Wand** from the Plugins menu. Use a projected CRS in metres. Add the input rasters, choose the band for each row and assign relative weights. For a ternary raster, add the same layer three times and select a different band in each row. Clear a row's checkbox to disable it while retaining its weight.
3. Choose the selection mode, tolerance and smoothing. Under **Work area and output**, choose a polygon target if you want to edit an existing layer. Under **Contact constraints**, optionally select a structural line layer or an auxiliary raster.
4. Activate **Select** and click the map. Shift-click adds to the selection and Ctrl-click subtracts. Ctrl+Z undoes a change. Use **Statistics** to inspect raw resampled values in the preview.
5. Press Enter to confirm or Esc to cancel. Confirmation adds the feature to the edit session. Use the native QGIS save-edits action to write changes to the target layer.

The first click and grid expansion can start a background raster task. Its progress dialog offers cancellation. Subsequent clicks can reuse the prepared grid. For a slow selection, open the QGIS message log and inspect **Geo Magic Wand · performance** for timings by band, region-growing time and preview rendering time.

## Compatibility and development

The Windows regression suite has been run with QGIS 3.44.2 / Qt 5 and QGIS 4.2.1 / Qt 6. It exercises the compact dock at 1366 × 768, ternary raster preparation, grid reuse, cancellation and compiled translation catalogs. The metadata retains the historical 3.28 installation minimum. Versions outside the tested pair require field validation.

Run `python -m unittest discover -s tests -v` with the QGIS Python interpreter. In a headless session set `QT_QPA_PLATFORM=offscreen`. Edit the English and Brazilian Portuguese Qt Linguist catalogs under `geo_magic_wand/i18n`, then run `lrelease geo_magic_wand/i18n/en.ts geo_magic_wand/i18n/pt_BR.ts`. Build and check the installable ZIP with `python scripts/package.py`.

## Author and citation

Ivan Pereira Marques · Independent development · ivanpereiramarques@gmail.com · [ORCID](https://orcid.org/0000-0001-7817-3831)

Copyright © 2026 Ivan Pereira Marques. Geo Magic Wand is licensed under the GNU General Public License, version 3 only (SPDX `GPL-3.0-only`). Use the citation file for software attribution. [License](LICENSE) · [Citation](CITATION.cff) · [Dependency notices](THIRD_PARTY.md)
