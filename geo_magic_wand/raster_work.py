"""Preparação raster. Cada execução abre seus próprios datasets GDAL."""

from .i18n import text
from contextlib import contextmanager
from time import perf_counter

import numpy as np
from osgeo import gdal

from .engine import features, filter_arrays


@contextmanager
def measure(records, stage):
    start = perf_counter()
    try:
        yield
    finally:
        records.append(
            text('{0} = {1:.3f} s').format(stage, perf_counter() - start)
        )


class PreparationCanceled(Exception):
    pass


def prepare_rasters(
    sources,
    slope,
    grid,
    weights,
    norm,
    allowed,
    kind,
    radius,
    records,
    progress=lambda value: None,
    canceled=lambda: False,
):
    def check():
        if canceled():
            raise PreparationCanceled()

    datasets = {}
    aligned = {}
    channels = sources + ([slope] if slope else [])
    total_steps = len(channels) + 2
    bounds, width, height, dst_wkt = grid

    def read(source, index):
        uri, name, src_wkt, band = source
        key = (uri, src_wkt, band)
        if key in aligned:
            return aligned[key]
        label = text('{0} band {1}').format(name, band)
        if uri not in datasets:
            with measure(records, text('{0} open').format(name)):
                datasets[uri] = gdal.Open(uri, gdal.GA_ReadOnly)
            if datasets[uri] is None:
                raise ValueError(
                    text('Could not open ') + name + text(' via GDAL.')
                )
        ds = datasets[uri]
        if not 1 <= band <= ds.RasterCount:
            raise ValueError(text('Band does not exist: ') + label)
        if ds.RasterCount > 1:
            with measure(records, label + text(' VRT band selection')):
                ds = gdal.Translate('', ds, format='VRT', bandList=[band])
            if ds is None:
                raise ValueError(text('Could not select ') + label)

        def warp_progress(fraction, message, data):
            progress(100 * (index + fraction) / total_steps)
            return int(not canceled())

        with measure(
            records, label + text(' source read and bilinear resampling')
        ):
            out = gdal.Warp(
                '',
                ds,
                format='MEM',
                outputBounds=bounds,
                width=width,
                height=height,
                srcSRS=src_wkt,
                dstSRS=dst_wkt,
                outputType=gdal.GDT_Float32,
                dstNodata=float('nan'),
                resampleAlg='bilinear',
                callback=warp_progress,
            )
        check()
        if out is None:
            raise ValueError(text('Could not align ') + label)
        with measure(records, label + text(' read into NumPy')):
            array = out.GetRasterBand(1).ReadAsArray()
            array[~np.isfinite(array)] = np.nan
        aligned[key] = array
        return array

    arrays = []
    for index, source in enumerate(channels):
        check()
        arrays.append(read(source, index))
        progress(100 * (index + 1) / total_steps)
    datasets.clear()
    slope_array = arrays.pop() if slope else None
    check()
    with measure(records, text('Common mask and filter')):
        common = allowed.copy()
        for array in arrays:
            common &= np.isfinite(array)
        filtered = filter_arrays(arrays, common, kind, radius)
    progress(100 * (total_steps - 1) / total_steps)
    check()
    with measure(records, text('Multiband normalization')):
        bands, ws, base_valid = features(filtered, weights, norm, allowed)
    check()
    progress(100)
    return dict(
        arrays=arrays,
        filtered=filtered,
        bands=bands,
        weights=ws,
        base_valid=base_valid,
        slope=slope_array,
    )
