def classFactory(iface):
    from .plugin import GeoMagicWand
    return GeoMagicWand(iface)
