"""Build an installable plugin ZIP from the versioned runtime files."""
from configparser import ConfigParser
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


def build():
    root = Path(__file__).resolve().parents[1]
    package = root / "geo_magic_wand"
    metadata = ConfigParser(interpolation=None)
    metadata.read(package / "metadata.txt", encoding="utf-8")
    out = root / "dist" / ("geo_magic_wand-" + metadata["general"]["version"] + ".zip")
    out.parent.mkdir(exist_ok=True)
    files = sorted(p for p in package.rglob("*") if p.is_file() and
                   p.suffix in {".py", ".txt", ".qm", ".ts", ".svg", ".md", ".json"})
    with ZipFile(out, "w", ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(root))
    with ZipFile(out) as archive:
        assert archive.testzip() is None
        for path in files:
            assert archive.read(path.relative_to(root).as_posix()) == path.read_bytes()
    print(out)


if __name__ == "__main__":
    build()
