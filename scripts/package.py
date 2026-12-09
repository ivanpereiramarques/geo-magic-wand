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
                   p.suffix in {".py", ".txt", ".qm", ".ts", ".png", ".md", ".json"})
    entries = {p.relative_to(root).as_posix(): p for p in files}
    for name in ("README.md", "LICENSE", "CITATION.cff", "THIRD_PARTY.md"):
        entries[package.name + "/" + name] = root / name
    with ZipFile(out, "w", ZIP_DEFLATED) as archive:
        for name, path in entries.items():
            archive.write(path, name)
    with ZipFile(out) as archive:
        assert archive.testzip() is None
        for name, path in entries.items():
            assert archive.read(name) == path.read_bytes()
    print(out)


if __name__ == "__main__":
    build()
