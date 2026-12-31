"""Build a source-only Python zip application without data or model weights."""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipapp import create_archive
from shutil import copyfile


def build(output: Path) -> None:
    root = Path(__file__).resolve().parent
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as folder:
        stage = Path(folder)
        (stage / "perception").mkdir()
        copyfile(root / "scene.py", stage / "__main__.py")
        copyfile(root / "main.py", stage / "main.py")
        for source in (root / "perception").glob("*.py"):
            copyfile(source, stage / "perception" / source.name)
        create_archive(stage, target=output, compressed=True)


if __name__ == "__main__":
    build(Path("outputs/scene.pyz"))
