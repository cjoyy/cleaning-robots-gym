"""Create a source-only review archive from the current working files."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def export_review(root: Path, output: Path) -> None:
    files = [
        root / "README.md",
        root / "LICENSE",
        root / "pyproject.toml",
        root / "docs/benchmark-appendix.md",
        root / "docs/configuration.md",
        root / "docs/media/cleaning-robots-v0.png",
        root / "examples/custom_layout.py",
        root / "scripts/tools/check_installation.py",
        root / "scripts/tools/check_distribution.py",
        root / "scripts/tools/record_video.py",
    ]
    files += [
        path
        for path in (root / "cleaning_robots_gym").rglob("*")
        if path.is_file()
        and path.suffix in {".py", ".md"}
        and not any(part.startswith(".") for part in path.relative_to(root).parts)
    ]
    for path in files:
        if not path.is_file() or not path.resolve().is_relative_to(root):
            raise ValueError(f"Expected a project file: {path.relative_to(root)}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, mode="x", compression=ZIP_DEFLATED) as archive:
        for path in sorted(files):
            archive.write(path, Path("environment-review") / path.relative_to(root))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Path to a new ZIP file")
    args = parser.parse_args()
    export_review(Path(__file__).resolve().parents[2], args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
