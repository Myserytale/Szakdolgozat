import pyedflib
from initial_edf_parsing.core.reading_working import DATA_DIR


def main() -> None:
    """Inspects all EDF files and lists their channels & sampling rates."""
    for path in sorted(DATA_DIR.glob("*.edf")):
        print(f"\n{path.name}")
        with pyedflib.EdfReader(str(path)) as edf:
            for i, label in enumerate(edf.getSignalLabels()):
                print(f"{label:15} {edf.getSampleFrequency(i):.1f} Hz")


if __name__ == "__main__":
    main()
