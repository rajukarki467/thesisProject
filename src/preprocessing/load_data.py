from pathlib import Path
import wfdb


def get_record_names(raw_dir):

    raw_dir = Path(raw_dir)

    return sorted(
        file.stem
        for file in raw_dir.glob("*.hea")
    )


def load_record(raw_dir, record_name):

    record_path = Path(raw_dir) / record_name

    return wfdb.rdrecord(str(record_path))