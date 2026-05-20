from pathlib import Path

import csv


class CSVLogger:

    def __init__(
        self,
        filepath,
    ):

        self.filepath = Path(filepath)

        self.filepath.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.initialized = (
            self.filepath.exists()
        )

    def log(
        self,
        row,
    ):

        with open(
            self.filepath,
            "a",
            newline="",
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=row.keys(),
            )

            if not self.initialized:

                writer.writeheader()

                self.initialized = True

            writer.writerow(row)