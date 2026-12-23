"""Initialize a dedicated mock snapshot once, publishing only complete runs."""

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from . import runner, storage


def seed(destination):
    path = Path(destination)
    if path.exists():
        return
    with TemporaryDirectory(dir=path.parent) as directory:
        temp = Path(directory) / "snapshot"
        with storage.database(temp, write=True) as db:
            runner.start(db, "demo", runner.Config(max_calls=368), mode="all", rounds=2)
        os.link(temp, path)


if __name__ == "__main__":
    seed(sys.argv[1])
