"""Small helpers the two ZIP checks share."""
from collections import Counter
from pathlib import Path


class CheckReport:
    """Prints each check as a count with a few examples, and remembers which ones failed."""

    def __init__(self, examples):
        self.examples = examples
        self.errors = []
        self.warnings = []

    def check(self, message, problems, warning=False):
        print(f"  {message}: {len(problems)}")
        if problems:
            (self.warnings if warning else self.errors).append(message)
            print(f"    Examples (up to {self.examples}):", "; ".join(map(str, problems[:self.examples])))

    def warn(self, message):
        self.warnings.append(message)

    def finish(self, *notes):
        """Print the totals and the notes, and stop with an error if a check failed."""
        print(f"Result: {len(self.errors)} failed checks; {len(self.warnings)} checks with warnings.")
        for note in notes:
            print(note)
        if self.errors:
            raise SystemExit(1)


def zip_files(archive):
    """Every file in the ZIP, without folders and without macOS's hidden extra files."""
    return [name for name in archive.namelist()
            if not name.endswith("/") and "__MACOSX" not in name and not Path(name).name.startswith(".")]


def repeated(items):
    return [item for item, count in Counter(items).items() if count > 1]
