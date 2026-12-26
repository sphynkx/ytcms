#!/usr/bin/env python3
"""
Sorts the term files of the glossary alphabetically and removes duplicates (the same term in any letter case).

    python3 install/glossary_tidy.py ytglossary/*.txt          # rewrites the files
    python3 install/glossary_tidy.py --check ytglossary/*.txt  # only reports, changes nothing

Comment lines ("# ...") and the empty lines stay at the top of the file in their order; a note after a term
("Афина  # богиня") travels with its line. Of duplicates the first line is kept. The service sorts the files by itself
(YTCMS_GLOSSARY_AUTOSORT, on by default); this script does the same by hand, e.g. in a git pre-commit hook.
"""
import os
import sys


sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from utils.glossary_ut import tidy_text as tidy      # the same code as the service uses


def main(argv) -> int:
    check = "--check" in argv
    files = [a for a in argv if not a.startswith("--")]
    if not files:
        print(__doc__)
        return 2
    changed = 0
    for fn in files:
        with open(fn, "r", encoding="utf-8-sig") as f:
            old = f.read()
        new, dups = tidy(old)
        if dups:
            print(f"{fn}: duplicates removed: {', '.join(dups)}")
        if new != old:
            changed += 1
            print(f"{fn}: {'would be changed' if check else 'sorted'}")
            if not check:
                with open(fn, "w", encoding="utf-8") as f:
                    f.write(new)
    return 1 if (check and changed) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
