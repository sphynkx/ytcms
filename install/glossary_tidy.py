#!/usr/bin/env python3
"""
Sorts the term files of the glossary alphabetically and removes duplicates (the same term in any letter case).

    python3 install/glossary_tidy.py ytglossary/*.txt          # rewrites the files
    python3 install/glossary_tidy.py --check ytglossary/*.txt  # only reports, changes nothing

Comment lines ("# ...") and the empty lines stay at the top of the file in their order; a note after a term
("Афина  # богиня") travels with its line. Of duplicates the first line is kept. The service itself never writes
into the glossary; run this by hand (or as a git pre-commit hook) when you have added words.
"""
import re
import sys


def key(line: str) -> str:
    term = re.split(r"\s#", line.strip(), maxsplit=1)[0].rstrip("!").strip()
    return term.lower().replace("ё", "е")


def tidy(text: str):
    head, terms, seen, dups = [], [], set(), []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            head.append(line.rstrip())
            continue
        k = key(s)
        if k in seen:
            dups.append(s)
            continue
        seen.add(k)
        terms.append(s)
    terms.sort(key=key)
    while head and not head[-1]:
        head.pop()
    out = head + ([""] if head and terms else []) + terms
    return "\n".join(out) + "\n", dups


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
