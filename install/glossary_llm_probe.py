#!/usr/bin/env python3
"""
How does your local model judge the glossary replacements? Sends a few known good and bad cases to llama-server with
the same question the service asks and prints the answers.

    python3 install/glossary_llm_probe.py http://127.0.0.1:8081

"good" must be answered True, "bad" False. If the model says False to the good ones it is too strict for this check
(then lower YTCMS_GLOSSARY_LLM_SURE so that fewer replacements are put to it, or switch the check off).
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from utils.glossary_ut import llm_check_factory

CASES = [
    ("good", "Царь ассирбанипала собрал библиотеку.", "Царь Ашшурбанипала собрал библиотеку.", "Ашшурбанипал"),
    ("good", "Раскопки в гобекли тепе показали, что храм древнее.", "Раскопки в Гёбекли-Тепе показали, что храм древнее.", "Гёбекли-Тепе"),
    ("good", "Нашли астро лябию в раскопе.", "Нашли астролябию в раскопе.", "астролябия"),
    ("good", "Платон описывает атлантиду как остров.", "Платон описывает Атлантиду как остров.", "Атлантида"),
    ("bad", "Мы купили хлеб на рынке в субботу.", "Мы купили хлеб на хронометре в субботу.", "хронометр"),
    ("bad", "Он долго смотрел на карту мира.", "Он долго смотрел на Кеплер мира.", "Кеплер"),
    ("bad", "Вечером пошёл дождь, и мы остались дома.", "Вечером пошёл Ломоносов, и мы остались дома.", "Ломоносов"),
]


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    chk = llm_check_factory(argv[0], timeout=60, first_timeout=180)
    ok = 0
    for kind, before, after, term in CASES:
        t0 = time.time()
        a = chk(before, after, term)
        want = kind == "good"
        verdict = "ok " if a is want else "BAD"
        ok += a is want
        print(f"{verdict} expected={want!s:5} answer={a!s:5} {time.time() - t0:4.1f}s  {term}")
    print(f"{ok}/{len(CASES)} as expected")
    return 0 if ok == len(CASES) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
