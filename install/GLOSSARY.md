# Glossary of terms (post-correction of captions)

Whisper often replaces rare words (names of historical persons, ancient devices, archaeological terms) by similar
sounding common words. The glossary lets ytcms put the right term back. It is a **text-only post-processing**:
no audio, no network (except the optional model check), milliseconds for thousands of terms. It works in two ways:

* the button **Correct terms** in the WebVTT editor (a job `diarize_mode=glossary`; the text before the run is kept as
  `<name>.preglos.vtt`, the report is `<name>.glossary.json`);
* the checkbox **Correct terms** in the generation form: the same correction as the last step of the generation
  (before the speaker colours; a problem in it never loses the recognition result).

Translations are made from the corrected text, so correct the terms FIRST and translate afterwards. Translations that
exist already keep the old words (the glossary is Russian): translate them again.

## 1. Where the files live

The glossary is a **separate git repository** that is cloned into the service directory; the main ytcms repository keeps
only the empty directory `ytglossary/` (`.gitempty`) and ignores everything else in it. So the texts are stored in git
and are not lost with a server, and every ytcms server just clones them:

    cd /opt/ytcms                                    # the service directory
    git clone <url of your glossary repository> ytglossary
    # later, on every server: cd ytglossary && git pull       (the service re-reads the files by itself)

Without the clone the directory is empty: a "Correct terms" job is refused ("the glossary of this server is empty"),
the checkbox in the generation form is ignored. Another place: `YTCMS_GLOSSARY_DIR`.

The service **never commits or pushes**: it reads the files and keeps them sorted (see below). Commit the glossary yourself.

## 2. File format

`ytglossary/<topic>.txt`, UTF-8, one term per line. A file = a topic (`archeology.txt`, `astronomy.txt`, ...).

    # a comment
    Ашшурбанипал
    клинописная табличка          <- several words (a space or a hyphen between them)
    Гёбекли-Тепе!                 <- "!" at the end: does not decline, written exactly like this
    Антикитерский механизм

* A note after ` #` is ignored: `Афина  # богиня`. Do not put notes in parentheses: they would become part of the term.
* Letter case: write names with a capital letter and common words in lowercase. A replaced word is written the way the
  term is written (a name gets its capital even if it was heard in lowercase); a common word is capitalized only at the
  beginning of a sentence. Words that are already right are not touched, also when their case is wrong.
* Homonyms with one stem (`Афина`, `Афины`) need ONE entry: the forms are made from the stem and the heard ending, and
  a word that is right already is left alone. Two entries do no harm, only the report names one of them.
* **Order of the files.** When a file has changed the service puts it in order by itself (`YTCMS_GLOSSARY_AUTOSORT=true`):
  comment lines (`# ...`) and empty lines go to the TOP of the file in their order (so the first lines can describe the
  file; a comment in the middle moves up), the terms follow sorted alphabetically (letter case and `ё` do not matter),
  duplicates are removed (the first one is kept). A file changed less than 10 seconds ago waits for the next load, so
  the service does not rewrite a file while you are editing it. The files are always stored sorted: commit them as they
  are. The same by hand: `python3 install/glossary_tidy.py ytglossary/*.txt` (`--check` only reports).
  Only files in git that are writable by the service user are rewritten; if a file is not writable it is just read.
* Write terms in the **base form** (nominative, singular). Cases, genders and numbers are handled by cutting the
  endings (a short list of Russian endings; no dictionary): `Ашшурбанипала`, `Ашшурбанипалу`, `табличками` are found.
  The ending that was heard is put back on the term. Irregular forms ("табличек") are left as they are.
* Terms that are too short (stem of less than 4-5 letters) are skipped: they cannot be told from ordinary words.
* Files starting with `_` (for example `_inbox.txt`) are always in use; others are in use when the text is about
  their topic (below).

## 3. How it decides

1. The terms of **all** files are looked for in the text of the captions *exactly* (by stems). A file is the topic of
   the video when at least `YTCMS_GLOSSARY_TOPIC_MIN_HITS` (3) different terms of it are met in the text AND not less than
   `YTCMS_GLOSSARY_TOPIC_REL` (0.4) of the hits of the leading topic; or when one of its terms is in the **title of the video**.
   So a few incidental hits ("Солнце", "Египет" in a physics video) do not turn a foreign topic on. The report shows the hits
   of every topic: if a wrong topic is in use, look at them.
2. A word (or two-three words in a row) that sounds like a term is replaced when the similarity ("by ear": voiced and
   unvoiced consonants, unstressed vowels, doubled letters are made equal) is at least `YTCMS_GLOSSARY_SCORE` (0.80) for
   a term of a topic in use, `YTCMS_GLOSSARY_SCORE_OTHER` (0.95, practically only an exact mishearing) for the other topics;
   short terms need 0.05 more. A topic in use wins a tie. Set `YTCMS_GLOSSARY_SCORE_OTHER=0.99` to make the other topics silent.
3. A word that is already right (any form of a term, a derivative like "вавилонский" for "Вавилон", another term) is not touched.
   A word split by the recognizer ("ашур бани пал") is joined; one letter words ("в", "и") are never joined.
4. Tags (`<v ..>`, `<c.x>`), timing, cue ids are not touched; a term is looked for inside one line of a cue.

The report (the editor shows it after the run, the same data is in `<name>.glossary.json`) lists every replacement with
the time, the old and new text, the term, its topic, the score and the answer of the model. Check it at least in the
beginning: raise the thresholds if there are false replacements, add `!` or remove a term that is too similar to an
ordinary word.

## 4. Optional check by a local model

Doubtful replacements (score below 0.93) can be confirmed by a small local model through **llama.cpp `llama-server`**
(OpenAI-compatible API). It is called only for these cases (at most 300 per job) with a short yes/no question; "no"
cancels the replacement, no answer / an error leaves the decision to the score. Switch it on:

    YTCMS_GLOSSARY_LLM_URL=http://127.0.0.1:8081

`llama-server` is a separate program (not a part of ytcms): it can be the same `qwen-fast` instance that ytdesc uses
(any host that the ytcms server can reach; the ytdesc and ytcms servers do not have to be the same machine), or one
started for ytcms only. One `llama-server` serves **one model**; several models = several instances on different ports,
llama.cpp itself is the same binary. If ytcms is on another server and you want the check there, install llama.cpp on it:

    sudo dnf install -y git cmake gcc-c++ make          # Debian/Ubuntu: apt install git cmake g++ make
    git clone https://github.com/ggml-org/llama.cpp /opt/llama.cpp
    cd /opt/llama.cpp && cmake -B build && cmake --build build --config Release -j"$(nproc)" -t llama-server
    mkdir -p /opt/ytcms/models
    wget https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf \
         -O /opt/ytcms/models/qwen2.5-3b-instruct-q4_k_m.gguf

`/etc/systemd/system/llama-ytcms.service` (ctx 4096 is plenty: the prompts are short):

    [Unit]
    Description=llama-server for the ytcms glossary check
    After=network.target
    [Service]
    ExecStart=/opt/llama.cpp/build/bin/llama-server --sleep-idle-seconds 300 \
      -m /opt/ytcms/models/qwen2.5-3b-instruct-q4_k_m.gguf --host 127.0.0.1 --port 8085 \
      --ctx-size 4096 --parallel 1 --threads 4 --reasoning-format none
    Nice=10
    Restart=on-failure
    [Install]
    WantedBy=multi-user.target

    systemctl daemon-reload && systemctl enable --now llama-ytcms
    curl -s http://127.0.0.1:8085/health            # {"status":"ok"}

then `YTCMS_GLOSSARY_LLM_URL=http://127.0.0.1:8085` in `.env` and restart ytcms. `--sleep-idle-seconds` unloads the model
from RAM when it is not used (the first request after that is slower). More about llama.cpp (CPU flags, memory,
models): `install/LLAMA.md` of the ytdesc repository. The model is optional: without it the corrections work the same,
only without the veto of the doubtful ones.

**Check what the model does with your terms**: `python3 install/glossary_llm_probe.py http://127.0.0.1:8081` sends known good and bad cases
and tells which it answered right. The model is asked only about replacements with a score below `YTCMS_GLOSSARY_LLM_SURE`
(0.90); the report of the editor lists the replacements the model rejected, so you can see whether it is too strict.
If it rejects right replacements, lower `YTCMS_GLOSSARY_LLM_SURE` (fewer questions) or comment `YTCMS_GLOSSARY_LLM_URL`.

## 5. Install checklist

1. Update ytcms (`git pull`), restart the service. The same `proto/ytcms.proto` stubs must be on the site side.
2. Create the glossary repository (once), put `<topic>.txt` files into it, push.
3. On every ytcms server: `git clone <glossary repo> /opt/ytcms/ytglossary`.
4. (optional) llama-server and `YTCMS_GLOSSARY_LLM_URL`.
5. Check: in the editor press **Correct terms** on a text with a known mistake.

## Known mishearings and protected words

Two optional marks at the end of a line (the sorting keeps them):

- **`Term = heard 1, heard 2`** - mishearings that you know for sure (they come back from video to video, from lecturer to lecturer):
  `Финслер  = Финцлер, финстр`, `неэвклидова геометрия  = псевдоевклидова геометрия`. The heard form is replaced at once, without the
  score and without the model, but only when the topic of the file is in use. Other forms of the word keep their ending when it suits the term.
  Several heard words are allowed (two words for two words, or any number for the term).
- **`word ~`** - a word that is protected and is never put in place of another one: the right ordinary word that the glossary must not
  "correct" ("подробнее ~": then "подробнее" is left alone and nothing is replaced by it). It also does not count when the topic is chosen.

An ambiguity "common word / special term" ("подробнее" - "изотропный") is handled in this order: (1) a word that is in the glossary
in the right form is never touched, so a right term that sounds like a wrong one ("электродинамика" and "геометродинамика") is protected
by simply writing both; (2) an ordinary word that collides with a term is written with `~`; (3) a mishearing that you know is written
with `=`; (4) the rest is decided by the score and the model (the report lists what the model rejected - look there for the
terms that are still missing).

## Letter case and spaces before a hyphen

Besides the replacements the correction does two more safe things (both can be switched off in `.env`):

- **Letter case** (`YTCMS_GLOSSARY_FIX_CASE`, default true): a word that is already right but written in lower case where the
  glossary writes it with a capital ("в атлантиде", "в египте" with `Атлантида`, `Египет` in the glossary) gets the capital.
  Only the terms of the topics in use are touched, so ordinary words ("мир", "земля") are safe in other topics.
  Terms you need in lower case must be written in lower case in the glossary.
- **Spaces before a hyphen** (`YTCMS_GLOSSARY_FIX_SPACES`, default true): the recognizer's "какой -то", "более -менее", "10 -20%" become
  "какой-то", "более-менее", "10-20%". A dash of a dialogue ("- Да") and a spaced dash between words are not touched.
  This works with any non-empty glossary, whatever its topics.

- **Capital after the end of a sentence** (`YTCMS_GLOSSARY_FIX_SENTENCES`, default true): a Cyrillic word after `.` `!` `?` gets a capital letter, also
  in the first line of the next cue ("...было так." / "а потом..." -> "А потом"). So during the manual editing it is enough to put the
  dots where they belong, the letter case follows. Skipped: abbreviations (т.д., т.е., г., тыс., рис. ...) and initials (А. С. Пушкин),
  Latin words (iPhone). Ellipsis: `..` and `...` (as the recognizer writes it) end a sentence
  (`YTCMS_GLOSSARY_FIX_ELLIPSIS`, default true); the single character `…` (U+2026) is a pause INSIDE a sentence and gives no capital.
  So where a pause is in the middle of a phrase, put `…` when editing (or switch the ellipsis rule off).

**Common names** (Петербург, Москва, Европа): put them into a file that starts with `_` (e.g. `_common.txt`): such files are always in use
for the letter case, whatever the topic of the video. Write only unambiguous words: "Надежда", "Вера", "Мир" or "Роза" would get
a capital letter everywhere. Adjectives (русский, московский) are written with a small letter in Russian, they do not belong there.

**Plural-only words**: write the singular if it exists ("Пеласг" covers пеласги, пеласгов, пеласгам); a word that has no singular
("ножницы") is written as it is. If the plural has another stem (человек - люди), write both lines.

What the glossary cannot do: choose another form of a word ("атланта" -> "атлантов"), fix words that are not in it
(Петербург), and change punctuation (only the capital after a sentence end is put).

## Lost punctuation

The recognizer sometimes loses the punctuation for minutes (a "dry" stretch goes on without any comma or point). The correction
finds the stretches: lines of cues in a row with not a single `, . ! ? : ; …` and at least `YTCMS_PUNCT_MIN_CHARS` (150) characters. The text
is sent to the same local model as the glossary check (`YTCMS_GLOSSARY_LLM_URL`) in pieces of `YTCMS_PUNCT_CHUNK_WORDS` (60) words with the order
to change nothing but the marks. The answer is accepted ONLY when its words are exactly the same, in the same order, as the
original ones; otherwise the piece stays as it was (the report shows how many answers were refused). Only `, . ! ? : ; …` are inserted; the
timing, the cue structure and the words are never touched, the capitals after the new points are put by the rule of the sentence start.

Cost: a piece takes the model about as long as it takes to write it (a 3B model on a CPU: some seconds to a quarter of a minute); the stretches
are few, so a lecture needs minutes, not hours. At most `YTCMS_PUNCT_MAX_CALLS` (400) pieces per job; the Stop button works between the
pieces. `YTCMS_GLOSSARY_FIX_PUNCT=false` switches it off; with no model (`YTCMS_GLOSSARY_LLM_URL` empty or the server is down) it does nothing.
A stretch is also a long run of lines with commas but no end of a sentence (`YTCMS_PUNCT_MAX_SENTENCE`, 350 characters). The report always
shows the line `Punctuation: N stretch(es) found, M marks put` - with 0 stretches the text had nothing to repair by this rule.
A 3B model puts points and question marks well, the commas of complex sentences worse: read the result of the first stretches.

## A heard word that is no word (optional dictionary)

A misheard term is usually not a Russian word at all ("ивклидово", "азотропном", "пунктары"), while a right word that only sounds like a
term is one ("стоит", "кстати", "подробнее"). With the dictionary of `pymorphy3` (pure Python, ~15 MB, no torch):

    pip install pymorphy3 pymorphy3-dicts-ru

a replacement of words that are NOT in the dictionary is made without asking the model when its score is at least `YTCMS_GLOSSARY_DICT_SCORE`
(0.84); replacements of real words and weaker ones are decided as before (score + model). The report marks such rows `[not a word]`. Without the
package nothing changes. A rare right term that is in neither the glossary nor the dictionary ("хронотоп") can be replaced this way when the
score is high: it shows up in the report, add the term to the glossary. `YTCMS_GLOSSARY_DICT=false` switches it off.

A mishearing named with `=` also works when the heard form is a form of a term of ANOTHER topic (the word "стаде" is a form of "стадий"
of the topic about Atlantis; `статье = стаде` in the topic in use still replaces it).

A heard word that IS a Russian word ("стоят", "выражение") is, with the dictionary, replaced only when the score is at least
`YTCMS_GLOSSARY_REAL_SCORE` (0.95) AND the model agrees (earlier a score above 0.90 was enough without the model). With no model such a word
stays as it is. A mishearing that is a real word is better named with `=`.

## Spelling variants everywhere: `_replace.map`

A file `_replace.map` in the glossary directory (not `.txt`, so it is not a topic and is never sorted) holds rules for a part of a word:

    # a part of a word => its replacement; any letter case, anywhere in a word
    евклид => эвклид

`Евклида` -> `Эвклида`, `неевклидова` -> `неэвклидова`, `ЕВКЛИД` -> `ЭВКЛИД`. The rules are applied to the whole text first, before the terms,
so the terms of the glossary are written in the one right spelling only and need no `= Евклид...` lines. The report counts them
(`N by the substitution rules`). A rule needs at least 3 letters. The file is read again when it changes.

A mishearing named after `=` must be written the way the text looks AFTER the rules (`не эвклидова`, not `не Евклидова`).

## The leading topic and the rules of one topic

A lecturer usually keeps to a few subjects. When one topic in use has at least `YTCMS_GLOSSARY_LEAD_RATIO` (2.0) times
more hits in the text than every other topic in use, it is the **leading topic** (shown in the report as `lead_topic`):

* its entries win a conflict with the other topics (the same mishearing named in two files, the same sound of two terms), and the
  other topics in use then need as much evidence as topics not in use (`YTCMS_GLOSSARY_SCORE_OTHER`);
* its own lines of the form `heard => written` are applied. Such a line lives in the topic file, so it is used only
  while this topic leads, unlike `_replace.map`, which works in every text:

```
пасхе => пасхи                  # a lecturer who speaks about the island only, never about the holiday
с кастилии => скастили          # a phrase of several words is allowed; spaces and hyphens in the text do not matter
ангуры-ватт => ангкор-ватх
```

A `$` at the end of the left part means the whole word (`кабреро$ => кабрера` does not touch "Кабрерой"). The right part is
written as it should appear (`камни иги => камни Ики`, `эль-тора$ => Эль-Торо`).
The left part is looked for from the beginning of a word (a part of a word, in any ending), the letter case of the text
is kept, at least 3 letters. The replacement is made **first**, so the glossary sees the new word and can go on
(add the right word as an ordinary term, then it is also protected from the fuzzy search). The same `=>` lines may stand
in `_replace.map` (for every text); phrases with spaces and hyphens work there too.

With the dictionary (pymorphy3) an alias whose heard words are real words ("стадии") is used only in the form it is written in:
`статья = стадя` does not touch "стадии"; to catch "стадии" write it out.

`YTCMS_GLOSSARY_LEAD_RATIO=0` switches the leading topic off. The comment after `#` is for people only: the service
never reads it (so `Шумер # state` and `шумер # nation` are one and the same term for it).

## Several things to keep in mind when writing the glossary

- One word, one form: `статья ~ = стадя` covers all forms (the heard `стаде`, `стади`, `стадях` have the same stem; the heard ending is kept).
  Do not write `статье`, `статьи`, `статья` as three terms: every term attracts words that sound like it.
- `=` may stand without a space before it, but write it with spaces.
- A term must not be a replacement for a word that you want to keep: `~` makes it protected only (`хронотоп ~`).
