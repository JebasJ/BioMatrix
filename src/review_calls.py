"""Create a compact, offline listening exercise using only targeted training audio."""

import csv
import io
import json
import random
import zipfile

import soundfile as sf

from scripts.collect_targeted_audio import TARGETS, session_key

from .config import SEED
from .targeted_audio import FOLDER, ROOT, load_rows

INSTRUCTIONS = """BioMatrix audio review

Extract all the files. Each reviewer can take one group of four clips in review.csv.
Listen with headphones at a comfortable volume. Each clip includes up to two seconds
before and after the marked interval. The start and end columns are seconds in the clip.
For each row, fill in these fields.

- sound_in_interval = clear, faint, unclear or silent
- overlap = yes, no or unsure
- notes = nearby calls, rain, interference, or better timing if the sound is displaced

No bird identification is required. Do not change the source labels based on loudness.
Save a copy of the CSV with your initials. Only training recordings are included.

Source and attribution
Vijay Ramesh, Stefan Kahl, Viral Joshi, Meghana Srivathsa, Akshay Anand, Chiti Arvind,
Harikrishnan CP, Suyash Sawant, Robin V V and Holger Klinck (2025).
A collection of fully-annotated soundscape recordings from the Western Ghats in India.
https://doi.org/10.5281/zenodo.16881041
CC BY 4.0 https://creativecommons.org/licenses/by/4.0/
Excerpts cropped and converted from FLAC to WAV. Source names and times are in review.csv.
"""


def choose_examples(files):
    rng = random.Random(SEED)
    for group, species in enumerate(TARGETS, start=1):
        calls = [
            (name, c)
            for name, r in files.items()
            for c in r["target_calls"]
            if c["species"] == species
        ]
        used, selected = set(), []
        for level in (0.10, 0.35, 0.65, 0.90):
            eligible = [(n, c) for n, c in calls if session_key(n) not in used]
            if not eligible:
                break
            name, call = min(eligible, key=lambda pair: abs(pair[1]["percentile"] - level))
            used.add(session_key(name))
            selected.append((group, name, call))
        rng.shuffle(selected)
        yield from selected


def main():
    load_rows()
    files = json.loads((FOLDER / "audit.json").read_text())["files"]
    csv_text = io.StringIO()
    table = csv.writer(csv_text)
    table.writerow(
        [
            "group",
            "clip",
            "start_s",
            "end_s",
            "sound_in_interval",
            "overlap",
            "notes",
            "source_recording",
            "source_start_s",
            "source_end_s",
            "reference_species",
        ]
    )
    dest = FOLDER / "call_review.zip"
    with zipfile.ZipFile(dest.with_suffix(".tmp"), "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("README.txt", INSTRUCTIONS)
        for i, (group, name, call) in enumerate(choose_examples(files), start=1):
            start, end = call["start"], call["end"]
            offset = max(0, start - 2)
            clip = f"call_{i:02d}.wav"
            with sf.SoundFile(ROOT / "targeted" / name) as source:
                rate = source.samplerate
                source.seek(round(offset * rate))
                audio = source.read(round((end + 2 - offset) * rate), dtype="int16")
            stream = io.BytesIO()
            sf.write(stream, audio, rate, format="WAV", subtype="PCM_16")
            archive.writestr(clip, stream.getvalue())
            table.writerow(
                [
                    group,
                    clip,
                    round(start - offset, 3),
                    round(end - offset, 3),
                    "",
                    "",
                    "",
                    name,
                    start,
                    end,
                    call["species"],
                ]
            )
        archive.writestr("review.csv", csv_text.getvalue())
    dest.with_suffix(".tmp").replace(dest)
    print(dest)


if __name__ == "__main__":
    main()
