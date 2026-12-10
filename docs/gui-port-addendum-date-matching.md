# Addendum: how the old GUI matched drawings to SAM mask files

Found in git history of `D:\academic_research\CHASM_2025\CHASM`, not in its current tree.

The old GUI (`gui/modules/data_persistence.py`, `gui/modules/threaded_image_loader.py`) imports
`chasm.data.folder_utils.get_file_by_date`. That module **does not exist at HEAD**: it lived at
`src/CHASM/datasets/folder_utils.py` and was deleted in commit `b41bc23` (2026-02-09,
"AIA downloading works"). The GUI was not updated, and its imports also say `chasm` while the package
folder is `CHASM`. **The old GUI cannot be imported or run as the repo stands**, so parity tests must
come from the spec and the code below, not from running it.

Last version (`git show b41bc23^:src/CHASM/datasets/folder_utils.py`):

```python
def extract_date(filename):
    filename = str(filename)
    # Search for 'YYYY-MM-DD' or 'YYYYMMDD' anywhere in the filename
    match2 = re.search(r"(\d{4}-\d{2}-\d{2})", filename)
    match1 = re.search(r"(\d{8})", filename)
    if match2:
        date = match2.group(1)
    elif match1:
        date_raw = match1.group(1)
        date = f"{date_raw[:4]}-{date_raw[4:6]}-{date_raw[6:]}"
    else:
        return None
    return date


def get_file_by_date(filename, folder: str | Path | list[str]):
    filename_date = extract_date(filename)
    if not filename_date:
        return None
    if isinstance(folder, list):
        for f in folder:
            if extract_date(f) == filename_date:
                return f
    elif isinstance(folder, (str, Path)):
        for f in Path(folder).iterdir():
            if extract_date(f.name) == filename_date:
                return str(f)
    else:
        print("Unknown type for folder, should be str | Path | list[str]")
        return None
    return None
```

Behaviour to preserve (or consciously change):

- A date is the first `YYYY-MM-DD` in the name, else the first run of 8 digits read as `YYYYMMDD`. The
  dashed form wins even if an 8-digit run appears earlier.
- Matching is by date only, first match wins, in list or directory-iteration order (not sorted).
  Two files with the same date silently resolve to whichever comes first.
- No date in the name returns `None`. The `YYYYMMDD` rule does not check that the digits form a real
  date (`12345678` -> `1234-56-78`), and any 8-digit run inside a longer number matches.
- Old output naming: `Path(filename).name.split('.')[0][:-4]` (strips the last 4 characters of the
  stem, apparently a suffix such as `_SAM`; see the port spec for examples and the quirks).
