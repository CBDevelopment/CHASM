# CHASM-SWPC data the web GUI loads (verified against the Zenodo record)

Source: Zenodo record 21636135 (`chasm zenodo download`), its README, and real files inspected on
2026-12-09 (all 1,448 annotation files, the first two files of `sam_masks.tar.gz` and
`drawings.tar.gz`). Where this differs from the old Tkinter code (`docs/gui-port-spec.md`), **the
published format wins**.

## Folders (after `chasm zenodo download`, extracted next to the archives)

| Archive | Layout | File name |
|---|---|---|
| `drawings.tar.gz` | `drawings/<year>/` for 2017, 2019, 2022, 2024 | `boul_neutl_fd_YYYYMMDD_HHMM.jpg` (HHMM = UTC time) |
| `sam_masks.tar.gz` | `sam_masks/<year>/` | `YYYY-MM-DDTHH-MM_SAMMask.npz` |
| `tool_selections.tar.gz` | `tool_selections/<year>/` | `DATA-boul_neutl_fd_YYYYMMDD_HHMM.npz` |

Drawing -> mask file -> annotation file are matched **by date** (`extract_date`: first `YYYY-MM-DD`,
else first 8-digit run read as `YYYYMMDD`; see `docs/gui-port-addendum-date-matching.md`). The
annotation file name is always `DATA-<drawing file stem>.npz`.

## Drawings

RGB JPEGs, **sizes vary by year/drawing**: 3010x2296 (2017 sample) and 3300x2550 (2024 samples),
about 0.5-0.7 MB each. Never assume a fixed size. A mask's array shape is `(height, width)` of its
drawing.

## SAM masks (`*_SAMMask.npz`)

- Keys `arr_0 ... arr_N` (147 in the first sample; the old spec found 100-200 per drawing).
- Each value is a **0-d object array holding a pickled dict** with keys `segmentation`
  (`bool` ndarray `(H, W)`, full resolution), `area` (int), `bbox` (4 ints, `XYWH` as SAM writes
  it), `predicted_iou` (float), `point_coords` (`[[x, y]]` floats), `stability_score` (float),
  `crop_box` (4 ints).
- The file is ~1.2 MB compressed but **each mask is ~7-8 Mpx**; 147 decoded masks are over 1 GB.
  Masks must never be sent to the browser as bitmaps (see transport below).
- The old GUI only showed masks with `5000 <= area <= 1_000_000` (about 40-95 per drawing).
- Our own `chasm sam process-swpc` writes the same layout (`np.savez_compressed(path, *masks)`) under
  a different file name (`<stem>-SAM_masks.npz`); the loader accepts both by matching on date.

## Annotations (`tool_selections/.../DATA-<stem>.npz`)

Identical key set in all 1,446 readable files: `info`, `SAM Detected`, `True CHs`, `All Detected`,
`Quality`.

| Key | Type (observed) | Notes |
|---|---|---|
| `info` | list of dicts | 0-8 per drawing (mean 3.05, 30 files have none) |
| `info[i]['mask_region']` | SAM mask dict (as above) | full-res `segmentation`; merged/subtracted masks may carry only `segmentation` and `area` |
| `info[i]['id']` | `str` e.g. `'87'` | the CH id printed on the SWPC drawing, typed by the labeler |
| `info[i]['confidence']` | `str`, one of `'1'..'4'` (4: 1889, 3: 1266, 2: 879, 1: 376) | a string, not an int |
| `info[i]['polarity']` | `str`, `'+'` or `'-'` | |
| `info[i]['flagged']` | `bool` | labeler flagged a bad selection |
| `SAM Detected` | `int` | CHs SAM was able to detect |
| `True CHs` | `int` | CHs in the drawing per the labeler |
| `All Detected` | `bool` | `SAM Detected == True CHs` |
| `Quality` | `str`, `'Good'` (1249) or `'Bad'` (195) | the old code wrote a bool `Good Quality` instead; **write the published form** |

Data quirks: 2 files (`...20240105_1015`, `...20240124_0557`) contain an `info` entry whose
`mask_region` (or its `segmentation`) is `None`; a loader must skip or report such entries instead of
crashing. Mask shapes in annotations match their drawing and vary (2448x3168, 2448x3369,
2550x3300, 2550x3509, ...).

## Safe loading (required)

`.npz` files here hold pickles, and a web app that opens files users give it must not run arbitrary
pickles. Load with a **restricted unpickler**: parse the `.npy` header with `numpy.lib.format`, then
unpickle object payloads with an `Unpickler` whose `find_class` allows only numpy array
reconstruction (`numpy[.core|._core].multiarray._reconstruct/scalar`, `numpy.ndarray`, `numpy.dtype`,
`numpy[.core|._core].numeric._frombuffer`) and plain `builtins`/`collections.OrderedDict` containers.
Anything else raises. Never call `np.load(..., allow_pickle=True)` on a file from outside the project.
A working prototype is in the session scratchpad (`safe_inspect.py`); the real one belongs in
`chasm/data/npz.py` with a test that a pickle calling `os.system` is refused.

## Output (what the GUI saves)

Same file as the published annotations: `tool_selections/<year>/DATA-<drawing stem>.npz` with the table
above (`confidence`/`id` as `str`, counts as `int`, `Quality` as `'Good'|'Bad'`), written atomically
(`.part` then replace), **plus a JSON copy** `DATA-<stem>.json` in the same folder (decision: keep
npz, add JSON). JSON never embeds full-resolution arrays; masks are COCO-style run-length encodings
(`{"size": [H, W], "counts": [...]}`) so the file stays small and human-inspectable. Selection time per
drawing goes into the annotation files and JSON, not a separate CSV.

## Transport to the browser

Full-resolution masks stay on the server. For each drawing the server sends:

1. a **display-sized JPEG** of the drawing (long edge ~1600 px) and the scale factor to full-res;
2. per mask, **simplified polygon outlines at display scale** (largest external contours; holes
   optional) plus `area`, `predicted_iou`, `bbox`, and a stable `maskId`, for the masks that pass the
   area filter.

The browser draws and hit-tests those polygons (point-in-polygon at display scale, bottom-most first,
like the old canvas items). Operations that need real pixels run on the server on the stored
full-resolution masks: **merge** (`logical_or`), **subtract** (`m1 & ~m2`, exactly two masks) and
**save**. Merge/subtract return a new `maskId` and its display polygons. The server owns mask state;
the browser owns selection/UI state.
