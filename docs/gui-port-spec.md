# CHASM annotation GUI: behaviour spec for a web port

Source analysed (read-only): `D:\academic_research\CHASM_2025\CHASM\src\CHASM\gui\` (`app.py`, `modules/*.py`, `README.md`).
Paths below are relative to that `gui/` dir unless noted. Line numbers are from the files as they stand in the working tree.

Real data was inspected in `D:\academic_research\CHASM_2026\data\` (drawings, sam_masks, tool_selections). Statements marked **[observed]** come from that data, not from code.

Important framing facts up front:

1. `chasm.data.folder_utils` is **not present in the working tree** of CHASM_2025 (the import `from chasm.data.folder_utils import get_file_by_date` would fail). It exists in git history (`git show 4cb6047:src/CHASM/data/folder_utils.py`). Section 5.3 reproduces it from there.
2. The GUI never stores a polygon for a saved annotation. It stores the **full-resolution boolean mask** (`mask_region`). `create_CH_polygon` is only a thumbnail renderer (4.5).
3. The code's output format and the published `tool_selections` data **differ** (file names, key `Quality` vs `Good Quality`, dtypes). See 5.5 and 7.
4. `validate_annotations()` is dead code. Nothing calls it.

---

## 1. Screen

Window: title **"Synoptic Map Viewer"** (`gui_builder.py:56`), geometry `1400x900` x `scale_factor` (default 1.0; CLI `--scale`). All pixel/font sizes below are multiplied by `scale_factor` (`_scale`, truncated to int). Base font for labels/buttons/entries: Helvetica 16 (`labelFont`).

The window starts **blank** (white empty canvas, 600 wide x `max_height` tall). Nothing is loaded until the user presses **Next Drawing** once.

Layout: two frames packed `side=LEFT`: `left_frame` (image canvas + merge panel) then `right_frame` (controls). Padding 20 x 10.

### 1.1 Left frame

| Widget | Details |
|---|---|
| Image canvas | `Canvas`, bg white. Initial size 600 x `max_height`. On each image load it is resized to exactly the scaled image size (`app.py:92`). Holds the image (anchor nw at 0,0) plus one polygon item per mask contour. |
| Merge list (`merge_canvas`) | `Canvas` 260 x 180, bg lightgray, containing a Frame `merge_items` with an (oddly nested) vertical Scrollbar. Shows one row per mask queued for merge/subtract. |
| Merge row (created per M press) | Frame bg lightblue: 50x50 Canvas thumbnail of the mask (4.5), Label `"Mask {id} selected to merge."` (**`id` is the canvas polygon item id, not the mask index**), Button `-` (bg gray) that removes this row and removes the id from the merge set. |
| Button **"Select for Merge"** | Same action as key `M`. Left side of the merge action row. |
| Button **"Merge Selected Masks"** | OR-merges all queued masks (4.3). Right side of the action row. |

The image canvas is packed first (top), merge panel is packed `side=BOTTOM` below it. With a tall image the merge panel can be pushed off screen.

### 1.2 Right frame (top to bottom)

| Widget | Text / default | Behaviour |
|---|---|---|
| Title label | "Coronal Hole Masks" (Helvetica 20 bold, anchor w) | static |
| Button | "Previous Drawing" (width 20) | `previous_drawing` (3.4) |
| Button | "Next Drawing" (width 20) | `next_drawing` (3.3) |
| Checkbutton | "No Coronal Holes", default unchecked (BooleanVar) | If checked, the current drawing may be saved with zero annotations. **Not reset when moving to another drawing.** |
| Label + Entry | "True CHs:" ; ttk.Entry width 5, **editable, digits only** (`validate="key"`, accepts `""` or `str.isdigit()`) | The user types how many coronal holes truly exist in the drawing. Default empty. **Not reset between drawings.** |
| Label + Entry | "Saved CHs:" ; ttk.Entry width 5, **readonly** | Shows `len(annotations)`. Updated on every annotation add/remove/clear. Written to output as "SAM Detected". |
| Placeholder canvas | 100x50 lightgray with a blue filled oval (25,10)-(75,40) | Decorative only. |
| Label + Entry | "ID:" ; ttk.Entry width 5, digits only, default empty | Free-text numeric coronal-hole id for the next saved annotation. Stored as a **string**. Not validated for emptiness/uniqueness. Not cleared after save. |
| Label + Combobox | "Confidence:" ; readonly, values `"1","2","3","4"`, default `"3"` | stored as string |
| Label + Combobox | "Polarity:" ; readonly, values `"+","-"`, default `"+"` | stored as string |
| Checkbutton | "Flag Bad" (width 10, big font style), default 0 (IntVar), constructed with `state="readonly"` (intended to be user-toggleable) | stored as `bool(var)`. Not reset after save. |
| Button | "Save Coronal Hole" (width 20) | `save_coronal_hole` (3.5) |
| Info label | "Click on a mask to select it." (wraplength 200) | **Created but never packed/gridded, so it is never visible** (`gui_builder.py:246`). Text updates are invisible. Intended content: `"Mask {index} selected: Area={area}"`, `"None"`, or the prompt. A port should show it. |
| Saved list (`ch_list`) | Frame bg lightblue, expands to fill rest. Heading Label "Saved Coronal Holes" then one row per annotation | row: 75x75 Canvas thumbnail (4.5); Label `"ID: {id}, Polarity: {polarity}, Confidence: {confidence}, Flagged Bad: {flagged}"`; Button `-` (bg gray) = delete this annotation (by list index) and rebuild the list. |

Row grid of the `ch_buttons` frame: row 0 = [col1 "True CHs:", col2 entry, col3 "Saved CHs:", col4 entry]; row 1 = [col0 placeholder canvas, col1 "ID:", col2 entry, col3 "Confidence:", col4 combo, col5 "Polarity:", col6 combo]; row 3 col 3 = Flag Bad.

CLI args (`app.py:304-385`): `--drawings` (default `download_data/drawings`), `--masks` (default `download_data/masks`), `--save-dir` (default `tool_selections`), `--download`, `--max-width` (default **1000**), `--max-height` (default **800**), `--scale`. NB `CHASM_GUI.__init__` defaults are 800/600 but `run_app` passes 1000/800.

---

## 2. Keyboard and mouse

Bindings (`event_handler.py:465-471`): `root.bind("<space>")`, `<d>`, `<m>`, `<s>` (lowercase only; Caps Lock or Shift+letter does not fire), `canvas.bind("<Button-1>")`. Root-level key bindings fire **regardless of which widget has focus** (also while typing in the ID entry; digits are unaffected, but Space on a focused button/checkbutton also triggers a redraw).

| Input | Exact effect |
|---|---|
| Left click on image canvas at (x,y) (canvas coords = scaled-image pixels) | 1. `reset_selection`: `selected_mask=None`, **every mask polygon gets `fill=""`, `outline=""`, `width=1`** (i.e. all masks become invisible, the image shows through). 2. `get_clicked_masks`: `clicked_masks_idx=0`; `clicked_masks` = all mask-polygon item ids under the point (Tk `find_overlapping(x,y,x,y)`; order = **bottom-most first**, i.e. lowest creation order first; polygon interior counts even with empty fill; verified empirically). 3. `show_mask_item`: if list non-empty, select element `clicked_masks[0]` (the **bottom-most** mask under the cursor, not the visibly top one at draw time), set `selected_mask`, outline it red width 2 (no fill). Info label text -> `Mask {mask_index} selected: Area={area}`. If nothing hit: selection cleared, label -> "Click on a mask to select it." |
| `D` | `reset_selection`; `clicked_masks_idx = (idx+1) % len(clicked_masks)`; select/highlight that mask (same as click). Info label "Mask i selected: Area=..." (or "None"). Cycles through all masks that were under the last click, bottom to top, wrapping. First press after a click goes to the 2nd candidate. If no click happened yet, `% 0` raises ZeroDivisionError (swallowed by Tk, prints traceback). |
| `Space` | `reset_selection` then `redraw_masks()`: **creates a fresh set of polygons for all masks with new random colors** and rebuilds `mask_map`. This is the only way to see all masks again after a click. Does not clear merge selection. Old polygons are not deleted from the canvas (they stay, invisible). |
| `M` or "Select for Merge" button | Takes `clicked_masks[clicked_masks_idx]` (the currently highlighted candidate, a polygon item id); if not already in `masks_to_merge`, append it and add a merge row. No-op if `clicked_masks` empty. Does not change selection or visual state. |
| `S` | `subtract_selected_masks` (4.4). Needs exactly 2 queued ids. |
| "Merge Selected Masks" button | `merge_selected_masks` (4.3). Needs >= 2 queued ids. |
| Merge row `-` | destroys row, removes id from `masks_to_merge`. |
| Saved-row `-` | removes `annotations[idx]`, rebuilds list, updates "Saved CHs". |
| "Save Coronal Hole" | see 3.5 |
| Window close (WM_DELETE_WINDOW) | stop loader thread, `save_CH_masks()` (saves current drawing if allowed), destroy window. |

No hover, drag, zoom, pan, right-click or Esc handling exists. There are no shortcuts for next/previous/save (README's list of four keys is complete).

---

## 3. State machine and data model

### 3.1 State

| Owner | Field | Meaning |
|---|---|---|
| ImageManager | `idx: int|None` | index into `sorted(rglob("*"))` list of **all files** under drawings root; `None` before first Next |
| | `image`, `scaled_image`, `tk_image`, `scale_factor` | current image (RGB ndarray), its downscaled copy, scale factor (<= 1) |
| MaskManager | `masks: list[dict]` | area-filtered SAM mask dicts for the current image (plus merged/subtracted ones appended at the end) |
| | `selected_mask: dict|None` | reference to the currently highlighted mask dict |
| | `mask_map: dict[polygon_item_id -> index into masks]` | rebuilt by every `draw_masks` |
| | `clicked_masks: list[polygon_item_id]`, `clicked_masks_idx` | hit candidates of last click; cycle pointer |
| | `masks_to_merge: list[polygon_item_id]` | ordered merge/subtract queue (ordered, de-duplicated by id; **ids, not mask indices**) |
| AnnotationManager | `saved_masks: list[dict]` | annotations of the current drawing (3.2) |
| App | `selection_start_time` | `perf_counter()` set at start of each Next press (after the save) |
| UI vars | no_coronal_holes, true_chs, id, confidence, polarity, flag | see 1.2 |

### 3.2 Annotation record (in memory)

```python
{"mask_region": <the SAM mask dict object selected>,   # raw SAM dict (segmentation bool HxW at ORIGINAL resolution, area, bbox, predicted_iou, point_coords, stability_score, crop_box)
                                                      # or {"segmentation": bool HxW, "area": np.int} for merged/subtracted masks
 "id": str,          # text of ID entry, may be ""
 "confidence": str,  # "1".."4"
 "polarity": str,    # "+" or "-"
 "flagged": bool}
```
(`annotation_manager.py:215-232`). No duplicate checks: the same mask may be saved repeatedly.

### 3.3 Saving rules and Next Drawing (`app.py:115-138, 153-210`)

`save_CH_masks()` runs on Next, and on window close:

* Only if `idx is not None` **and** (`no_coronal_holes` checked **or** at least one annotation).
* Writes the `.npz` (5.5) from the entry strings `detected = Saved CHs text`, `true = True CHs text`.
* If `selection_start_time` is set: `time = perf_counter() - selection_start_time`, upsert in `selection_times.csv` (5.6).
* There is **no requirement** that True CHs be filled in, IDs be unique, or counts match. `validate_annotations` (requires each annotation to have keys `mask_region,id,confidence,polarity,flagged`) is never called. With no annotation and the checkbox unchecked, **nothing is written** and the drawing is simply passed over (and will be offered again in a later session).

Next Drawing sequence:
1. `save_CH_masks()` (for the drawing being left).
2. `selection_start_time = perf_counter()` (so the measured time covers from this press to the next save).
3. Take a preloaded package from the loader queue (`get_nowait`).
   * **None available** (always true for the first press): `idx = idx+1` (or 0 if None); `while should_skip_current_file(): idx += 1`; load synchronously (`load_image`), read mask file, `draw_masks`; then `start_loading(scale_factor, idx)` starts the background thread.
   * **Package available**: set `idx`, `scaled_image`, `tk_image`; resize canvas; delete all canvas items; draw image; `masks = [original masks]`; clear `mask_map`; create one polygon per precomputed contour with a random color.
4. `clear_annotations()`; rebuild saved list (Saved CHs -> "0").

`should_skip_current_file` (`image_manager.py:95`): true iff `save_dir/<basename.split('.')[0][:-4]>.npz` exists, i.e. the drawing was already annotated in a previous session. **Only applied on the synchronous path**; the loader uses a different file name pattern (7, Q1), so preloaded drawings are not skipped.

What is NOT reset on Next: `selected_mask`, `clicked_masks`, `masks_to_merge` and the merge rows, the "No Coronal Holes" checkbox, True CHs entry, ID, confidence, polarity, flag. (Stale `masks_to_merge` ids from the previous image can then be used; see 7.)

### 3.4 Previous Drawing (`app.py:212-223`)
`stop_loading()` (join thread, drain queue) -> `idx -= 1` -> `start_loading(scale_factor, idx)` -> synchronous `load_image` of that drawing + masks -> rebuild saved list. It does **not** save the current drawing, **not** clear annotations, does **not** skip already-annotated files, does not bound-check idx. See 7.

### 3.5 Save Coronal Hole (`app.py:272-291`)
If `selected_mask is None`: print "No mask selected", return. Else append annotation (3.2) using current ID/Confidence/Polarity/Flag values, refresh saved list. Note `selected_mask` is cleared by any click on empty space, by Space, and by `D`'s reset, so the usual flow is: click mask, (D to cycle), (M/S ops), fill fields, Save.

### 3.6 "True CHs" / "SAM Detected"
* **True CHs**: free numeric text typed by the user (their count of real CHs on the drawing).
* **SAM Detected**: the read-only "Saved CHs" box = number of annotations the user saved from SAM masks for this drawing. Both are passed as **strings** (`Entry.get()`).
* `All Detected = (detected_chs == true_chs)` is a **string** comparison (`"3" == "3"`, but `"03" != "3"`; `"" == ""` is True if the user never typed True CHs and saved nothing).
* `Good Quality = all(a["flagged"] is False for a in annotations)` (True when no annotations).

---

## 4. Mask logic

### 4.1 Loading and filtering (`mask_manager.py:18-28`)
```python
loaded = np.load(mask_file, allow_pickle=True)
self.masks = [loaded[k].item() for k in loaded
              if min_area <= loaded[k].item()["area"] <= max_area]   # defaults 5000 .. 1_000_000
```
Iteration order = member order in the zip = `arr_0, arr_1, ...` (SAM generation order). `area` is SAM's pixel count at **original** image resolution. The same filter (hard-coded 5000/1000000) is repeated in the loader thread. Masks outside the range are never shown and cannot be selected.

### 4.2 Drawing (`mask_manager.py:30-56`)
For each mask in list order (later = on top):
```python
scaled = cv2.resize(segmentation.astype(np.uint8), (scaled_W, scaled_H), interpolation=cv2.INTER_NEAREST)
contours,_ = cv2.findContours(scaled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
color = "#{:02x}{:02x}{:02x}".format(*np.random.randint(0, 255, size=3))   # random per mask per redraw
for contour in contours:   # every external contour -> its own polygon item
    poly_id = canvas.create_polygon(*flat_xy, fill=color, outline=color)
    mask_map[poly_id] = i
```
* **No transparency**: masks are opaque Tk polygons (no alpha, no numpy overlay). Image only shows where no mask is.
* Only external contours: holes inside a mask are filled (clickable, painted).
* One mask can yield several polygon items (disconnected components); each has its own id in `mask_map`.
* After any click/D/reset, masks go invisible (fill and outline `""`); the selected mask is shown as a **red 2px outline only**. Space re-draws all.
* Port decision: a faithful web version = opaque random-colored fills on first load and after Space; outline-only red highlight for the selection.

### 4.3 Hit testing and ordering
See click row in section 2. Candidate ids are in canvas stacking order (ascending creation), so the first candidate is the **lowest** polygon. Because polygons of larger/earlier masks are created first, the default selection tends to be the earliest (generation-order) mask under the cursor. Hit test is geometric on the **downscaled** polygon (nearest-neighbour resized contour, 1px tolerance from outline), not on the original mask array. Info shows `area` from the SAM dict (original-resolution pixels).

### 4.4 Merge and subtract (`mask_manager.py:114-202`)
Queue = `masks_to_merge`, in M-press order.

* **Merge** (needs `len >= 2`): `merged = masks[map[ids[0]]]["segmentation"]; for id in ids[1:]: merged = np.logical_or(merged, masks[map[id]]["segmentation"])` (boolean OR, original resolution).
* **Subtract** (needs `len == 2` exactly): `np.bitwise_and(m1, np.bitwise_not(m2))` with `m1` = first queued, `m2` = second (boolean arrays, so this is `m1 & ~m2`).
* In both: delete the queued polygon items from canvas and `mask_map`; pop the corresponding mask indices from `masks` (descending order); append `{"segmentation": np.array(result), "area": np.sum(result)}` (only these two keys) to the **end** of `masks`; clear the queue.
* App then (`app.py:254-270`): `reset_selection`, `redraw_masks` (all masks redrawn, new colors, merged mask on top), `clear_merge_rows`. No mask is selected afterwards; the user must click it.
* Failure cases print to stdout only (`Need at least two masks to merge.` / `Can only subtract two masks.`).
* Result may be empty (area 0): it stays in `masks` but has no polygon so it is invisible/unselectable.
* Merged/subtracted masks keep **no** bbox/iou/crop_box etc.

### 4.5 Thumbnails: `create_CH_polygon` (`annotation_manager.py:257-297`)
Used for saved-list thumbnails (75x75) and merge-row thumbnails (50x50). Input is the **full-resolution** segmentation:
```python
binary = (mask > 0).astype(np.uint8)
contours,_ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
largest = max(contours, key=cv2.contourArea)        # ONLY the largest external contour; no simplification/approxPolyDP
x,y,w,h = cv2.boundingRect(largest)
scale = min(canvas_w / w, canvas_h / h)             # canvas_w/h from winfo_width/height
pt = (int((px-x)*scale + (canvas_w - w*scale)/2), int((py-y)*scale + (canvas_h - h*scale)/2))
canvas.create_polygon(flat, outline="blue", fill="blue", width=2)
```
Fit-to-box, centered, uniform scale, int-truncated, blue. If no contour: prints "No contours found." and draws nothing. This polygon is never saved.

### 4.6 Image scaling (`image_manager.py:48-67`)
```python
scale_factor = min(max_width / W, max_height / H, 1.0)   # never upscales
scaled = cv2.resize(image, (int(W*s), int(H*s)), interpolation=cv2.INTER_AREA)
```
Defaults `max_width=1000`, `max_height=800` (via `run_app`). For a 3010x2296 drawing: s = min(0.3322, 0.3484, 1) = 0.3322, canvas about 1000x762.
Mask polygons are computed on `cv2.resize(seg, (scaled_W, scaled_H), INTER_NEAREST)` so canvas coordinates = original / s. Display coordinates map back to original by `x_orig = x_canvas / scale_factor`. **Saved data never contains canvas coordinates**: masks are stored at original resolution, so there is no inverse mapping in code. Note the loader uses `scale_factor` computed from the *first* image for every later image (3.3), so all drawings are assumed to be the same size.

---

## 5. Data formats

### 5.1 Input drawings
* Source: NOAA SWPC/NGDC "full-sun drawings" (Boulder). Files `boul_neutl_fd_YYYYMMDD_HHMM.jpg` (HHMM = UTC time of drawing). Scraper converts PDF -> JPG at `scale=4` (`swpc_drawings_scraper.py:88`). **[observed]** layout `drawings/<YYYY>/boul_neutl_fd_20170101_0330.jpg`, years 2017, 2019, 2022, 2024, 1448 files, RGB JPEG, 3010 x 2296 (WxH).
* The GUI lists drawings with `sorted(str(p) for p in Path(root).rglob("*") if p.is_file())` (`drawings_dataset.py:19`): **every file** (including `README.md`, handled by an ad-hoc `endswith("README.md")` hack), sorted lexicographically by full path string. Order is therefore by year folder then name (= chronological).
* Opened with PIL `Image.open` then `np.array` (RGB, uint8, HxWx3). If a file were RGBA/grayscale, `Image.fromarray` for Tk may break; no handling.

### 5.2 SAM mask files
* Current/new pipeline: `np.savez_compressed(path, *masks)` -> keys `arr_0 ... arr_{n-1}`, each a **0-d object array** holding a pickled dict (`np.load(..., allow_pickle=True)[k].item()`). Name written by the generator: `<drawing stem>-SAM_masks.npz` (`sam_segmentation_masks.py:88`; the CHASM_2026 `chasm.sam` writes the same suffix).
* Older script `preprocessing/sam/preprocess.py` writes `<stem>-masks.npz` with the same `savez_compressed(*masks)` layout. Generator params: SAM vit_h/vit_b, `points_per_side=32, pred_iou_thresh=0.8, stability_score_thresh=0.8, crop_n_layers=1, crop_n_points_downscale_factor=2`.
* **[observed]** published data `sam_masks/<YYYY>/2017-01-01T03-30_SAMMask.npz` (a third naming convention: ISO date + `THH-MM` + `_SAMMask`). Layout identical: keys `arr_i`; each dict has keys `segmentation, area, bbox, predicted_iou, point_coords, stability_score, crop_box` (dict key order differs from the spec list but same set).

  | key | type |
  |---|---|
  | segmentation | `np.ndarray` bool, shape (H, W) = (2296, 3010) = same as the drawing |
  | area | python int (pixel count) |
  | bbox | list[int] XYWH, e.g. `[2099, 922, 267, 501]` |
  | predicted_iou | float (can exceed 1, e.g. 1.003) |
  | point_coords | list[[x,y]] floats |
  | stability_score | float |
  | crop_box | list[int] XYWH |
* The GUI only reads `area` and `segmentation`. The old pipeline's mask file format therefore appears identical; I found no evidence of a different old layout other than the file names.

### 5.3 Matching drawing -> mask file (`get_file_by_date`, from git 4cb6047 `folder_utils.py`)
```python
def extract_date(filename):
    filename = str(filename)
    match2 = re.search(r"(\d{4}-\d{2}-\d{2})", filename)
    match1 = re.search(r"(\d{8})", filename)
    if match2: date = match2.group(1)
    elif match1: raw = match1.group(1); date = f"{raw[:4]}-{raw[4:6]}-{raw[6:]}"
    else: return None
    return date

def get_file_by_date(filename, folder):          # folder is list[str] here
    d = extract_date(filename)
    if not d: return None
    for f in folder:                              # first hit in sorted order
        if extract_date(f) == d: return f
    return None
```
Rules, precisely:
* Called with the **full path string** of the drawing and `masks_dir.filenames()` (sorted full-path strings of **all files** under the masks root). The regex runs on the **whole path**, so a directory name containing a `YYYY-MM-DD` or any 8-digit run would hijack matching (a dash date wins over an 8-digit date anywhere in the string).
* Dash form `YYYY-MM-DD` beats compact `YYYYMMDD`. `boul_neutl_fd_20170101_0330.jpg` -> `2017-01-01`; `2017-01-01T03-30_SAMMask.npz` -> `2017-01-01`; `...20170101_0330-SAM_masks.npz` -> `2017-01-01`.
* Only the **date** is compared, never time-of-day. If two files of the same date exist, the first in sorted order wins. Returns `None` if no match; the caller does `np.load(None)` -> exception (no friendly error).

### 5.4 Input list in the loader
Preloader calls the same function; if it returns None the thread dies (3.3/7).

### 5.5 Output `.npz` (written by code, `data_persistence.py:339-364`)
```python
data = {"info": saved_masks,                      # list of annotation dicts (3.2)
        "SAM Detected": detected_chs,             # str, e.g. "3"
        "True CHs": true_chs,                     # str, "" possible
        "All Detected": detected_chs == true_chs, # bool
        "Good Quality": True if all(flag is False ...) else False}   # bool
np.savez_compressed(save_path, **data)
```
Resulting arrays: `info` -> object array shape (n,) of dicts (pickled; `np.asarray(list_of_dicts)`; n=0 gives shape (0,) float64 array), `SAM Detected`/`True CHs` -> 0-d `<U..` string arrays, `All Detected`/`Good Quality` -> 0-d bool arrays. Each info dict has the keys of 3.2; `mask_region` is a dict with `segmentation` (bool HxW original res) and `area`, plus bbox/predicted_iou/point_coords/stability_score/crop_box for unmodified SAM masks (merged/subtracted: only segmentation+area, `area` a numpy int).
Directory `save_dir` is created if missing (`mkdir(parents=True, exist_ok=True)`, flat, no year subfolders).

**Published data [observed]** (`tool_selections/<YYYY>/DATA-boul_neutl_fd_20170101_0330.npz`, 1446 files, 33 KB avg, 80 KB max): keys `info, SAM Detected, True CHs, All Detected, Quality`; `SAM Detected`/`True CHs` are `int64` 0-d; `All Detected` bool; `Quality` is `<U4` 'Good' (1251 files) or 'Bad' (195); info has same dict structure (`id, confidence, polarity` str; `flagged` bool). Downstream code (`chasm_dataset.py:110`) reads `data["Quality"] == "Good"`. **The current GUI would write `Good Quality` instead, which breaks `CHASM1111`.** A port must decide which to emit (recommend: emit `Quality` ('Good'/'Bad') and ints, optionally also `Good Quality`).

### 5.5a Output file naming (`basename.split('.')[0][:-4]` + `.npz`)
Strips the last 4 characters of the stem (assumed to be `HHMM`), keeping the trailing underscore:

| input | output |
|---|---|
| `boul_neutl_fd_20170101_0330.jpg` | `boul_neutl_fd_20170101_.npz` |
| `.../2019/boul_neutl_fd_20190315_1204.jpg` | `boul_neutl_fd_20190315_.npz` (basename only, no year folder) |
| `boul_neutl_fd_20170101_0330.jpeg` | same as above |
| `abc.jpg` | `.npz` (empty stem; `"abc"[:-4]` is `""`) |
| `2017-01-01.png` | `2017-01-.npz`  (breaks for non-HHMM names) |
| `x_20170101_0330.v2.jpg` | `x_20170101_.npz` (name is cut at the first `.`) |
Downstream splits `stem.split("_")[-2]` to get the date, which works for this name (`..._20170101_` -> `[-2]='20170101'`) and for the published `DATA-` name. Published data uses `DATA-<full stem>.npz` instead (differs from code). The same expression is used by `should_skip_current_file`, `file_exists`, `load_annotation`; the loader uses `DATA-{stem}.npz`.

### 5.6 `selection_times.csv`
`<save_dir>/selection_times.csv`, no header, plain `csv.writer` rows `[filename, seconds]`:
* `filename` = **full path string** of the drawing as listed by the dataset (not basename), e.g. `D:\...\drawings\2017\boul_neutl_fd_20170101_0330.jpg`.
* `seconds` = float repr (e.g. `37.1824...`), time from the press of Next (that loaded this drawing) to the save of it. Re-saving the same drawing replaces the value (whole file rewritten each time; read-modify-write, not atomic).
* Caveat: the `row[1]` of existing rows is a str when re-read.
* Because the window-close handler also saves, closing after Next re-saves the current drawing (time then includes idle time). TODO in `app.py:16`: "have app save in JUST .npz format, having the .csv is kind of confusing".

### 5.7 TODOs in the code
* `app.py:16`: save only `.npz` (drop `selection_times.csv`).
* `threaded_image_loader.py:15`: "make this take datasets".
* `threaded_image_loader.py:167`: "make this less brittle" (the skip loop).
* `auto_download_dataset.py:31`: "figure out issue with file paths here, giving errors".
* README CLI TODO list (root): "CHASM tool (takes in Drawings and Segmentations)" etc.

---

## 6. Threading and preloading (`modules/threaded_image_loader.py`)

Purpose: hide the cost of decoding a ~3000x2300 JPEG, `cv2.resize`, `np.load` of a compressed npz with ~100-200 full-res boolean masks (each ~7 MB uncompressed), and `cv2.findContours` for every mask, so Next feels instant.

* One daemon thread, queue size **1** (`ImageManager(... queue_size=1)`). Started after the first synchronous load (`start_loading(scale_factor, idx)`), and restarted by Previous.
* Loop: if queue full, sleep 0.1 s; else under a lock: `next_idx = current_idx+1`; skip while `save_dir/DATA-{stem}.npz` exists (doesn't match the real output name, so never skips; see Q1); skip README; open image, resize with `scale_factor` (from the first loaded image), build `ImageTk.PhotoImage` (**in the worker thread**, not thread-safe in principle), `np.load` matching mask file, filter by area, precompute polygons (same resize/findContours as 4.2, no colors), put package `{idx, file_name, tk_image, scaled_image, polygon_data[{original_mask, polygons}], width, height}` in the queue.
* Only `ZeroDivisionError` is caught; any other exception (IndexError at end of list, `None` mask match, bad image) kills the thread silently (traceback on stdout); the main thread then falls back to synchronous load on the next press.
* `stop_loading`: set flag, `join()`, drain queue (Previous and window close).
* The main thread consumes packages with `get_nowait` (None = none ready).
* A web port does not need threads: prefetch next image + masks (and optionally pre-simplified outlines) in a Web Worker / server prefetch, with the same invalidation on Previous.

---

## 7. Bugs, quirks, ambiguities (faithful-port decisions)

| # | Issue | Evidence | Recommendation |
|---|---|---|---|
| Q1 | Skip/resume naming mismatch: loader uses `DATA-{stem}.npz`, saver and sync-skip use `{name[:-4]}.npz`; so only the first image after launch honours "already annotated", preloaded ones don't | `threaded_image_loader.py:170` vs `data_persistence.py:358`, `image_manager.py:101` | **fix**: one naming function; skip every completed drawing in both paths |
| Q2 | Output name `[:-4]` assumes `HHMM` suffix; yields trailing `_` (`boul_neutl_fd_20170101_.npz`), collisions if two drawings share a date, wrong for other names, drops year folder | `data_persistence.py:358` | **fix?** Use full stem or date key; keep reading both old patterns. Published data uses `DATA-<stem>` |
| Q3 | Output keys differ from published data (`Good Quality` bool vs `Quality` 'Good'/'Bad'; counts as str vs int64) and `chasm_dataset.py` reads `Quality` | 5.5 | **fix**: write `Quality`, ints; include both if compatibility wanted |
| Q4 | "SAM Detected"/"True CHs" saved as strings; `All Detected` is string equality (`"03"`, empty strings) | `data_persistence.py:353` | **fix**: parse to int; `All Detected` = int equality, define empty True CHs as invalid (require it) |
| Q5 | No validation: ID may be empty/duplicate, True CHs may be empty, same mask savable twice; `validate_annotations` unused | grep | **fix?** Require True CHs on save; warn on duplicate ids/masks; keep `validate_annotations` rules (all 5 keys present) |
| Q6 | If no annotations and "No Coronal Holes" unchecked, Next silently writes nothing and moves on (drawing re-appears next session) | `app.py:117-121` | **fix?** prompt; keep "no CH" explicit |
| Q7 | "No Coronal Holes", True CHs, ID, flag, confidence, polarity persist across drawings; `selected_mask`, `clicked_masks`, merge queue (with stale ids) also persist across Next | `app.py:153-210` | **fix**: reset per-drawing state (keep confidence/polarity defaults) |
| Q8 | Previous Drawing: no save, doesn't clear annotations (annotations of the drawing you left are now shown on the previous one and will be saved under the previous drawing's name on Next), no skip, idx can go -1 (wraps to last file) | `app.py:212-223` | **fix**: save-then-load, load existing annotation for already-done drawings (the unused `load_annotation` hints at intent), clamp idx |
| Q9 | Info label is never packed, so invisible | `gui_builder.py:246` | **fix**: show it |
| Q10 | After any click all masks become invisible; only Space brings them back; redraw gives new random colors | `mask_manager.py:94-98` | **keep behaviour as outline-only highlight**; fix? keep other masks faintly visible and stable colours (seeded by index) |
| Q11 | Default selection is the bottom-most (earliest) mask under the cursor, not the visible one; D cycles bottom to top | `mask_manager.py:58-88` | **fix?** pick smallest-area / topmost first; keep D cycling |
| Q12 | D with no prior click raises ZeroDivisionError | `mask_manager.py:87` | **fix** |
| Q13 | Merge queue holds polygon item ids, not mask ids: multi-component masks have several ids; same mask can be queued twice (double pop of indices, corrupting `masks`); Space redraw invalidates ids (KeyError); label shows item id | `mask_manager.py:100-159` | **fix**: queue by mask index/uuid; dedupe by mask |
| Q14 | Merge/subtract result stored with only `segmentation` and `area`; appended to end; empty result becomes invisible but remains | 4.4 | keep fields (consumers read only these), **fix?** reject empty results |
| Q15 | Subtract needs exactly 2 and order = M press order (A minus B); not shown in UI | 4.4 | **keep**, but show order in the queue UI |
| Q16 | `scale_factor` computed from the first image reused for all loader images (all assumed same size); mask file `segmentation` shape must equal drawing shape else resize silently distorts | `threaded_image_loader.py:186` | **fix**: per-image scale; assert shape equality |
| Q17 | Area filter hard-coded 5000..1,000,000 px (full-res), duplicated in two places; not user-configurable | 4.1 | **keep** values (they define the annotator's candidate set), make a single config |
| Q18 | Hit testing and drawing use downscaled nearest-neighbour polygons; external contours only, holes are filled; sub-pixel features lost | 4.2 | **keep** (or hit test on the full-res mask for exactness) |
| Q19 | Thumbnails: only largest contour, fit-to-box; computed from full-res mask each rebuild (slow for many rows) | 4.5 | **keep** look; cache thumbnails |
| Q20 | Selection time: start set after save in Next, so the first drawing's time starts on the first Next; window-close re-save overwrites time with a longer one; CSV stores full path and is rewritten whole each time | 5.6 | **fix?** store basename/key, record time only on first save or accumulate |
| Q21 | Loader thread dies silently on exception; `Queue.Empty` misuse (`stop_loading` references `Queue.Empty` on the class) | `threaded_image_loader.py:145` | n/a for web |
| Q22 | `get_file_by_date` runs regex on the full path (dir names can hijack), compares date only, returns first match, returns None -> `np.load(None)` crash; `folder_utils` missing from the current repo tree | 5.3 | **fix**: match on basename, error message when missing; support all 3 mask naming styles |
| Q23 | File listing includes every file (README.md etc.), `README.md` hack only handles one skip and may index past the end | `image_manager.py:41` | **fix**: filter to `.jpg/.jpeg/.png` |
| Q24 | End of the list: no bound check, IndexError at the final Next | `app.py:163` | **fix**: show "done" state |
| Q25 | Shortcuts are lowercase-only and fire while focus is in entry widgets or on buttons (Space on a focused button also redraws) | `event_handler.py:467` | **fix**: ignore when typing in inputs; accept either case |
| Q26 | Opaque fills hide the drawing under masks; user must click to see the drawing | 4.2 | **fix?** use semi-transparent fill (the README of `sam_mask_dataset` plotting uses alpha 0.4) |
| Q27 | `create_CH_polygon` name suggests saved polygons; nothing polygonal is saved, files contain full-res bool masks (about 7 MB raw each, ~33 KB compressed avg per output file [observed]) | 5.5 | **keep** storing bool masks (that is the dataset contract) |

---

## 8. Sizes

| Quantity | Value |
|---|---|
| Drawing resolution **[observed]** | 3010 x 2296 px RGB JPEG (PDF rendered at scale 4); 1448 drawings (years 2017, 2019, 2022, 2024) in `data/drawings/` |
| Display size | `min(1000/W, 800/H, 1)` = 0.332; canvas about 1000 x 763 |
| Masks per drawing, total **[observed]** | 102-202 in a 25-file sample; example file 147 |
| After 5000-1,000,000 px filter **[observed]** | 39-94 in the sample (mean about 68); example file 60 |
| Mask area range in an example file | 151 to 3,365,696 px |
| One segmentation array | 2296 x 3010 bool = 6.9 MB raw; 60-200 per file means 0.4-1.4 GB raw in RAM per drawing (npz compressed on disk) |
| Saved annotations per drawing **[observed]** | typically 1-4 (published info lengths; example has 3); output npz 33 KB avg, 80 KB max |
| Output files | 1446 of 1448 drawings annotated (2022-03-23 could not be segmented, 2022-08-16 was rotated per `chasm_dataset.py` comments) |

Web-port implication: do not ship raw 2296x3010 masks to the browser. Convert once to RLE or simplified polygons (plus per-mask area) and keep the full-res boolean masks server-side for merge/subtract and final save.
