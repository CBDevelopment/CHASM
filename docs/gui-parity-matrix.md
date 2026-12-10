# CHASM GUI port: parity matrix

Inputs: `docs/gui-port-spec.md` (SPEC), `docs/gui-data-formats.md` (FMT), `docs/gui-port-addendum-date-matching.md` (ADD).
Rule: exact port first; published data format (FMT) beats old code. Dispositions: KEEP (port as is), FIX (port, deviating from old on purpose; see Decisions), NEW-IMPROVEMENT (not in old; section 3), DROP.

Planned layout (names used in the tables):
- Backend (`chasm/gui/`): `app.py` (FastAPI factory, static mount), `api.py` (routes), `session.py` (drawing list, cursor, mask cache), `masks.py` (area filter, polygons, merge/subtract), `store.py` (annotation save/load, JSON copy), `imaging.py` (display JPEG, scale), `config.py` (AreaFilter, defaults); CLI `chasm/commands/gui.py`; data layer `chasm.data.{names,npz,rle,swpc}`.
- Frontend (`web/src/`): `lib/{hit-test,state,keys,thumbnail,colors,validation,api}.ts`, `components/{ImageCanvas,MergePanel,SavedList,Controls,StatusBar,ShortcutLegend,Toast}.tsx`, `app/page.tsx`.
- Tests: backend `tests/test_gui_*.py` (pytest), frontend unit `web/src/**/*.test.ts` (Vitest), end-to-end `web/e2e/*.spec.ts` (Playwright). Written `file::name`.

---

## 1. Decisions needed from you (answer "ok" or "change to X")

**A. Output and resume**
1. Output file/keys: write `tool_selections/<year>/DATA-<drawing stem>.npz` with the published keys (`info`, `SAM Detected`/`True CHs` as int, `All Detected` as int equality, `Quality` 'Good'/'Bad') plus `DATA-<stem>.json`; never write the old `Good Quality`/`<name[:-4]>.npz` form. (Q2, Q3, Q4) Why: downstream `chasm_dataset.py` reads `Quality`; old names collide and drop the year. `ok?`
2. Resume/skip: a drawing counts as done if either `DATA-<stem>.npz` or the legacy `<name[:-4]>.npz` exists; Next skips all done drawings, on every path. (Q1) Why: old behaviour only worked for the first image. `ok?`
3. Selection time: stored in the JSON copy only (accumulated active seconds, re-saves add to it), no `selection_times.csv`, no extra key in the npz. (Q20, TODO app.py:16) Why: npz key set must stay identical to the published one. `ok?`
4. Window close: no auto-save in the browser; instead a "leave page?" prompt when there are unsaved annotations. (SPEC 2 close) Why: `beforeunload` cannot reliably run an async save. `ok?`

**B. Validation and per-drawing state**
5. Save-on-Next rules: True CHs is required (digits, may be 0); "No Coronal Holes" only permits zero annotations; Next with zero annotations and the box unchecked asks "Skip without saving? / Mark no CH" instead of silently passing. (Q4, Q5, Q6) Why: removes `""==""` and silent-skip cases. `ok?`
6. Duplicates: same mask saved twice, empty ID or repeated ID show a warning but are allowed. (Q5) Why: published data may legitimately repeat; hard blocking could stop labelers. `ok?`
7. Per-drawing reset on Next/Previous: No-CH box, True CHs, ID, Flag Bad, selection, merge queue are cleared; Confidence returns to 3 and Polarity to + . Within a drawing none of the fields are reset after Save (as old). (Q7) `ok?`
8. Previous Drawing: save the current one first (same rules as Next), then load the previous one together with its existing annotation if one exists; index clamped at the first drawing; Next at the end shows a "done" state. (Q8, Q24) `ok?`

**C. Selection and rendering**
9. Default pick under the cursor stays bottom-most (earliest) mask with D cycling upward; D with no prior click does nothing. (Q11, Q12) Why: labelers' muscle memory; smallest-first can be a later setting. `ok?` (alternative: smallest-area first)
10. Masks: random fills (50% alpha, user decision overriding the opaque original) at load and after Space, all masks vanish on click, red outline for selection, Space redraws; colours seeded per mask index so Space does not reshuffle. (Q10, Q26) Why: stable colours; the fill is 50% transparent so the drawing stays readable (no slider: IMP-09 dropped). `ok` (user decision: alpha 0.5, no opacity slider)
11. Hit test and drawing on display-scale polygons of external contours (holes filled), not on full-res pixels. (Q18, Q19) `ok?`

**D. Merge and data**
12. Merge/subtract queue keyed by mask id, deduplicated, rejected if the result is empty, shows queue order ("1st minus 2nd" for subtract), cleared on drawing change. Result keeps only `segmentation`+`area` and is not area-filtered. (Q13, Q14, Q15) `ok?`
13. Shortcuts D/M/S/Space accepted in either case and ignored while typing in an input/select; Space on a focused button does not also trigger redraw. (Q25) `ok?`
14. Matching and listing: match drawing to mask file by date on the basename only; if several mask files share a date, prefer the one with the same HH-MM, else first sorted and a warning; no match shows an error naming the drawing; list only `.jpg/.jpeg/.png`; per-image scale; refuse masks whose shape differs from the drawing. (Q16, Q22, Q23) `ok?`
15. One area filter (5000..1,000,000 px, original resolution) in `chasm/gui/config.py`, overridable by CLI flags `--min-area/--max-area`. (Q17) `ok?`

---

## 2. Parity matrix

Test column notation: BE = pytest, FE = Vitest, E2E = Playwright.

### 2.1 Screen and widgets (SPEC 1)

| ID | Area | Old behaviour | Disposition | Implemented in | Tests |
|---|---|---|---|---|---|
| SCR-01 | Window | Title "Synoptic Map Viewer"; 1400x900 x `--scale`; fonts/pixels scaled | KEEP title (page title + header); DROP `--scale` (browser zoom) | `web/src/app/page.tsx`, `layout.tsx` | E2E `screen.spec.ts::page title is Synoptic Map Viewer` |
| SCR-02 | Start state | Blank white canvas 600xmax_height; nothing loads until first Next | KEEP (blank + empty-state hint "Press Next Drawing") | `ImageCanvas.tsx` | E2E `navigation.spec.ts::starts blank until first Next` |
| SCR-03 | Layout | Left frame (canvas on top, merge panel below) and right frame (controls) side by side | KEEP (CSS grid, two columns) | `app/page.tsx` | E2E `screen.spec.ts::two column layout, all widgets visible` |
| SCR-04 | Canvas size | Resized to the scaled image size on each load; image anchored nw (0,0) | KEEP (canvas sized to display JPEG, CSS-fit to viewport, coordinates stay in display px) | `ImageCanvas.tsx`, `lib/hit-test.ts` | FE `hit-test.test.ts::maps client coords to display px under css scaling`; E2E `screen.spec.ts::canvas matches image aspect` |
| SCR-05 | Merge panel | 260x180 lightgray scrolling list; can be pushed off screen by tall image | FIX (always visible, scrolls inside its box) | `MergePanel.tsx` | E2E `screen.spec.ts::merge panel visible with tall image` |
| SCR-06 | Merge row | Lightblue row: 50x50 thumb, label "Mask {id} selected to merge." (id = canvas item id), `-` button | KEEP row anatomy; FIX label shows mask id and queue position (Q13, Q15) | `MergePanel.tsx` | FE `state.test.ts::queue rows carry mask id and order`; E2E `merge.spec.ts::row shows mask id and remove button` |
| SCR-07 | Merge buttons | "Select for Merge" (= M) left, "Merge Selected Masks" right | KEEP | `MergePanel.tsx` | E2E `merge.spec.ts::buttons present and wired` |
| SCR-08 | Title | "Coronal Hole Masks", 20 bold | KEEP | `Controls.tsx` | E2E `screen.spec.ts::controls panel title` |
| SCR-09 | Buttons | "Previous Drawing", "Next Drawing" (width 20) | KEEP | `Controls.tsx` | E2E `navigation.spec.ts::next and previous buttons` |
| SCR-10 | No Coronal Holes | Checkbox, default off, permits zero-annotation save; not reset between drawings | KEEP semantics; FIX reset per drawing (Q7) | `Controls.tsx`, `lib/state.ts` | FE `state.test.ts::no-CH reset on drawing change`; BE `test_gui_store.py::test_no_ch_allows_empty_info` |
| SCR-11 | True CHs | Editable, digits only (`""` or `isdigit`), default empty, not reset | KEEP digits-only; FIX required on save (Q4/Q5), reset per drawing | `Controls.tsx`, `lib/validation.ts` | FE `validation.test.ts::true chs digits only`; E2E `annotate.spec.ts::letters rejected in true chs` |
| SCR-12 | Saved CHs | Readonly, `len(annotations)`, updated on add/remove/clear, saved as "SAM Detected" | KEEP | `Controls.tsx` | FE `state.test.ts::saved count tracks list`; BE `test_gui_store.py::test_sam_detected_equals_info_len` |
| SCR-13 | Placeholder canvas | 100x50 lightgray with blue oval, decorative | DROP | n/a | none |
| SCR-14 | ID | Digits-only entry, stored as string, no emptiness/uniqueness check, not cleared after save | KEEP digits-only string; warn on empty/duplicate (Q5); reset per drawing only | `Controls.tsx`, `lib/validation.ts` | FE `validation.test.ts::id digits only`, `::duplicate id warns` |
| SCR-15 | Confidence | Readonly combobox "1".."4", default "3", string | KEEP (select, string) | `Controls.tsx` | FE `state.test.ts::default confidence 3`; BE `test_gui_store.py::test_confidence_saved_as_str` |
| SCR-16 | Polarity | Readonly combobox "+"/"-", default "+" | KEEP | `Controls.tsx` | FE `state.test.ts::default polarity plus` |
| SCR-17 | Flag Bad | Checkbox (intended toggleable), default 0, stored `bool`, not reset after save | KEEP; reset per drawing only | `Controls.tsx` | E2E `annotate.spec.ts::flag bad toggles and persists after save`; BE `test_gui_store.py::test_flagged_is_bool` |
| SCR-18 | Save button | "Save Coronal Hole" | KEEP | `Controls.tsx` | E2E `annotate.spec.ts::save button adds row` |
| SCR-19 | Info label | Never visible in old (never packed); text "Mask {index} selected: Area={area}", "None", prompt "Click on a mask to select it." | FIX show it (Q9) | `Controls.tsx` | FE `state.test.ts::info text strings`; E2E `selection.spec.ts::info label shows area` |
| SCR-20 | Saved list | Heading "Saved Coronal Holes"; rows: 75x75 blue thumb, `ID: {id}, Polarity: {polarity}, Confidence: {confidence}, Flagged Bad: {flagged}`, `-` delete by index | KEEP exact label text | `SavedList.tsx` | FE `state.test.ts::saved row label format`; E2E `annotate.spec.ts::delete row updates saved count` |
| SCR-21 | Field order | Row0 True CHs/Saved CHs; row1 ID/Confidence/Polarity; Flag Bad below | KEEP order | `Controls.tsx` | E2E `screen.spec.ts::controls order` |
| SCR-22 | Launch options | `--drawings`, `--masks`, `--save-dir`, `--download`, `--max-width`(1000), `--max-height`(800), `--scale`; `__init__` defaults 800/600 differ | KEEP `--drawings --masks --save-dir`; DROP `--download` (use `chasm zenodo download`), `--scale`; replace max sizes by `--display-size`; NEW `--port --host --no-browser --min-area --max-area` | `chasm/commands/gui.py`, `config.py` | BE `test_gui_cli.py::test_options_and_defaults`, `::test_download_flag_absent`, `::test_free_port_zero` |

### 2.2 Keyboard and mouse (SPEC 2)

| ID | Area | Old behaviour | Disposition | Implemented in | Tests |
|---|---|---|---|---|---|
| KEY-01 | Case | Only lowercase `d m s space` fire | FIX accept either case, no modifier combos (Q25) | `lib/keys.ts` | FE `keys.test.ts::uppercase accepted`, `::ctrl combos ignored` |
| KEY-02 | Focus | Root bindings fire even while typing in ID entry | FIX ignore when target is input/select/textarea (Q25) | `lib/keys.ts` | FE `keys.test.ts::ignored in inputs`; E2E `keys.spec.ts::typing d in id field does not cycle` |
| KEY-03 | Space on button | Space on focused button/checkbutton also redraws | FIX buttons consume Space; global redraw only when body focused | `lib/keys.ts` | E2E `keys.spec.ts::space on focused button does not redraw` |
| KEY-04 | Shortcut set | Exactly D, M, S, Space; none for next/prev/save | KEEP (extra shortcuts only as IMP-10) | `lib/keys.ts` | FE `keys.test.ts::mapping table is exactly d m s space` |
| KEY-05 | Absent inputs | No hover, drag, zoom, pan, right-click, Esc | KEEP (zoom/pan only as IMP-07) | `ImageCanvas.tsx` | E2E `selection.spec.ts::right click and drag do nothing` |
| KEY-06 | D / Space / M / S / click wiring | See SEL, MRG rows | KEEP | `lib/keys.ts` | FE `keys.test.ts::dispatches actions` |
| KEY-07 | Window close | Stops loader, saves current drawing if allowed, destroys window | FIX no auto-save; `beforeunload` prompt when unsaved (decision 4) | `app/page.tsx` | E2E `save.spec.ts::beforeunload prompt when unsaved`, `::no prompt when clean` |

### 2.3 Selection and hit testing (SPEC 2 click/D/Space, 3.1, 4.2, 4.3)

| ID | Area | Old behaviour | Disposition | Implemented in | Tests |
|---|---|---|---|---|---|
| SEL-01 | Click reset | Click: `selected_mask=None`; every polygon fill/outline "" width 1 (all masks invisible, image shows) | KEEP | `lib/state.ts`, `ImageCanvas.tsx` | FE `state.test.ts::click hides all masks`; E2E `selection.spec.ts::masks vanish after click` |
| SEL-02 | Candidates | All polygons overlapping the point, bottom-most first; interior counts with empty fill; 1px tolerance; display-scale polygons | KEEP; candidate list deduped by mask id | `lib/hit-test.ts` | FE `hit-test.test.ts::returns candidates bottom first`, `::interior counts when hidden`, `::one mask with two components yields one candidate`, `::point on edge within 1px` |
| SEL-03 | Default pick | `clicked_masks[0]` = bottom-most; `clicked_masks_idx=0` | KEEP (decision 9) | `lib/state.ts` | FE `state.test.ts::click selects bottom-most` |
| SEL-04 | Highlight | Red outline width 2, no fill | KEEP red 2px, plain, identical for every mask (no halo) | `ImageCanvas.tsx` | E2E `selection.spec.ts::selected mask outline is red` (pixel sample) |
| SEL-05 | Info label | `Mask {mask_index} selected: Area={area}` (area = SAM area at original res) | KEEP text; mask_index = index in current mask list | `Controls.tsx` | FE `state.test.ts::info text strings` |
| SEL-06 | Click empty | Selection cleared, label prompt | KEEP | `lib/state.ts` | FE `state.test.ts::click on empty clears selection` |
| SEL-07 | D cycle | reset_selection, `idx=(idx+1)%len`, highlight; starts at 2nd candidate after click; wraps | KEEP | `lib/state.ts` | FE `state.test.ts::d cycles bottom to top and wraps`, `::first d goes to second candidate`; E2E `selection.spec.ts::d cycles overlapping masks` |
| SEL-08 | D with no click | `% 0` ZeroDivisionError traceback | FIX no-op (Q12) | `lib/state.ts` | FE `state.test.ts::d without click is noop` |
| SEL-09 | D with empty list | Label "None" | KEEP | `lib/state.ts` | FE `state.test.ts::d with no candidates shows None` |
| SEL-10 | Space | reset_selection + redraw all masks with new random colours; merge queue untouched | KEEP; colours seeded per mask index (decision 10) | `lib/state.ts`, `lib/colors.ts` | FE `colors.test.ts::stable per index`; `state.test.ts::space keeps merge queue`; E2E `selection.spec.ts::space shows all masks again` |
| SEL-11 | Redraw leak | Old polygons never deleted, stay invisible | DROP (canvas redrawn from state) | `ImageCanvas.tsx` | FE `state.test.ts::redraw replaces not appends` |
| SEL-12 | Multi-component masks | One mask yields one polygon item per external contour, each with its own id | KEEP geometry; id is per mask | `masks.py`, `hit-test.ts` | BE `test_gui_masks.py::test_two_component_mask_two_rings_one_id` |
| SEL-13 | Holes | RETR_EXTERNAL only; holes filled and clickable (Q18) | KEEP | `masks.py::to_polygons` | BE `test_gui_masks.py::test_hole_is_filled`; FE `hit-test.test.ts::point in hole hits mask` |
| SEL-14 | Out-of-range masks | Area outside 5000..1e6 never shown/selectable | KEEP | `masks.py::filter_area` | BE `test_gui_masks.py::test_area_filter_bounds_inclusive` |
| SEL-15 | Selection persistence | `selected_mask` survives Save and Next | KEEP survives Save; FIX cleared on drawing change (Q7) | `lib/state.ts` | FE `state.test.ts::selection survives save`, `::cleared on drawing change` |

### 2.4 Rendering and image scaling (SPEC 4.2, 4.5, 4.6)

| ID | Area | Old behaviour | Disposition | Implemented in | Tests |
|---|---|---|---|---|---|
| RND-01 | Fill | Polygons, fill=outline=random `#rrggbb`, later masks on top | CHANGED by user: fill alpha `MASK_FILL_ALPHA` = 0.5 (was opaque); stable seeded colours (decision 10) | `ImageCanvas.tsx`, `colors.ts` | E2E `render.spec.ts::fills are a 50% blend` (pixel sample) |
| RND-02 | Contour source | Nearest-neighbour resize then RETR_EXTERNAL/CHAIN_APPROX_SIMPLE; canvas px = original / s | KEEP intent; server computes simplified display-scale polygons | `masks.py::to_polygons` | BE `test_gui_masks.py::test_polygons_scaled_to_display`, `::test_polygon_area_close_to_mask_area` |
| RND-03 | Scale factor | `min(maxW/W, maxH/H, 1.0)`, INTER_AREA, never upscale | KEEP rule (display JPEG, long edge cap); FIX per image (Q16) | `imaging.py` | BE `test_gui_imaging.py::test_never_upscales`, `::test_scale_per_image`, `::test_inter_area_used` |
| RND-04 | Coordinate mapping | `x_orig = x_canvas / s`; saved data never holds canvas coords | KEEP (scale returned in API, masks stay full-res server-side) | `api.py`, `imaging.py` | BE `test_gui_api.py::test_drawing_payload_has_scale`; FE `hit-test.test.ts::display to full res roundtrip` |
| RND-05 | Aspect | Drawings differ (3010x2296, 3300x2550) | KEEP no fixed size | `imaging.py` | BE `test_gui_imaging.py::test_varied_sizes` |
| THM-01 | Thumbnail | Largest external contour only, fit-to-box, centred, int-truncated, uniform scale, blue fill+outline width 2; 75x75 (saved), 50x50 (merge) | KEEP look; computed server-side once and cached (Q19); thumbnail point list sent as polygon | `masks.py::thumbnail_polygon`, `lib/thumbnail.ts` | BE `test_gui_masks.py::test_thumbnail_uses_largest_contour`; FE `thumbnail.test.ts::fits box centred`, `::uniform scale` |
| THM-02 | No contour | Prints "No contours found", draws nothing | KEEP (empty thumb) | `lib/thumbnail.ts` | FE `thumbnail.test.ts::empty polygon draws nothing` |
| THM-03 | Never saved | Thumbnail polygon never persisted | KEEP | `store.py` | BE `test_gui_store.py::test_no_polygons_in_npz` |

### 2.5 State machine, navigation, resume (SPEC 3.1, 3.3, 3.4, 5.1, 6)

| ID | Area | Old behaviour | Disposition | Implemented in | Tests |
|---|---|---|---|---|---|
| NAV-01 | First Next | `idx None -> 0` (after skipping done files); synchronous load | KEEP | `session.py::next` | BE `test_gui_session.py::test_first_next_loads_first_undone` |
| NAV-02 | Next order | save current, start timer, load next, clear annotations, rebuild saved list (Saved CHs 0) | KEEP | `session.py`, `lib/state.ts` | BE `test_gui_session.py::test_next_saves_then_advances`; E2E `navigation.spec.ts::next saves and clears list` |
| NAV-03 | Listing | `sorted(str(p) for p in rglob("*") if p.is_file())` over all files (README hack) | FIX filter `.jpg/.jpeg/.png`, same sort (year then name = chronological) (Q23) | `session.py::list_drawings` | BE `test_gui_session.py::test_listing_filters_and_sorts`, `::test_readme_ignored` |
| NAV-04 | Skip done | Skip if `<name[:-4]>.npz` exists; sync path only; loader used `DATA-` name so never skipped (Q1) | FIX one `is_done()` for both names, applied everywhere (decision 2) | `store.py::is_done`, `chasm.data.names` | BE `test_gui_session.py::test_skip_done_new_name`, `::test_skip_done_legacy_name`, `::test_prefetch_path_also_skips` |
| NAV-05 | Resume | Done drawings are not offered again in later sessions; undone ones are | KEEP | `session.py` | E2E `save.spec.ts::restart resumes at first undone` |
| NAV-06 | End of list | IndexError at final Next | FIX "all drawings done" state (Q24) | `session.py`, `ImageCanvas.tsx` | BE `test_gui_session.py::test_next_past_end_returns_done`; E2E `navigation.spec.ts::done state at end` |
| NAV-07 | Previous | stop loader, `idx-=1`, load, no save, no clear, no skip, idx may wrap to -1 | FIX save-then-load, load existing annotation, clamp (decision 8, Q8) | `session.py::previous` | BE `test_gui_session.py::test_previous_saves_current`, `::test_previous_clamps_at_first`, `::test_previous_loads_existing_annotation`; E2E `navigation.spec.ts::previous shows prior annotations` |
| NAV-08 | Previous skip | Previous does not skip already-annotated files | KEEP (going back may revisit done drawings, now with data loaded) | `session.py::previous` | BE `test_gui_session.py::test_previous_does_not_skip_done` |
| NAV-09 | Reset on move | Not reset: selection, clicked list, merge queue, No-CH, True CHs, ID, confidence, polarity, flag | FIX reset per drawing (decision 7, Q7) | `lib/state.ts` | FE `state.test.ts::drawing change resets form`, `::confidence and polarity back to defaults` |
| NAV-10 | Timer | `selection_start_time` set at each Next after the save; first drawing timed from first Next | FIX active-seconds accumulated per drawing (decision 3, Q20) | `store.py`, `lib/state.ts` | BE `test_gui_store.py::test_time_accumulates_on_resave`; FE `state.test.ts::timer pauses when hidden` |
| NAV-11 | Prefetch | One daemon thread, queue size 1, preloads next image/masks/contours; dies silently on error; restarted on Previous | DROP threads; server prefetch of next drawing and invalidation on Previous/jump | `session.py::prefetch` | BE `test_gui_session.py::test_prefetch_next_cached`, `::test_prefetch_invalidated_on_previous`, `::test_prefetch_error_falls_back_to_sync` |
| NAV-12 | Prefetch scale | Loader reuses first image's scale factor for all images | FIX per image (Q16) | `imaging.py` | BE `test_gui_imaging.py::test_scale_per_image` |
| NAV-13 | Drawing identity | Old UI never shows filename | NEW (IMP-02) | `StatusBar.tsx` | see IMP-02 |

### 2.6 Annotation record and lists (SPEC 3.2, 3.5, 3.6)

| ID | Area | Old behaviour | Disposition | Implemented in | Tests |
|---|---|---|---|---|---|
| ANN-01 | Save CH | Selected mask required; append `{mask_region, id, confidence, polarity, flagged}`; refresh list | KEEP | `api.py::add_annotation`, `store.py` | BE `test_gui_api.py::test_add_annotation`; E2E `annotate.spec.ts::save adds row` |
| ANN-02 | No selection | prints "No mask selected", returns | FIX UI message (button disabled + hint) | `Controls.tsx` | E2E `annotate.spec.ts::save without selection is blocked with message`; BE `test_gui_api.py::test_add_annotation_unknown_mask_404` |
| ANN-03 | Field types | id str (may be ""), confidence str "1".."4", polarity "+"/"-", flagged bool | KEEP | `store.py` (pydantic model) | BE `test_gui_store.py::test_annotation_field_types`, `::test_confidence_domain_enforced`, `::test_polarity_domain_enforced` |
| ANN-04 | mask_region | Stores the SAM dict (full-res bool + area, plus bbox/iou/points/stability/crop_box for SAM masks) | KEEP content; browser sends only mask id, server resolves the full-res mask | `api.py`, `store.py` | BE `test_gui_store.py::test_sam_mask_keeps_metadata`, `::test_merged_mask_only_seg_and_area` |
| ANN-05 | Duplicates | Same mask may be saved repeatedly; no uniqueness | FIX allow with warning (decision 6, Q5) | `lib/validation.ts` | FE `validation.test.ts::duplicate mask warns`, `::empty id warns` |
| ANN-06 | Delete row | `-` removes `annotations[idx]` by index, rebuilds list, updates Saved CHs | KEEP | `SavedList.tsx`, `api.py::delete_annotation` | BE `test_gui_api.py::test_delete_annotation_by_index`; E2E `annotate.spec.ts::delete row` |
| ANN-07 | Clear on Next | `clear_annotations()` | KEEP | `session.py` | BE `test_gui_session.py::test_annotations_cleared_on_next` |
| ANN-08 | Required keys | `validate_annotations` (5 keys) is dead code | FIX enforced by schema | `store.py` | BE `test_gui_store.py::test_missing_key_rejected` |
| ANN-09 | True CHs vs SAM Detected | True CHs = typed count; SAM Detected = Saved CHs count | KEEP, as ints | `store.py` | BE `test_gui_store.py::test_counts_are_ints` |
| ANN-10 | Existing annotation | `load_annotation` unused | FIX used by Previous (NAV-07), including entries with `mask_region None` skipped with a warning | `store.py::load`, `chasm.data.npz` | BE `test_gui_store.py::test_load_skips_none_mask_region`, `::test_roundtrip_load` |

### 2.7 Merge and subtract (SPEC 4.4, 3.1 `masks_to_merge`)

| ID | Area | Old behaviour | Disposition | Implemented in | Tests |
|---|---|---|---|---|---|
| MRG-01 | Queue add | `M`/button appends `clicked_masks[idx]` if not already queued; adds row; no-op without candidates; does not change selection | KEEP | `lib/state.ts` | FE `state.test.ts::m adds current candidate`, `::m without candidates noop`, `::m keeps selection` |
| MRG-02 | Queue key | Polygon item ids (multi-component masks have several; same mask queueable twice; Space invalidates ids) | FIX key by mask id, dedupe by mask (Q13, decision 12) | `lib/state.ts` | FE `state.test.ts::queue dedupes by mask`, `::queue survives space`; BE `test_gui_masks.py::test_merge_duplicate_ids_rejected` |
| MRG-03 | Row remove | `-` destroys row and removes id | KEEP | `MergePanel.tsx` | FE `state.test.ts::remove row`; E2E `merge.spec.ts::remove queued row` |
| MRG-04 | Merge | Needs >= 2; boolean OR of full-res masks, in queue order | KEEP | `masks.py::merge`, `api.py` | BE `test_gui_masks.py::test_merge_is_logical_or`, `::test_merge_three_masks`, `::test_merge_needs_two` |
| MRG-05 | Subtract | Needs exactly 2; `m1 & ~m2`, m1 = first queued | KEEP; order shown in UI (Q15) | `masks.py::subtract` | BE `test_gui_masks.py::test_subtract_first_minus_second`, `::test_subtract_needs_exactly_two`, `::test_subtract_order_matters`; E2E `merge.spec.ts::queue shows order` |
| MRG-06 | Post-op state | Queued polygons and masks removed (descending pop), result appended at END with only `segmentation`+`area`, queue cleared | KEEP; result gets new mask id and display polygons | `masks.py`, `session.py` | BE `test_gui_masks.py::test_result_appended_last_with_two_keys`, `::test_operands_removed`, `::test_result_area_is_int` |
| MRG-07 | Post-op UI | reset_selection, redraw all (new colours, merged on top), clear rows, nothing selected | KEEP | `lib/state.ts` | FE `state.test.ts::after merge nothing selected, queue empty`; E2E `merge.spec.ts::merge draws on top and clears rows` |
| MRG-08 | Failure | `Need at least two masks to merge.` / `Can only subtract two masks.` printed only | FIX toast with same wording | `Toast.tsx`, `api.py` | E2E `merge.spec.ts::merge with one mask shows message`, `::subtract with three shows message`; BE `test_gui_api.py::test_merge_errors_422` |
| MRG-09 | Empty result | Area 0 appended, invisible, unselectable | FIX reject with message (Q14) | `masks.py` | BE `test_gui_masks.py::test_empty_result_rejected` |
| MRG-10 | Area filter on result | Result not area-filtered | KEEP | `masks.py` | BE `test_gui_masks.py::test_result_not_area_filtered` |
| MRG-11 | Stale queue | Queue survives Next and is applied on the new image | FIX cleared on drawing change; server rejects ids from another drawing | `session.py`, `lib/state.ts` | BE `test_gui_api.py::test_merge_unknown_id_404`; FE `state.test.ts::queue cleared on drawing change` |
| MRG-12 | Thumbnails in rows | 50x50 from full-res via `create_CH_polygon` | KEEP (THM-01) | `MergePanel.tsx` | E2E `merge.spec.ts::row has thumbnail` |

### 2.8 Saving and output (SPEC 3.3 save rules, 3.6, 5.5, 5.5a, 5.6; FMT output)

| ID | Area | Old behaviour | Disposition | Implemented in | Tests |
|---|---|---|---|---|---|
| SAV-01 | Triggers | Save on Next and on window close | KEEP Next; Previous also saves (NAV-07); close per KEY-07 | `session.py` | BE `test_gui_session.py::test_save_triggers` |
| SAV-02 | Condition | `idx is not None` and (No-CH checked or >= 1 annotation) | KEEP | `store.py::should_save` | BE `test_gui_store.py::test_should_save_matrix` |
| SAV-03 | Silent skip | Neither: nothing written, drawing re-offered later | FIX prompt (decision 5, Q6) | `Controls.tsx`, `api.py` | E2E `save.spec.ts::next with nothing prompts`; BE `test_gui_api.py::test_next_without_data_needs_confirmation` |
| SAV-04 | Counts | `SAM Detected`, `True CHs` saved as strings | FIX ints (Q4, Q3) | `store.py` | BE `test_gui_store.py::test_counts_int64_0d` |
| SAV-05 | All Detected | String equality (`"03"!="3"`, `""==""`) | FIX int equality, True CHs required | `store.py` | BE `test_gui_store.py::test_all_detected_int_equality`, `::test_missing_true_chs_rejected` |
| SAV-06 | Quality | Old: `Good Quality` bool = all not flagged. Published: `Quality` 'Good'/'Bad' | FIX `Quality`; Good iff no annotation flagged (Good when none) | `store.py` | BE `test_gui_store.py::test_quality_good_bad`, `::test_quality_good_when_empty`, `::test_no_good_quality_key` |
| SAV-07 | Key set | published: `info, SAM Detected, True CHs, All Detected, Quality` | KEEP exactly | `store.py` | BE `test_gui_store.py::test_key_set_matches_published`; `::test_sample_schema_equal` (CHASM_SAMPLE_DIR) |
| SAV-08 | info layout | Object array of dicts, shape (n,); n=0 gives (0,) float64 | KEEP whatever the published empty case is (checked against sample) | `store.py` | BE `test_gui_store.py::test_info_layout`, `::test_empty_info_shape` |
| SAV-09 | npz writing | `np.savez_compressed(path, **data)` | KEEP, written through `.part` then replace (atomic) | `store.py` | BE `test_gui_store.py::test_atomic_no_part_left`, `::test_failed_write_keeps_old` |
| SAV-10 | File name/dir | Old `<basename.split('.')[0][:-4]>.npz` flat in save-dir (Q2, 5.5a examples) | FIX `tool_selections/<year>/DATA-<stem>.npz`; dir created if missing | `chasm.data.names::annotation_name`, `store.py` | BE `test_gui_store.py::test_output_name_examples` (all 6 SPEC 5.5a inputs incl. `abc.jpg`, `2017-01-01.png`, `x_20170101_0330.v2.jpg`), `::test_year_dir_created` |
| SAV-11 | Legacy read | Names `<name[:-4]>.npz` and `DATA-<stem>.npz` both exist in the wild | KEEP read of both | `chasm.data.names` | BE `test_gui_store.py::test_reads_legacy_name` |
| SAV-12 | JSON copy | none | NEW (user decision): `DATA-<stem>.json`, masks as RLE `{"size":[H,W],"counts":[...]}`, no full arrays, plus selection seconds | `chasm.data.rle`, `store.py` | BE `test_gui_store.py::test_json_copy_written`, `::test_json_rle_decodes_to_mask`, `::test_json_small` |
| SAV-13 | npz/json consistency | n/a | NEW both describe the same annotations | `store.py` | BE `test_gui_store.py::test_npz_and_json_agree` |
| SAV-14 | Re-save | Overwrites file; time replaced (Q20) | KEEP overwrite; time accumulates (NAV-10) | `store.py` | BE `test_gui_store.py::test_resave_overwrites` |
| SAV-15 | selection_times.csv | `[full path, seconds]`, rewritten whole | DROP (TODO app.py:16) | n/a | BE `test_gui_store.py::test_no_csv_written` |
| SAV-16 | Downstream compat | `chasm_dataset.py` reads `data["Quality"]=="Good"`, `stem.split("_")[-2]` for date | KEEP | `store.py` | BE `test_gui_store.py::test_downstream_reader_contract` |
| SAV-17 | No uniqueness checks | IDs/masks may repeat | KEEP with warning (ANN-05) | `validation.ts` | FE `validation.test.ts::warnings do not block save` |
| SAV-18 | Safe round trip | Old used `allow_pickle=True` | FIX written file loads through restricted loader | `chasm.data.npz` | BE `test_gui_store.py::test_written_file_loads_with_safe_loader` |
| SAV-19 | Feedback | Silent | NEW toast (IMP-04) | `Toast.tsx` | see IMP-04 |
| SAV-20 | Write failure | Unhandled | FIX error surfaced, state kept | `api.py` | BE `test_gui_api.py::test_save_failure_500_message`; E2E `errors.spec.ts::save failure shows toast` |

### 2.9 Data formats and loading (SPEC 4.1, 5.1-5.4, 7 Q16-Q23; FMT; ADD)

| ID | Area | Old behaviour | Disposition | Implemented in | Tests |
|---|---|---|---|---|---|
| DAT-01 | Drawings | RGB JPEG `boul_neutl_fd_YYYYMMDD_HHMM.jpg`, `drawings/<year>/`, sizes vary | KEEP | `imaging.py`, `session.py` | BE `test_gui_imaging.py::test_loads_rgb_jpeg` |
| DAT-02 | Non-RGB images | RGBA/grayscale unhandled | FIX convert to RGB | `imaging.py` | BE `test_gui_imaging.py::test_gray_and_rgba_converted` |
| DAT-03 | Mask file | `.npz` keys `arr_0..arr_n`, each a 0-d object array holding a dict (`segmentation` bool HxW, `area`, `bbox`, `predicted_iou`, `point_coords`, `stability_score`, `crop_box`) | KEEP; loaded only through restricted unpickler | `chasm.data.npz` | BE `test_gui_masks.py::test_load_published_layout`, `::test_keys_sorted_numerically` |
| DAT-04 | Safe load | `np.load(allow_pickle=True)` | FIX restricted unpickler; hostile pickle refused | `chasm.data.npz` | BE `test_gui_masks.py::test_hostile_pickle_refused`, `::test_allowed_numpy_reconstruct_ok` |
| DAT-05 | Area filter | `min<=area<=max`, default 5000..1,000,000, duplicated in two places; uses stored `area` not recomputed | KEEP values, one config (decision 15, Q17) | `config.py::AreaFilter`, `masks.py` | BE `test_gui_masks.py::test_default_bounds`, `::test_uses_stored_area`, `::test_cli_override` |
| DAT-06 | Mask order | zip member order = SAM generation order; later = on top | KEEP | `masks.py` | BE `test_gui_masks.py::test_order_preserved` |
| DAT-07 | Shape check | mismatch silently distorts via resize | FIX error naming drawing and shapes (Q16) | `masks.py` | BE `test_gui_masks.py::test_shape_mismatch_rejected` |
| DAT-08 | Mask name styles | `2017-01-01T03-30_SAMMask.npz`, `<stem>-SAM_masks.npz`, `<stem>-masks.npz` | KEEP all three | `chasm.data.names`, `swpc` | BE `test_gui_matching.py::test_three_name_styles` |
| DAT-09 | extract_date | First `YYYY-MM-DD`, else first 8-digit run as YYYYMMDD; dash beats compact even if later; none gives None | KEEP rules | `chasm.data.names::extract_date` | BE `test_gui_matching.py::test_dash_beats_compact`, `::test_compact_date`, `::test_no_date_none` |
| DAT-10 | Non-validating | `12345678` -> `1234-56-78`; 8-digit run inside longer number matches | FIX reject impossible dates (keeps real files matching) | `chasm.data.names` | BE `test_gui_matching.py::test_impossible_date_rejected` |
| DAT-11 | Matched on | Full path string (directory names can hijack) (Q22) | FIX basename only | `chasm.data.names` | BE `test_gui_matching.py::test_dir_name_does_not_hijack` |
| DAT-12 | Matching rule | Date only, first in sorted order wins (ADD: list/dir order) | KEEP date-only; FIX tie: same HH-MM preferred, else first sorted + warning (decision 14) | `chasm.data.names::match_by_date` | BE `test_gui_matching.py::test_tie_prefers_same_time`, `::test_tie_first_sorted_with_warning`, `::test_time_not_required` |
| DAT-13 | No match | `np.load(None)` crash | FIX clear error and UI message, drawing still viewable without masks? No: shown as error, Next continues | `session.py`, `api.py` | BE `test_gui_matching.py::test_no_match_error_message`; E2E `errors.spec.ts::missing mask file shows error and next works` |
| DAT-14 | Annotation name | `DATA-<stem>.npz`, matched by date to drawing/mask | KEEP | `chasm.data.names` | BE `test_gui_matching.py::test_annotation_by_date` |
| DAT-15 | Published `None` mask_region | 2 files (`20240105_1015`, `20240124_0557`) have an info entry with `None` | FIX skip/report on load | `store.py::load` | BE `test_gui_store.py::test_load_none_entry_reported` (needs sample, else synthetic) |
| DAT-16 | Memory | 60-200 masks x 7 MB; whole drawing decoded | FIX decode only filtered masks, LRU of 2 drawings server-side | `session.py` | BE `test_gui_session.py::test_mask_cache_lru`, `::test_only_filtered_masks_kept` |
| DAT-17 | Transport | n/a (Tk drew in-process) | NEW per FMT: display JPEG, per-mask polygons + `area, predicted_iou, bbox, maskId`; full-res stays server-side | `api.py` | BE `test_gui_api.py::test_drawing_payload_shape`, `::test_no_bitmap_in_payload` |
| DAT-18 | maskId | n/a | NEW stable id per mask for a drawing, new id for merge results | `session.py` | BE `test_gui_session.py::test_mask_ids_stable_per_drawing` |
| DAT-19 | Metadata kept | SAM masks keep bbox/iou/etc; merged only seg+area | KEEP | `store.py` | BE `test_gui_store.py::test_sam_mask_keeps_metadata` |
| DAT-20 | Year folders | `drawings/<year>/...` | KEEP | `session.py` | BE `test_gui_session.py::test_year_folders_traversed` |
| DAT-21 | `--download` | Auto-download dataset | DROP (use `chasm zenodo download`) | n/a | BE `test_gui_cli.py::test_download_flag_absent` |
| DAT-22 | Real data | n/a | NEW optional real-sample verification | `tests/test_gui_sample.py` | BE `test_gui_sample.py::test_real_masks_load_filter_polygons` (CHASM_SAMPLE_DIR) |
| DAT-23 | Quirk files | 2022-03-23 no segmentation, 2022-08-16 rotated (note) | KEEP no special handling (tolerate missing mask via DAT-13) | `session.py` | covered by DAT-13 |

### 2.10 Error cases and remaining quirks (SPEC 7)

| ID | Area | Old behaviour | Disposition | Implemented in | Tests |
|---|---|---|---|---|---|
| ERR-01 | Corrupt image | Exception | FIX error message, Next continues | `api.py` | BE `test_gui_api.py::test_corrupt_image_error`; E2E `errors.spec.ts::corrupt drawing shows error` |
| ERR-02 | Server unreachable | n/a | NEW toast and retry | `lib/api.ts`, `Toast.tsx` | E2E `errors.spec.ts::server down shows toast` |
| ERR-03 | Loader thread death / Queue.Empty misuse (Q21) | silent | n/a for web | n/a | covered by NAV-11 |
| ERR-04 | `create_CH_polygon` name misleading (Q27) | stores full-res bool masks | KEEP bool masks | `store.py` | BE `test_gui_store.py::test_segmentation_is_bool_full_res` |
| ERR-05 | Hit-test geometry (Q18) | display-scale polygons | KEEP | `hit-test.ts` | FE `hit-test.test.ts::display scale polygons` |
| ERR-06 | Unknown/duplicate mask id in API | n/a | NEW 404/422 | `api.py` | BE `test_gui_api.py::test_unknown_mask_404` |
| ERR-07 | Invalid annotation values | accepted | FIX server validates domains | `store.py` | BE `test_gui_store.py::test_invalid_values_rejected` |
| ERR-08 | Concurrent tabs | n/a | NEW single-session lock message | `app.py` | BE `test_gui_api.py::test_second_session_warned` |
| ERR-09 | Static bundle missing | n/a | NEW clear message on `chasm gui` | `chasm/commands/gui.py` | BE `test_gui_cli.py::test_missing_static_bundle_message` |

---

## 3. NEW-IMPROVEMENT items (small UI upgrades; tracked separately, not part of parity)

| ID | Improvement | Rationale | Cost | Test |
|---|---|---|---|---|
| IMP-01 | Visible keyboard-shortcut legend (D, M, S, Space) | Old had no on-screen hints | cheap | E2E `improvements.spec.ts::legend lists four shortcuts` |
| IMP-02 | Status bar: "k of N", file name, saved/unsaved dot | Old never showed filename or progress | cheap | FE `state.test.ts::progress k of n`; E2E `improvements.spec.ts::status bar` |
| IMP-03 | Saved-list row click highlights its mask on the canvas | Verify which mask a row refers to (list and delete already exist, see SCR-20) | cheap | E2E `improvements.spec.ts::row click highlights mask` |
| IMP-04 | Toast on save/delete/merge | Silent success in old | cheap | E2E `improvements.spec.ts::toast on save` |
| IMP-05 | DROPPED: selected outline has no halo (user decision); plain red 2px, identical for every mask | A mask-colour-dependent halo made some outlines look thick and others thin | n/a | E2E `improvements.spec.ts::IMP-05 overlay holds only red pixels`; FE `colors.test.ts` (identical stroke for light and dark fill) |
| IMP-06 | Confirm before discarding unsaved selections (leaving with an active selection/merge queue or unsaved annotations) | Old silently lost them | cheap | E2E `improvements.spec.ts::confirm on discard` |
| IMP-07 | Zoom and pan (wheel, drag, reset) | Small holes are hard to click at 0.33 scale | larger | FE `hit-test.test.ts::transform inverse under zoom`; E2E `improvements.spec.ts::zoom then click selects correct mask` |
| IMP-08 | Dark theme (follows system, toggle) | Long labeling sessions | cheap | E2E `improvements.spec.ts::dark theme toggle` |
| IMP-09 | ~~Mask opacity slider~~ DROPPED by user decision: masks are always 50% fill, no slider in either mode | Old opaque fill hides the drawing (Q26) | cheap | E2E `render.spec.ts` asserts no slider and the 50% blend |
| IMP-10 | Shortcuts for Next/Previous/Save (e.g. N, P, Enter) | Old needed the mouse | cheap | FE `keys.test.ts::nav shortcuts`; E2E `improvements.spec.ts::keyboard next` |
| IMP-11 | Undo last merge/subtract | Merge is destructive to the mask list | larger | BE `test_gui_masks.py::test_undo_restores_operands`; E2E `improvements.spec.ts::undo merge` |

---

## 4. Test strategy

**Layers**
- Backend pytest (`tests/test_gui_*.py`, FastAPI `TestClient`, no browser): everything that touches pixels or files. Area filter, polygons, merge/subtract, scale, date matching (`test_gui_matching.py`), safe loading, annotation save/load, key set and dtypes of the npz, JSON/RLE copy, atomic writes, session navigation/skip/prefetch, API status codes, CLI options.
- Frontend Vitest (`web/src/**/*.test.ts`, jsdom, no canvas pixels): pure logic. `hit-test.ts` (point in polygon, bottom-first candidates, 1px tolerance, zoom transform), `state.ts` reducer (click/D/Space/M/reset rules, per-drawing reset, info strings), `keys.ts` (case, input focus, dispatch table), `validation.ts`, `thumbnail.ts`, `colors.ts`. These carry the full state-machine parity (SEL-*, MRG-01..03/07, NAV-09).
- Playwright (`web/e2e/*.spec.ts`): what needs a real browser plus real server: rendering, real focus/keyboard semantics, layout, full save round trip.

**Fixtures** (`tests/gui_fixtures.py`, exposed through `tests/conftest.py`)
- `make_gui_dataset(root, n=3, size=(300, 200))` writes `drawings/<year>/boul_neutl_fd_YYYYMMDD_HHMM.jpg`, `sam_masks/<year>/YYYY-MM-DDTHH-MM_SAMMask.npz` in the published layout (`np.savez_compressed(path, *masks)`, each element a dict stored as 0-d object array with the 7 keys and bool `segmentation` of `(H, W)`), and an empty `tool_selections/`.
- Synthetic masks designed per behaviour: large background mask; nested mask; two overlapping masks (for D cycling); a two-component mask; a mask with a hole; a mask below and one above the area bounds (fixtures use `AreaFilter(min, max)` overrides that sit between the tiny shapes; default bounds tested on `AreaFilter` directly); an empty-after-subtract pair; a tie date pair (two mask files same date, different HH-MM); a PNG and an RGBA drawing; a drawing with no mask file.
- Pre-made annotation file in the published layout for Previous/resume tests, including an entry with `mask_region None`, and a hostile pickle `.npz` (calls `os.system` marker) for DAT-04.
- Optional real sample: env `CHASM_SAMPLE_DIR` pointing at an extracted Zenodo subset (`drawings/`, `sam_masks/`, `tool_selections/`); `tests/test_gui_sample.py` and the `::test_sample_*` cases are `skipif` unset. They check the real masks load and filter to 39-94, schema equality with published annotations, and that our output reads in the same code as `chasm_dataset.py`.

**Playwright against `chasm gui`**
- `web/e2e/global-setup.ts` runs `python tests/make_gui_fixture.py <tmp>` (3 drawings, tiny, deterministic), picks a free port with Node `net.createServer().listen(0)`, spawns `uv run chasm gui --drawings ... --masks ... --save-dir ... --port <p> --no-browser`, waits for `GET /api/health`, tears down after the run. One server per spec file (own temp copy) so file-system assertions are isolated.
- Requires the static export built into the Python package (`npm run build` writes `src/chasm/gui/static/`); the test run fails fast with the ERR-09 message if missing.
- Canvas interactions use fixed display size in the fixture, with click points computed from the known mask geometry in the fixture manifest (`fixture.json`). Pixel assertions use `page.screenshot` clip + sampling, not screenshots diffs.

**Only testable end-to-end**
- Real keyboard focus rules (KEY-02, KEY-03): typing in the ID field, Space on a focused button.
- Rendering parity: opaque fills at load, all masks vanish after click, red outline visible, mask redraw after Space (RND-01, SEL-01, SEL-04, SEL-10, IMP-05, IMP-09).
- Layout (SCR-03, SCR-05) and canvas-to-client coordinate mapping under CSS scaling and zoom (SCR-04, IMP-07).
- `beforeunload` behaviour (KEY-07), browser-native confirm (IMP-06), toasts (IMP-04), theme (IMP-08).
- Whole flow load, select, merge, annotate, save, restart, resume, previous: files on disk read back with Python (SAV-*, NAV-05, NAV-07) after the browser acted.
- Static export served by FastAPI (SPA routes, asset paths) and server-down handling (ERR-02).

---

## 5. Self-check: SPEC sections to covering IDs

| SPEC section | Covered by |
|---|---|
| Framing facts (1-4: missing folder_utils, stores full-res mask, output differs, dead `validate_annotations`) | DAT-09..12, THM-03, SAV-06/07/10, ANN-08 |
| 1 Screen (window, left frame, right frame, grid, CLI args) | SCR-01..22 |
| 1.1 canvas / merge list / merge row / buttons | SCR-04..07, MRG-12 |
| 1.2 right-frame widgets, info label, saved list, row grid | SCR-08..21 |
| 2 Keyboard and mouse (all rows, Space/D/M/S, buttons, close, absent events) | KEY-01..07, SEL-01..11, MRG-01..03, ANN-06 |
| 3.1 State fields | SEL-*, MRG-02, NAV-09, NAV-10, DAT-18 |
| 3.2 Annotation record | ANN-01..05, ANN-08 |
| 3.3 Saving rules, Next sequence, skip, not reset | SAV-01..03, NAV-01..04, NAV-09, NAV-10 |
| 3.4 Previous | NAV-07, NAV-08 |
| 3.5 Save Coronal Hole | ANN-01, ANN-02, SEL-15 |
| 3.6 True CHs / SAM Detected / All Detected / Good Quality | ANN-09, SAV-04..06 |
| 4.1 Loading and filtering | DAT-03..06 |
| 4.2 Drawing | RND-01, RND-02, SEL-11..13 |
| 4.3 Hit testing and ordering | SEL-02, SEL-03, SEL-07, ERR-05 |
| 4.4 Merge and subtract | MRG-01..12 |
| 4.5 Thumbnails | THM-01..03 |
| 4.6 Image scaling | RND-03..05, NAV-12 |
| 5.1 Input drawings | DAT-01, DAT-02, NAV-03, DAT-20 |
| 5.2 SAM mask files | DAT-03, DAT-04, DAT-08, DAT-19 |
| 5.3 Date matching (and ADD) | DAT-08..14 |
| 5.4 Loader input list | NAV-11, DAT-13 |
| 5.5 / 5.5a Output npz and naming | SAV-04..11, SAV-14, SAV-16, SAV-18 |
| 5.6 selection_times.csv | NAV-10, SAV-15 |
| 5.7 TODOs | SAV-15 (app.py:16), DAT-21 (download), NAV-11, NAV-12 (loader TODOs) |
| 6 Threading and preloading | NAV-11, NAV-12, ERR-03 |
| 7 Q1 | NAV-04 |
| 7 Q2 | SAV-10 |
| 7 Q3 | SAV-06, SAV-07 |
| 7 Q4 | SAV-04, SAV-05, SCR-11 |
| 7 Q5 | ANN-05, SCR-14, SAV-17 |
| 7 Q6 | SAV-03 |
| 7 Q7 | NAV-09, SCR-10, SEL-15, MRG-11 |
| 7 Q8 | NAV-07 |
| 7 Q9 | SCR-19 |
| 7 Q10 | SEL-01, SEL-10, RND-01 |
| 7 Q11 | SEL-03 |
| 7 Q12 | SEL-08 |
| 7 Q13 | MRG-02, SCR-06 |
| 7 Q14 | MRG-06, MRG-09 |
| 7 Q15 | MRG-05, SCR-06 |
| 7 Q16 | RND-03, NAV-12, DAT-07 |
| 7 Q17 | DAT-05 |
| 7 Q18 | SEL-13, ERR-05 |
| 7 Q19 | THM-01 |
| 7 Q20 | NAV-10, SAV-14, SAV-15 |
| 7 Q21 | ERR-03 |
| 7 Q22 | DAT-11, DAT-12, DAT-13 |
| 7 Q23 | NAV-03 |
| 7 Q24 | NAV-06 |
| 7 Q25 | KEY-01..03 |
| 7 Q26 | RND-01, IMP-09 |
| 7 Q27 | ERR-04, THM-03 |
| 8 Sizes | DAT-01, DAT-05, DAT-16, RND-05 |
| FMT: folders, drawings, masks, annotations, quirks (None mask_region), safe loading, output, transport | DAT-01..23, SAV-07..13, ANN-10 |
