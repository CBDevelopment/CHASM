---
name: chasm-cli
description: Conventions for adding or changing commands in the `chasm` CLI (Typer, httpx, rich). Use whenever adding a command group, a `chasm <group> <verb>` subcommand, a downloader, or tests for the CLI, so new commands stay consistent with existing ones (zenodo, sam).
---

# chasm CLI conventions

Reference implementations (`sam` and `zenodo` are both package-style domains): `zenodo` (record API, checksums, archives) and `sam` (catalog scraped from a web page, size-only check, interactive menu). Remote GPU work lives in `compute/` + `commands/job.py`/`runpod.py`/`train_remote.py` (see "Remote compute" below). Read one before writing a new group.

## Layout: organise by domain; commands are thin

```
src/chasm/
  cli.py            # registers groups: app.add_typer(<group>.app, name="<group>")
  logging.py
  ui.py             # shared terminal helpers: out/err consoles, fail, warn, safe_text, confirm_or_fail,
                    #   help_when_bare, emit_json, human_size, download_progress
  contract.py       # the JSON contract per command + schemaVersion; backs `chasm schema`
  zenodo/           # acquisition package: records.py (API), download.py, extract.py
  swpc/             # NGDC drawings: listing.py (HTMLParser index scrape, Throttle, User-Agent), download.py (resume, magic-byte check, pypdfium2 PDF->JPG, `swpc` extra)
  jsoc/             # JSOC: plan.py (queries, tolerance rule, light), client.py (JsocClient protocol, lazy `drms` adapter, e-mail check), fetch.py (query -> export -> header inject -> prep.raw.convert_file; `jsoc` extra)
  commands/<group>.py   # typer wrapper ONLY: options, tables, prompts, progress, exit codes
  sam/              # package once a domain has more than one concern
    __init__.py     # re-exports the public names (keep imports stable)
    checkpoints.py  # catalog scrape, download, local checkpoint lookup
    params.py       # MaskParams dataclass: LIGHT, so the CLI can read defaults without torch
    model.py        # resolve_device, build_mask_generator (imports torch: heavy)
    segment.py      # find_images, plan, run (worker pool), save_masks (imports cv2: heavy)
  data/             # dataset classes, e.g. data/swpc.py
  compute/          # remote GPU jobs: backend-neutral core + one subpackage per backend
    spec.py         # JobSpec (argv + resources), VolumeRef
    base.py         # ComputeBackend Protocol, JobState/JobStatus, ComputeError
    jobs.py         # on-volume layout (jobs/<id>/status.json, log.txt, outputs/), new_job_id
    audit.py        # append-only before/after audit log for spending commands, CHASM_HOME
    runpod/         # api.py (REST v2), config.py (env), bootstrap.py (pod script),
                    # volume.py (S3 reader), backend.py (RunpodBackend, merge_status)
  prep/             # training inputs: sdo.py (numpy-only: pyramid, normalization), masks.py (cv2: Hough disk,
                    #   selections -> mask), raw.py (sunpy, `sdo` extra, imported lazily: raw Level-1 FITS -> 512 px FITS), batch.py (plan/run Results), dates.py (derive the 1407/1112/971 day lists, `survey`/`compare`/`write_lists`; header times via `data/fitsheader.py`, no astropy; `commands/prep_dates.py` is registered from `commands/prep.py`); `commands/prep.py` is the thin wrapper
  commands/job.py   # thin provider-neutral `chasm job ...` wrapper over a ComputeBackend
  commands/runpod.py  # `chasm runpod ...`: gpus, volume, upload, ship, setup (Runpod only)
tests/test_<group>.py
skills/chasm/SKILL.md   # agent manual: how to OPERATE the CLI (this file is how to DEVELOP it)
```

- **Domain logic** (dataclasses, exceptions, HTTP, file I/O, models, datasets) lives under `src/chasm/`, never in `commands/`. It must not import typer or rich and must not print. It raises a group-specific error (`ZenodoError`, `SamError`) and uses `log = logging.getLogger(__name__)`.
- **`commands/<group>.py`** only translates between the terminal and the domain layer. It imports domain packages; domain packages never import `commands`.
- **Every domain is a package from the start** (`<group>/__init__.py` re-exporting the public API), even a small one, so the layout is uniform and growth never forces a move. Split by concern (records/catalog, download, extract, model, inference), not by "classes" vs "helpers", and keep each file under ~400 lines. Imports such as `from chasm import sam` must keep working.
- **Heavy dependencies** (torch, segment_anything, anything slow to import) are imported only in the modules that need them (`model.py`, `segment.py`), and a command imports those modules *inside the command function*, so `chasm --help` and light commands stay fast. Put them in an optional dependency group (`uv sync --extra ml`), not in the base dependencies. The command wraps the lazy import in `try/except ImportError` and prints `Missing ML dependencies (<name>). Run: uv sync --extra ml` with exit 1. Add `[[tool.mypy.overrides]]` with `ignore_missing_imports = true` for untyped third-party libs (`segment_anything`, `torchvision.*`) rather than sprinkling `type: ignore`.
- **Tunable parameters** live in a frozen dataclass in a light module (`sam/params.py`), never inside the heavy module, so the command can use its defaults as typer option defaults (`_DEFAULTS = MaskParams()`) without importing torch. The dataclass docstring says where the defaults came from.
- **All dataset I/O lives in `src/chasm/data/` and is shared.** Commands, the GUI backend and worker code never open dataset files or spell file-name rules themselves; they call: `data.names` (`IMAGE_SUFFIXES`, `SAM_*_SUFFIX`, `extract_date`, `get_file_by_date`, `selection_name`, `sam_mask_name`, `find_images`, `sam_output_path`), `data.npz` (`load_npz`/`iter_npz` through the restricted unpickler, atomic `save_npz`; **never** `np.load(allow_pickle=True)` or `pickle`), `data.rle`, and `data.swpc` (`DrawingsDataset`, `SamMaskIndex`, `ToolSelectionStore`, `Study`, `load_sam_masks`). Dataset classes take a root `Path` (the CLI supplies it; never hardcode `./data`) and know nothing about the CLI or any model. Need a new format or rule? Add it to `chasm.data` with tests, then call it. `tests/test_shared_data.py` fails the build if any module outside `chasm/data/` loads pickles/`.npz` directly or redefines the naming literals. Heavy-model modules (`sam/segment.py`) may import `chasm.data` (it is light: numpy and pillow only).
- **Helpers**: private to one module -> `_name` in that module. Shared by two or more groups -> `chasm/ui.py` (terminal) or a domain module; never import one command module from another.
- Register new groups in `cli.py`; add `tests/test_<group>.py`; update `README.md` and `src/CLI.md`.

## Command conventions

- **One verb per action, the same across all groups**: `list` (read-only overview, a rich `Table`, never prompts), `download` (fetch files, including `job download` for job artifacts), `submit`, `status`, `logs`, `cancel`. Don't invent synonyms (`ls`, `pull`, `fetch`, `info`): an agent that has learned `list` should never need `--help` to find the next group's equivalent. If a short alias helps humans, register it `hidden=True` so it is not part of the documented surface. Name the function `list_checkpoints`/`list_files` and register with `@app.command("list")` to avoid shadowing the builtin.
- Options use `Annotated[..., typer.Option(...)]` with short flags: `--out/-o` (dir, `file_okay=False`), `--yes/-y`, `--dry-run/-n`, `--verify/--no-verify`. Default output dirs are relative (`data`, `checkpoints`).
- Positional selectors accept friendly aliases (`vit_b`, `b`, `vit-b`, or file name) and fail with a message listing valid choices.
- **Interactive selection**: when a `download` selector is omitted and both stdin and stdout are a TTY, show an arrow-key menu (`questionary.select`) whose labels include the size and any recommendation. When not a TTY, fail with exit 1 and a hint to name the item or run `list` (never hang waiting for input). Cancelling (Ctrl-C) exits 1 without side effects.
- Keep the picker behind two tiny module-level functions, `_is_interactive()` and `_select(...)`, so tests can monkeypatch them; the real picker is never exercised in tests (CliRunner has no TTY).
- `list` degrades gracefully offline (fallback data, `?` for unknown) and exits 0. `download` exits 1 on failure.
- Confirmation goes through `ui.confirm_or_fail(prompt, yes)`: it prompts on a TTY, and without a TTY it fails fast with `Not a terminal: pass --yes to proceed without a prompt` instead of hanging or printing a bare `Aborted.`. Prompt only when downloading "everything" without names, or for anything that spends money or deletes; always bypassable with `--yes`.
- Docstrings of command functions are the `--help` text: first line imperative, then behaviour notes (resume, skip).
- **Every tunable is a typer option with an env var**: `typer.Option(..., envvar="CHASM_<GROUP>_<NAME>")`, e.g. `CHASM_SAM_POINTS_PER_SIDE`. No magic numbers inside logic modules; add `min=`/`max=` validation. Precedence is the usual one: flag > env var > default.

## Never write into the Zenodo folder

Only `zenodo download` and `hf download` may write into the data folder (default `./data`). Any new command that writes a file (an `--out`, `--dest`, `--save-dir`, a CSV/LaTeX path, a cache dir, a download dir) must:

- default its output to `processed_data/<something>` (never a default starting with `data`; inputs may default to `data/...`);
- call `chasm.ui.guard_output("--out", path, data_dir)` before writing or planning anything (pass the command's own `--data-dir` value if it has one; `./data` and `$CHASM_TRAIN_DATA_DIR` are always checked). It raises a usage error (exit 2). The rule itself lives once in `chasm/data/guard.py` (`ensure_outside_data`, no typer or rich);
- be added to the parametrized case list in `tests/test_data_guard.py`; its source scan fails if an output option gets a `data...` default.

## Batch-processing commands (`process-*`)

Reference: `chasm sam process-swpc`. For commands that turn a directory of inputs into output files:

- Input is a directory argument (with a sensible default such as `data/drawings`); `--recursive/--no-recursive` (default recursive). Outputs go to `--out/-o`, default top-level `processed_data`, and **mirror the input's relative folder layout** (`input/2017/a.png` -> `out/2017/a-SAM_masks.npz`).
- Idempotent: skip items whose output exists unless `--overwrite`; `--dry-run/-n` prints the plan and exits 0. Split planning from running (`plan(...)` returns `(todo, skipped)`) so both are testable.
- Write outputs atomically: write `<name>.part.npz`, then `replace` into place, so a killed run never leaves a truncated file that later gets "skipped".
- A failure on one item is captured as a `Result(image, status, error)` (`status` is `done`/`skipped`/`failed`) and logged; it must not abort the batch. Catch broad `Exception` only at that per-item boundary. After the loop print the failure count and exit 1 if any failed.
- The logic layer yields `Result`s (a generator); the command drives a rich `Progress` (`MofNCompleteColumn`, elapsed, remaining) and prints failures via `progress.console.print`.
- **Parallelism**: `--workers/-j` (default: one per `--device`). `workers == 1` runs in-process (debuggable, no pickling). More uses a `spawn` `ProcessPoolExecutor` (fork + CUDA is unsafe) where each worker builds its own model in the initializer; config passed to workers must be picklable (`WorkerConfig`). `--device/-d` is repeatable (`auto`, `cpu`, `cuda`, `cuda:0`) and devices are assigned to workers round-robin. State honestly in help/docs that every worker holds its own model copy, so this helps multi-GPU or many-core CPU boxes and does not speed up a single GPU.

## Remote compute (`chasm job`, `chasm runpod`, `src/chasm/compute/`)

**Group convention**: provider-neutral job commands live in `chasm job` (`submit|list|status|logs|wait|download|cancel`, plus `--provider`, default `$CHASM_PROVIDER` else `runpod`). Anything specific to one provider lives in `chasm <provider>` (`chasm runpod gpus|volume|upload|ship|setup`). `commands/job.py` reaches a backend only through `compute/providers.py` (`get_backend`), never by importing a provider module.

Reference: `commands/job.py`, `commands/runpod.py`, `compute/runpod/backend.py`. Read these before touching remote execution.

- **A job is an argv plus resources** (`JobSpec`). The compute layer never knows what the command does. SAM masks, training and inference are all ordinary `chasm ...` commands run with `chasm job submit -- <cmd>`. **A new workload adds a command (and its domain code), never compute code.** If a workload seems to need a change in `compute/`, the abstraction is wrong; raise it first.
- **Remote pipelines share `compute/remote_common.py`** (wheel build/ship with the per-job lean extra, `Uploader`, volume layout constants, `lean_spec`). **Remote SAM**: `compute/remote_sam.py` (upload plan, the pod command) + `sam/importer.py` (validate and move masks) + `sam/years.py`; `commands/sam.py` (`process-swpc --remote`, `import`) and `commands/runpod.py` (`upload`, `ship`, `volume list|create`) stay thin. **Remote training**: `compute/remote_train.py` (day-exact upload plan, volume-fit check, GPU proposal and offline price table, pod command) + `train/remote.py` (the lean pod entry, `remote-train` extra: numpy+astropy on the image's torch; resumes from `/workspace/runs/<job>`, never retrains a finished run) + `train/importer.py` (validate, then atomic install) + `commands/train_remote.py` (`train run --remote`, `train import`; `commands/train.py` stays thin). **Predictions and paper-style scoring**: `commands/train_predict.py` (`train predict`, registered by `train.py` right after `eval`) over `train/predict.py` (`ModelPredictor.predict_batch`, `predict_days`: atomic `<date>.npy`, existing kept) and `commands/train_paper.py` (JSON and printing of `eval --threshold search|--per-image-csv|--latex`) over `train/paper.py` (`PaperSearch`: exact, tested against a copy of the authors' `threshold_search.py`; per-image rows, summary, LaTeX; numpy and csv only). A job's id may be fixed up front with `JobSpec.job_id` so a dry run shows the exact command; `--dry-run` of a remote command must not build a backend or touch the network (tests assert it). The volume check reads the volume through the optional `VolumeInspector` protocol (`volume_objects`, `volume_capacity_gb`); chasm never resizes or deletes volume files. Every launch, including `--remote`, goes through `job.launch_job` (cost, killswitch, confirm, audit, `prepare` hook for uploads): never build a second launch path. Spending commands that are not launches (`runpod volume create`) get the same killswitch + audit + `--yes`/`--dry-run` treatment. The S3 API exists only in some datacenters (`runpod/config.S3_DATACENTERS`); refuse others early. A command whose `--json` shape depends on a flag documents it as a contract `variants` entry.
- **Layering**: `compute/{spec,base,jobs}.py` are backend-neutral. `compute/runpod/` holds everything Runpod-specific. `commands/job.py` stays thin and talks to a backend object, never to `httpx` or `boto3`.
- **Fire-and-forget**: `submit` returns a job id immediately and the job runs with the caller's machine off. The pod's main command is the rendered bootstrap script (`bootstrap.py`), and Runpod does NOT stop billing when its command exits (it restarts the container and keeps the pod RUNNING). So the script ends every exit path with an EXIT trap that writes the final status, then deletes its own pod (REST DELETE, then `runpodctl remove pod`, twice, then a `stop` action), and a restarted container that finds a terminal `status.json` does not re-run. Client side, `job status|list|wait|logs` call `watchdog()` (terminate the pod of a finished job, audited) and `chasm job reap` stops any leftovers. A new backend must offer the same guarantee. The lean SAM install (`JobSpec.requirements`, `python3 -m chasm.sam.remote`) must keep `tests/test_remote_entry.py` green: that module may import nothing outside numpy/PIL/cv2/segment_anything/torch. The same holds for `chasm.train.remote` (numpy, astropy, torch; `tests/test_train_remote.py`, 3.12 syntax, no `print`).
- **State lives on the network volume** under `jobs/<job_id>/`: `status.json` (written by the script; format documented in `compute/jobs.py`), `log.txt`, `outputs/`. Status, logs and artifacts are read back **by job id through the volume's S3 API with no pod running** (`volume.py`), and `merge_status` reconciles that with the pod's own state so a killed pod never shows as "running" forever.
- **Where a job writes**: argv placeholders `{output}` (the job's `outputs/` dir), `{job_dir}` and `{mount}` are expanded by the backend. Artifacts go to `{output}` or under `{mount}`; anything on the container disk is lost when the pod exits.
- **Jobs must be resumable.** `--max-hours` kills the job and a pod can be cancelled, so re-running must continue, not restart: skip existing outputs (as `process-swpc` does) and write training checkpoints to the volume.
- **Cost-guard rules** (billing is the user's money):
  - Always show price and worst case (price x `--max-hours`) before launching, then `typer.confirm`; `--yes/-y` skips the prompt and `--dry-run` shows everything and starts nothing. Warn in yellow when no `--max-hours` is set.
  - `--max-hours` (env `CHASM_GPU_MAX_HOURS`) is opt-in and enforced **on the pod** with `timeout` around install + command, so it works with the user's machine off. Never implement a cap that depends on the client staying alive.
  - Never retry pod creation on 5xx (a retry could create a second billable pod); only 429 is retried on create. Reads and deletes may retry 429/5xx with backoff. The pod is named after the job id so a failed create can be checked with `find_pod`.
  - `cancel` terminates the pod; files already on the volume are kept.
- **JSOC e-mail** (`--email` / `CHASM_JSOC_EMAIL`) is treated like a secret: `jsoc.check_email` registers it with `chasm.secrets` before any use, error text never repeats it, and tests use a canary address to assert it never reaches stdout, stderr, JSON or logs. Direct downloaders (`swpc`, `sdo`) are tested only against `respx` / a fake `JsocClient`; say "not tested against the live service" until someone has run them once.
- **Secrets**: the Runpod API key, S3 keys and GitHub token are read from env vars or the user's git-ignored `.env` (the API key may also come from `~/.runpod/config.toml`, as `runpodctl` reads it). Secrets are written ONLY by `chasm runpod setup`, ONLY into `./.env` (or `$CHASM_ENV_FILE`), ONLY after a validated hidden prompt and a confirmation, never anywhere else, never printed. The only writer is `chasm.envfile.write_env` (append-only, keeps newline and spacing style, atomic, refuses a secret when `.env` is not git-ignored, owner-only on POSIX), called from the `chasm runpod setup` wizard (`commands/runpod_wizard.py` + `runpod_session.py`), which prompts with hidden input, validates for real before saving, and `register_secret`s every value as it is entered. `--yes` never supplies or auto-confirms a secret. Every new interactive step must be idempotent, save only after its own success, and have a canary-secret leak test. Never put them in config files, code, tests, `repr`s, exception text or logs (`field(repr=False)`, per-request auth headers, drop the request object from network errors). Forward a local token to the pod with `--pass-env NAME` rather than typing it on the command line, and note that it becomes visible in the pod's environment in the Runpod console.
- **Second backend (Slurm / university HPC)**: implement `ComputeBackend` from `compute/base.py` (`submit`, `status`, `logs`, `cancel`, `list_jobs`, `pull`) in a new `compute/<backend>/` subpackage (it should also satisfy `LaunchBackend`: `config`, `gpu_offers`, `launch`), keep the `status.json` format and the `jobs/<id>/` layout, register it in `compute/providers.py` (`_FACTORIES`), and add a `chasm <backend>` group for its own setup (e.g. `chasm slurm setup`). `commands/job.py` needs no change.
- **Heavy extras**: the Runpod backend needs the `gpu` extra (`boto3`; `uv sync --extra gpu`). `providers.py` imports it lazily inside `_runpod()` (type-only import under `TYPE_CHECKING`) and prints `Missing dependency (<name>). Run: uv sync --extra gpu` with exit 1. boto3 has no stubs: it is in the mypy `ignore_missing_imports` override.
- **Tests**: REST with `respx` (assert exact JSON keys against the Runpod OpenAPI spec, 201 vs 202, pagination, error mapping, retry); S3 with a small fake client class or `botocore.stub.Stubber`; CLI tests inject a fake `ComputeBackend` (monkeypatch `chasm.commands.job.get_backend`) so no network is touched; the bootstrap script is tested by running the rendered script with real bash (Git Bash by absolute path on Windows, `skipif` when bash is missing) against fake commands in `tmp_path`, including failure, timeout and quoting cases. Live behaviour (pod exits to `EXITED` and stops billing, SIGTERM handling, entrypoint override, reading/writing the volume, multi-GPU) can only be verified on a real pod: smoke-test it manually with a cheap pod and a tiny job, and say so rather than claiming it works.

## Output conventions

- **stdout is data, stderr is diagnostics, always.** Use the two consoles from `chasm.ui`: `out` (stdout) for results, tables and progress; `err` (stderr) for every error and warning, via `ui.fail(message)` (prints red to stderr and returns the `typer.Exit(1)` to raise: `raise ui.fail("...") from exc`) and `ui.warn(message)`. Never `console.print("[red]...")` on the stdout console: `cmd > out.txt` must not swallow the error, and `cmd 2>/dev/null` must not hide it from the caller's data. Skips are `[dim]skip: ...[/dim]`, success `[green]...[/green]`, on stdout.
- **Exit codes mean something**: 0 success; 1 the command ran and failed (including a finished job that failed or was cancelled); 2 usage error or "no such thing" (click's usage errors, an unknown job id). Never exit 0 for "I could not find what you asked about".
- **Bare invocation is a help request**: `chasm`, `chasm job`, `chasm runpod`, `chasm sam`, `chasm zenodo` with no arguments print help to stdout and exit 0 (`@app.callback(invoke_without_command=True)` calling `ui.help_when_bare(ctx)`); do not use `no_args_is_help=True`, which exits 2 with the help on stdout (a failing run must leave stdout empty).
- **Third-party text is untrusted.** Anything that came from outside this process (job `status.json` and `log.txt`, pod names, API error messages, GPU catalog ids, file names on a remote volume) goes through `ui.safe_text()` before it is printed: it strips terminal control sequences (an ESC `[2J` in a job log can clear the screen) and escapes rich markup (`[/oops]` in a status detail raises `MarkupError` and `[bold]` restyles output). Log bodies are printed with `markup=False, highlight=False` after stripping. Every new place that prints remote text needs a regression test with injected markup and ANSI.
- Catch specific exceptions only: `(<Group>Error, httpx.HTTPError, OSError)`.
- Downloads use `with download_progress(out) as progress:` from `chasm.ui` (don't rebuild the columns); the logic layer takes `on_progress: Callable[[int], None]` and the command passes `partial(progress.advance, task)`.
- End `list` output with a hint of the matching `download` command.

### The default view answers the question a person asked

- A listing that mixes usable and unusable rows hides the answer: `runpod gpus` must lead with what can be rented, here and now, cheapest first, and put the whole catalog behind `--all`. Filter out rows that cannot be acted on (price 0, availability NONE, placeholder ids) before sorting, otherwise "cheapest first" puts the unrentable rows on top.
- Don't repeat a long common prefix on every row. Print paths relative to the input or output folder, and cap long previews (`--dry-run` shows at most 20 rows then `... and N more`).
- Validate closed vocabularies with an `Enum` option (`--cloud SECURE|COMMUNITY`, case-insensitive), never `if x == "community" else default`: an unknown value must be a usage error, not a silent fallback.
- Examples in `--help` and docs are executable promises: run each one verbatim (with `--dry-run` where it spends money) before committing it.

## The agent contract (every command group)

An AI agent (or a script) operates this CLI as well as a person, so every command that returns information has a machine mode. Reference implementation: `commands/job.py`.

- **`--json`** (output mode only; never reuse the flag for input) on every command that reports data: `list`, `status`, `types`, `submit`, `download` summaries, `process-*` summaries. Env default `CHASM_JSON=1`. With `--json` stdout is exactly one JSON document and nothing else (progress, warnings and errors stay on stderr).
- **Document shape** (built only through `ui.emit_json(command, data, next_steps)`): `{"schemaVersion": 1, "command": "job status", "data": {...}, "nextSteps": ["chasm job download <id>", ...]}`. Field names are defined in `chasm/contract.py` *before* the command is written; changing or removing a field bumps `schemaVersion`. `nextSteps` lists the exact commands an agent can run next, as it would type them.
- **`chasm schema`** prints the whole contract (version, every command, its flags and data fields) as JSON so agents introspect at runtime instead of parsing `--help`. A new command is not done until it is in `contract.py` and `chasm schema`; a test asserts that every registered command appears in the schema.
- **A command that ran and reached a negative verdict says so as data** (`"state": "failed", "exitCode": 1` in the JSON) and also exits non-zero; an invocation that never ran (bad flag, missing argument) leaves stdout empty.
- **Deliberately not adopted yet**: switching to JSON automatically whenever stdout is not a TTY (the `cli-build` recommendation). It would change what every piped call prints (`chasm sam list | less`) and was judged separately from the explicit flag; revisit before adding another group. Record any new decision to skip a `cli-build` rule here with its reason.
- **An agent manual ships with the repo**: `skills/chasm/SKILL.md` (frontmatter `name`, `description`) documents how to operate the CLI (not how to develop it; that is this file). Update it whenever a command, flag, exit code or env var changes.

## Trust ladder for commands with consequences

Grade commands, not the project. Reads and rewritable local writes earn only the conventions above. Commands that spend money or destroy things (`job submit`, `job cancel`, and anything new that launches paid compute or deletes remote data) earn all of:

1. **Confirmation** via `ui.confirm_or_fail`, `--yes` to skip, `--dry-run` that exercises the real path (prices come from the live catalog; output must vary with the inputs, never a canned shape).
2. **Audit log written before the call, finished after it** (`chasm/compute/audit.py`): append-only day-bucketed JSONL under `$CHASM_HOME/state/audit/` (default `~/.chasm`, file mode 0600). `begin()` writes a `pending` record (command, GPU list, max hours, price estimate, env *keys* only, never values) and returns an id; `finish(id, outcome)` appends `launched` (job id, pod id) or `failed` (error). A process killed mid-call leaves a pending record, not silence. Wire every spending or destructive command to it (`submit` and `cancel`) and test with a spy that the call site exists and runs before the network call.
3. **A killswitch the human can pull out of band**: `CHASM_GPU_DISABLE=1` or a file `$CHASM_HOME/DISABLE_GPU` makes `submit` refuse (exit 1, says why). It is consulted on the write path, not just defined; test it.
4. **A hard cost bound that does not depend on the client** (`--max-hours` on the pod) and the price and worst case shown before launch.
5. `CHASM_HOME` is the single override for where this CLI keeps state; tests set it to `tmp_path` in an autouse fixture so no test writes to the real home directory.

A safety feature that is named in `--help` or the docs but never called is worse than none: grep for the call site before saying it exists.

## Download conventions (logic layer)

- `httpx.Client` from a `make_client()` with `follow_redirects=True` and `httpx.Timeout(30.0, read=120.0)`; stream with `CHUNK_SIZE = 1 MiB`.
- Write to `<name>.part`; resume with a `Range` header; handle 206 vs. server ignoring ranges, and 416 as "already complete"; discard a `.part` larger than expected. Atomically `part.replace(target)` only after verification.
- Verify with a checksum when the source publishes a usable one (Zenodo MD5); otherwise verify the byte size against the server `content-length` (S3 multipart ETags are not MD5s).
- Skip files already complete; re-running is always safe.
- **Never hardcode what the remote can tell you.** The catalog of downloadable items must be fetched at run time, like `zenodo` does from its API. If the host forbids listings (the SAM bucket returns AccessDenied), find an authoritative page that links to the files (the SAM GitHub README) and scrape it with a regex in a pure `parse_catalog(text)` function plus a `fetch_catalog(client)` that raises `<Group>Error` when nothing is found. Sizes come from HEAD `content-length`.
- A small built-in `FALLBACK_*` catalog is allowed, but only as a degraded mode: the command layer prints a yellow warning (`Could not fetch ...; using built-in list.`) and carries on. Fallback data holds names/URLs only, not sizes.
- Catalog entries are `frozen` dataclasses with a short CLI `key`, the real `filename`, and a `description` taken from the source. Sort for display (e.g. smallest model first), and attach recommendations in a separate dict keyed by `key`, so new upstream entries show up without code changes.
- Lookup functions take the catalog as an argument (`find_checkpoint(name, catalog)`), never a module global.

## Tests (pytest + respx + typer `CliRunner`)

- Mock all HTTP with `respx.mock(assert_all_called=False)` in a fixture, including the catalog page and a HEAD per item; never hit the network. Any URL a test adds to the catalog needs its own HEAD mock.
- `monkeypatch.setattr` must target the submodule where the name is *used* (`chasm.zenodo.download`), not the package that re-exports it.
- Test `parse_catalog` directly with a sample page including an unrelated foreign link (must be ignored), and test that the CLI reflects the *scraped* catalog rather than built-ins.
- Drive commands via `runner.invoke(app, ["<group>", "<verb>", ...])`; assert `exit_code == 0, result.output`; use `tmp_path` for `--out`.
- Cover at minimum: list output, download + skip-on-rerun (compare GET counts before/after rather than `calls.reset()`), resume (`.part` + 206), unknown name -> exit 1, catalog unreachable -> fallback with warning, no-name non-TTY -> exit 1, menu pick and menu cancel (monkeypatch `_is_interactive`/`_select`).
- Rich wraps long lines in narrow test terminals: assert on short stable substrings, not whole sentences or long URLs.
- Compare GET counts filtered by `request.method == "GET"`; HEAD calls also appear in `respx` call lists.
- Tests for heavy-dependency modules start with `pytest.importorskip("cv2")` (and `torch`), and use a tiny real image written with `cv2.imwrite` into `tmp_path`.
- Don't load real models in unit tests: monkeypatch `chasm.sam.model.build_mask_generator` to return a fake generator whose `generate(rgb)` returns canned mask dicts, and drive `segment.run` / the command with `workers=1`. Cover skip-existing, `--overwrite`, a failing image (-> exit 1, others still written), `--dry-run`, mirrored output layout, and missing-extra / missing-checkpoint messages.
- Spawned worker processes cannot see monkeypatches, so the `workers > 1` path is not unit-tested beyond pure helpers (`assign_devices`); smoke-test it manually with a real checkpoint and a couple of images.

### Tests every command group needs (from the audit)

- Errors and warnings are on **stderr** and stdout stays clean for the same invocation; with `--json`, stdout parses as a single JSON document with the documented `schemaVersion`.
- Bare invocation of the root and each group exits 0 with help; an unknown subcommand exits 2.
- Exit codes: success 0, failed command 1, unknown id/usage 2.
- Injection regression: feed `[/oops] [bold red]x[/bold red]` and `\x1b[2J` through every command that prints remote text; assert no crash and no raw escape in the output.
- Non-TTY confirmation: spending/destructive commands without `--yes` fail fast with the `pass --yes` message.
- Every command appears in `chasm schema`.
- Spending commands: audit record is written before the network call (spy), killswitch blocks launch, `--dry-run` launches nothing and varies with its inputs.

### Using `cli-build` / `cli-audit` with Python

Both skills are written around JS/Node CLIs. Take their **principles** (agent-first contract, stderr/stdout split, trust ladder sized to damage, wire every safety feature, treat remote text as untrusted) and translate the **mechanics**:

| JS/Node idea | Python/chasm equivalent |
|---|---|
| `package.json` `bin`, shebang, bun/npm link, registry drift | `[project.scripts] chasm = "chasm.cli:app"`, `uv sync`, `uv run chasm`; shebang and registry checks are N/A for an unpublished uv project |
| `process.stdout.isTTY` | `sys.stdout.isatty()` (wrapped in `ui` so tests can patch it) |
| `{APP}_HOME` override | `CHASM_HOME` |
| script greps for call sites | pytest + `typer.testing.CliRunner`, plus `grep` for the call site of any safety feature |
| `schema` command | `chasm schema` backed by `chasm/contract.py` |
| a test per rule | `tests/test_cli_contract.py`: parametrised over every registered command (see below) |

The agent-first rules are encoded as **parametrised pytest tests over the live command tree**, not prose: for every leaf command, `--help` exits 0 with no ANSI when piped; errors never appear on stdout; every command is in `chasm schema`; commands with `--json` emit one parseable document; bare invocation of every group exits 0; unknown subcommand exits 2; spending/destructive commands refuse to run without a TTY or `--yes`. Adding a command extends the parametrisation automatically, so a new command cannot skip a rule by being forgotten.

### Running `cli-audit` on this CLI

`.claude/skills/cli-audit/scripts/audit.sh` greps for JS/`package.json` patterns. On a Python CLI it produces false passes and false absences (it called prompts, `--dry-run` and stderr hygiene absent or fine when they were not), reports 0 commands in `coverage.sh`, and skips the packaging checks. Treat it as a prompt for what to look at, not as a verdict. Put `.venv/Scripts` (or `.venv/bin`) on `PATH` so `chasm` resolves, run it, then **verify every absence and every pass by running the command** (`2>/dev/null`, exit codes, bare invocation, injected text) before trusting it. Count the surface by hand and report the exercised ratio. Reports go to `.claude/skills/cli-audit/reports/`; fix in a separate cycle against the report. The standing guard is `tests/test_cli_contract.py`, which runs in the normal pytest gate.

## Quality gate before finishing

```
uv run ruff format src tests && uv run ruff check src/chasm tests
uv run mypy src/chasm tests      # strict
uv run pytest -q
```

(`src/ch_investigation` is legacy scratch code with known lint/type errors; ignore it.) Line length 100. Update `README.md`/`src/CLI.md` when adding a group.
