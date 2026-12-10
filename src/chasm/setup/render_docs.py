"""Render `docs/runpod-setup.md` from `steps.STEPS`.

    python -m chasm.setup.render_docs          # rewrite docs/runpod-setup.md
    python -m chasm.setup.render_docs --check  # exit 1 if the file is out of date

`tests/test_setup_docs.py` fails when the committed file differs from `render()`.
"""

import sys
from pathlib import Path

from chasm.setup.steps import DEFAULT_DATACENTER, STEPS, VOLUME_GB

DOC_PATH = Path(__file__).resolve().parents[3] / "docs" / "runpod-setup.md"

SMOKE_TEST = (
    "chasm train run --dataset 1112 --remote --max-hours 0.5 --limit 16 --max-resolution 64 "
    "--dry-run"
)

TRAINING_SECTION = [
    "## Training the detector on Runpod",
    "",
    "`chasm train run --remote` trains CHASM-SWPC on a rented GPU instead of this machine. It "
    "uploads only the files the run reads (the 8 maps of each training day and the masks), "
    "launches a detached job that deletes its own pod when it ends or when `--max-hours` runs "
    "out, and prints a job id. `chasm train import <job> --out DIR` brings the finished model "
    "home after checking it.",
    "",
    "**Cost (an estimate, not a measurement).** The whole paper schedule on the 1112 variant is "
    "estimated at 3-8 GPU-hours from FLOP counts; on a 24 GB class GPU (RTX A5000, 4090, A40) "
    "that is a few dollars, up to about $10 at the high end. Nothing has been measured on a "
    "GPU yet: the smoke test below is how to measure it. The price is always shown before you "
    "confirm, together with the worst case (price x `--max-hours`). The default GPU is the "
    "cheapest 24 GB class GPU in stock in your volume's datacenter; `--gpu` overrides it.",
    "",
    "**What the volume has to hold (the sizing decision).** The 10 GB volume already holds about "
    "2.57 GB (the SAM `vit_h` checkpoint), 0.16 GB of drawings and small files. A full 1112 run "
    "reads 807 train days (111 more are raw 4096 px maps and are left out unless you convert "
    "them: `--extra-aia-dir`), which is about 2.05 GB of data, plus up to 1.88 GB of "
    "checkpoints and the final model (a stage checkpoint with optimizer state is 805 MB, only "
    "the latest is kept but the old one stays while the new is written; the final model is 268 "
    "MB) and 0.15 GB of margin: about 4.1 GB needed against about 7.3 GB free, so it fits "
    "without changing the volume. `chasm train run --remote` measures the volume before it "
    "uploads anything and refuses, with these options, when a run does not fit. chasm never "
    "resizes or deletes anything on the volume:",
    "",
    "- Run less: `--limit N` uploads and trains only N evenly spread days.",
    "- Free space yourself: for example the SAM checkpoint (2.57 GB; the next SAM job downloads "
    "it again).",
    "- A bigger volume: volumes cannot be resized in place; create a larger one "
    "(`chasm runpod volume create --name chasm --size 20 --datacenter EU-RO-1 --dry-run` shows "
    "the cost, about $0.70 a month more for 20 GB) and set `CHASM_RUNPOD_VOLUME_ID` to it.",
    "",
    "**What you approve.** Per run: uploading the files shown in the plan to your volume (no "
    "extra charge beyond the volume you already pay for), and one pod for at most `--max-hours` "
    "at the worst case shown. The upload plan, the volume check, the job id and the exact pod "
    "command are all visible first with `--dry-run`, which does not contact Runpod at all.",
    "",
    "**Smoke test first** (half an hour at most, 16 days, up to 64 px):",
    "",
    "```",
    SMOKE_TEST,
    "```",
    "",
    "Look at the plan, then run the same command without `--dry-run`, and follow it with "
    "`chasm job wait <job>`. Bring the model home with `chasm train import <job> --out "
    "processed_data/train_runs/<job>` and score it with `chasm train eval --model "
    "processed_data/train_runs/<job>/final_model.pt`. Check afterwards that nothing is left "
    "running: `chasm job reap --dry-run`. For the full schedule use `--max-hours 10` and no "
    "`--limit`/`--max-resolution`. A run that stops at `--max-hours` leaves its checkpoint on the "
    "volume (805 MB) in `runs/<job>`; a restarted container resumes from the last finished stage "
    "and never retrains a finished run.",
    "",
]

FIRST_TEST = "chasm sam process-swpc data/drawings --remote --year 2017 --limit 3 --dry-run"
REAL_TEST = "chasm sam process-swpc data/drawings --remote --year 2017 --limit 3 --max-hours 1"

TROUBLESHOOTING = (
    (
        "`Runpod rejected the API key`",
        "Create a new key in the console's Settings page; keys are shown once.",
    ),
    ("`credit balance is $0.00`", "Add credit in the console's Billing page."),
    (
        "`has no S3 API`",
        f"Make a new volume in a datacenter with S3 (for example {DEFAULT_DATACENTER}); "
        "volumes cannot move.",
    ),
    (
        "`the volume rejected the S3 keys`",
        "Create a new S3 key pair (Credentials > S3 API keys) while signed in to the account "
        "that owns the volume.",
    ),
    (
        "`no network volume with id ...`",
        "Run `chasm runpod volume list` and copy the id into `CHASM_RUNPOD_VOLUME_ID`.",
    ),
    ("No GPU available", "Run `chasm runpod gpus` and list more GPU ids in `CHASM_GPU_TYPES`."),
    (
        "A job seems stuck",
        "`chasm job logs <job>`, then `chasm job cancel <job>` if needed. "
        "`chasm job reap --dry-run` lists any pod still running for a finished job.",
    ),
)


def render() -> str:
    out: list[str] = [
        "# Running SAM on Runpod: first-time setup",
        "",
        "<!-- Generated by `python -m chasm.setup.render_docs` from src/chasm/setup/steps.py. "
        "Do not edit by hand. -->",
        "",
        "## What Runpod is",
        "",
        "Runpod rents GPU machines by the second. `chasm` starts one, runs the SAM segmentation "
        "on your drawings there, saves the masks on a small network volume, and shuts the "
        "machine down. You then import the masks back into your project with `chasm sam import`.",
        "",
        "## What it costs",
        "",
        "- GPU time is billed per second only while a job runs (typically a dollar or two per "
        "year of drawings; measure with the small test below).",
        f"- The {VOLUME_GB} GB network volume costs about $0.07 per GB-month "
        f"(roughly ${0.07 * VOLUME_GB:.2f} a month, an estimate) for as long as it exists.",
        "- Credit is prepaid, and `--max-hours` stops a job after a set time.",
        "",
        "## Setup steps",
        "",
        "`chasm runpod setup` checks these and tells you the next one. Without a terminal (or "
        "with `--json`, `--no-input`) it is read-only: it prints the checklist and exits 0 when "
        "ready, 1 when something is unmet. Keys live in your shell or a git-ignored `.env` file "
        "(copy `.env.example`), and real environment variables win over the file.",
        "",
        "In a terminal it is a wizard instead: it does each unmet step with you, asking only "
        'what it cannot find out itself (see "The setup wizard" below).',
        "",
    ]
    for number, step in enumerate(STEPS, start=1):
        optional = "" if step.required else " (optional)"
        who = "you, in the Runpod console or your `.env`" if step.requires == "human" else "chasm"
        out += [
            f"### {number}. {step.title}{optional}",
            "",
            f"Step id: `{step.id}`. Done by: {who}.",
            "",
        ]
        out += [step.instructions, ""]
        if step.interactive:
            out += [f"In the wizard: {step.interactive}", ""]
        if step.fix_command:
            out += ["```", step.fix_command, "```", ""]
        if step.cost_note:
            out += [f"Cost: {step.cost_note}", ""]
    out += [
        "## The setup wizard",
        "",
        "Run `chasm runpod setup` in a terminal. It works through the steps in this order, "
        "skips what is already fine, and can be re-run any time: `api_key`, `account`, "
        "`volume` (with `datacenter`), `s3_keys` (with `s3_access`), `gpu_types`, `limits`. "
        "`--yes` accepts the default answer to every non-secret question; `--no-open` prints "
        "URLs instead of opening a browser; `--no-input` (or `CHASM_NO_INPUT=1`) turns the "
        "wizard off. Ctrl+C stops it cleanly: each step saves only after it succeeded.",
        "",
        "**What it writes, and the one rule about secrets.** Secrets are written ONLY by "
        "`chasm runpod setup`, ONLY into `./.env` (or the file named by `$CHASM_ENV_FILE`), "
        "ONLY after you typed them into a hidden prompt, chasm checked them with Runpod, and "
        "you confirmed, and never anywhere else and never printed. The wizard refuses to write "
        "a secret into a `.env` that git does not ignore (it offers to add it to `.gitignore`). "
        "It only appends settings that are missing, keeps your line endings and spacing, never "
        "reorders or deletes lines, and asks before changing a value that already differs "
        "(secrets are never replaced silently, not even with `--yes`). The file is created "
        "owner-only (mode 0600) on Linux and macOS; on Windows file permissions are weaker, so "
        "keep the project folder private.",
        "",
        "## Your first safe test",
        "",
        "Show the plan without starting anything (spends nothing):",
        "",
        "```",
        FIRST_TEST,
        "```",
        "",
        "Then run it for real on three images, capped at one hour:",
        "",
        "```",
        REAL_TEST,
        "```",
        "",
        "Follow it with `chasm job wait <job>`, `chasm job status <job>` and "
        "`chasm job logs <job>`. When it finishes, bring the masks home:",
        "",
        "```",
        "chasm sam import <job> --year 2017",
        "```",
        "",
        *TRAINING_SECTION,
        "## Stopping spending",
        "",
        "- `chasm job cancel <job>` terminates a job's machine now.",
        "- `CHASM_GPU_DISABLE=1` (or a file named `DISABLE_GPU` in `$CHASM_HOME`) refuses every "
        "new job.",
        "- `--max-hours` (or `CHASM_GPU_MAX_HOURS`) stops a job after that long.",
        "- The volume keeps billing until you delete it in the Runpod console.",
        "",
        "## Billing and safety notes",
        "",
        "- A pod bills while it runs. Runpod keeps a pod `RUNNING` after the job command exits. "
        "So the job script deletes its own pod on every exit path and refuses to re-run a "
        "finished job. `chasm job status|list|wait|logs` also stop the pod of a finished job. "
        "`chasm job reap [--dry-run]` stops pods whose job finished or ran far past "
        "`--max-hours`.",
        "- `submit` shows the price and the worst case (price x `--max-hours`) before it asks "
        "to confirm. `--max-hours` is enforced on the pod, so it works with your machine off. "
        "Set it to 1.5-2x the expected run time. A timed-out job keeps what is already on "
        "the volume.",
        "- A timed-out or cancelled job is re-run, not continued. Make commands skip finished "
        "work (`sam process-swpc` skips masks that exist).",
        "- Put inputs on the volume with `chasm runpod upload SRC... --to data/`. Put chasm "
        "there with `chasm runpod ship` (a wheel, so no GitHub token). `--remote` commands do "
        "both.",
        "- Runpod S3 limits: PutObject takes files under 500 MB (uploads use 64 MB multipart "
        "parts). Listing a folder with over 10,000 files can fail with 'same next token "
        "received twice' (chasm retries once). DeleteObjects is unsupported.",
        "- Lean pod install: the pod runs `pip install --no-deps --ignore-requires-python` for "
        "the chasm wheel and installs only the extra the job needs (`remote-sam`, "
        "`remote-train`) on the image's own torch. The image's Python is 3.12, older than the "
        "project's 3.13. A test checks that the pod modules use no newer syntax. Caches go to "
        "`/tmp`, never to the volume.",
        "- Cost (estimates, not quotes): GPUs with 24 GB or more cost about $0.57-0.69/h. "
        "A SAM year is about 2 h. The volume costs about $0.07/GB-month (about $0.70/month "
        "for 10 GB).",
        "- A failed job shows the exit code, the failed phase and the last 15 log lines "
        "(secrets removed). `--json` adds `failure: {phase, exitCode, kind, logTail}`.",
        "",
        "## Troubleshooting",
        "",
        "| You see | Do this |",
        "| --- | --- |",
    ]
    out += [f"| {symptom} | {fix} |" for symptom, fix in TROUBLESHOOTING]
    out.append("")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    text = render()
    if "--check" in args:
        current = DOC_PATH.read_text(encoding="utf-8") if DOC_PATH.is_file() else ""
        if current != text:
            sys.stderr.write(f"{DOC_PATH} is out of date: run python -m chasm.setup.render_docs\n")
            return 1
        return 0
    DOC_PATH.parent.mkdir(parents=True, exist_ok=True)
    DOC_PATH.write_text(text, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
