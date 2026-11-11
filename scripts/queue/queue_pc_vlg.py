"""Run PC-VLG experiments sequentially on one GPU."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def build_jobs(stable_acdc):
    if stable_acdc:
        return [
            {"dataset": "acdc", "ratio": ratio, "stable": True}
            for ratio in (0.1, 0.2)
        ] + [
            {"dataset": "flare21", "ratio": ratio}
            for ratio in (0.1, 0.2)
        ]
    return [
        {"dataset": dataset, "ratio": ratio}
        for dataset in ("flare21", "acdc")
        for ratio in (0.1, 0.2)
    ]


def job_key(job):
    stable = "_stable" if job.get("stable") else ""
    return "{}{}_label{}".format(job["dataset"], stable, int(job["ratio"] * 100))


def config_path(root, job):
    if job.get("stable"):
        name = "stable{}.json".format(int(job["ratio"] * 100))
        return root / "configs" / "acdc" / name
    dataset = job["dataset"]
    return root / "configs" / dataset / (dataset + ".json")


def write_status(path, state):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", default="3")
    parser.add_argument("--poll", type=int, default=300)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--stable-acdc", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    os.chdir(root)
    output_dir = root / "runs" / "queue_gpu3"
    output_dir.mkdir(parents=True, exist_ok=True)

    lock_file = (output_dir / "queue.lock").open("w")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise SystemExit("A PC-VLG GPU queue is already running") from error

    jobs = build_jobs(args.stable_acdc)
    status_path = output_dir / "status.json"
    state = json.loads(status_path.read_text()) if status_path.exists() else {}

    while True:
        changed = False
        for job in jobs:
            key = job_key(job)
            if state.get(key, {}).get("status") in ("complete", "failed"):
                continue

            config = config_path(root, job)
            config_data = json.loads(config.read_text())
            required = ("manifest", "medsam")
            missing = [
                "{}: {}".format(name, config_data[name])
                for name in required
                if not Path(config_data[name]).is_file()
            ]
            text_bank = Path(config_data["text_bank"])
            pubmed_dir = Path(config_data["pubmed_bert"])
            if not text_bank.is_file() and not (pubmed_dir / "DOWNLOAD_COMPLETE.json").is_file():
                missing.append("PubMed BERT download incomplete")

            if missing:
                new_state = {"status": "waiting_inputs", "missing": missing}
                if state.get(key) != new_state:
                    print(key, json.dumps(new_state), flush=True)
                    state[key] = new_state
                    changed = True
                continue

            try:
                memory_used = int(
                    subprocess.check_output(
                        [
                            "nvidia-smi",
                            "-i",
                            args.gpu,
                            "--query-gpu=memory.used",
                            "--format=csv,noheader,nounits",
                        ],
                        text=True,
                    ).strip()
                )
            except Exception as error:
                state[key] = {"status": "waiting_gpu", "error": str(error)}
                changed = True
                continue

            if memory_used > 256:
                state[key] = {"status": "waiting_gpu", "used_mib": memory_used}
                changed = True
                continue

            if not text_bank.is_file():
                state[key] = {"status": "preparing_text"}
                write_status(status_path, state)
                command = [
                    sys.executable,
                    "-u",
                    "-m",
                    "scripts.data.prepare_text",
                    "--knowledge",
                    config_data["knowledge"],
                    "--pubmed-bert",
                    config_data["pubmed_bert"],
                    "--out",
                    str(text_bank.parent),
                    "--gpu",
                    args.gpu,
                    "--local-only",
                ]
                log_path = output_dir / (job["dataset"] + "_text.log")
                with log_path.open("a") as log_file:
                    return_code = subprocess.call(
                        command, stdout=log_file, stderr=subprocess.STDOUT
                    )
                if return_code:
                    state[key] = {
                        "status": "failed",
                        "stage": "text",
                        "returncode": return_code,
                    }
                    write_status(status_path, state)
                    continue

            preflight_name = key if job.get("stable") else job["dataset"]
            preflight_dir = root / "runs" / (preflight_name + "_preflight")
            if not (preflight_dir / "PASSED").exists():
                preflight_dir.mkdir(exist_ok=True)
                state[key] = {"status": "model_preflight"}
                write_status(status_path, state)
                command = [
                    sys.executable,
                    "-u",
                    "-m",
                    "tools.train",
                    "--config",
                    str(config),
                    "--gpu",
                    args.gpu,
                    "--ratio",
                    str(job["ratio"]),
                    "--out",
                    str(preflight_dir),
                    "--smoke-steps",
                    "2",
                ]
                with (preflight_dir / "preflight.log").open("w") as log_file:
                    return_code = subprocess.call(
                        command, stdout=log_file, stderr=subprocess.STDOUT
                    )
                if return_code:
                    state[key] = {
                        "status": "failed",
                        "stage": "model_preflight",
                        "returncode": return_code,
                    }
                    write_status(status_path, state)
                    continue
                (preflight_dir / "PASSED").touch()

            run_dir = root / "runs" / key
            run_dir.mkdir(exist_ok=True)
            command = [
                sys.executable,
                "-u",
                "-m",
                "tools.train",
                "--config",
                str(config),
                "--gpu",
                args.gpu,
                "--ratio",
                str(job["ratio"]),
                "--out",
                str(run_dir),
            ]
            checkpoint = run_dir / "last.pt"
            if checkpoint.exists():
                command.extend(("--resume", str(checkpoint)))

            state[key] = {
                "status": "running",
                "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                "command": command,
            }
            write_status(status_path, state)
            print("START", key, flush=True)
            with (run_dir / "train.log").open("a") as log_file:
                return_code = subprocess.call(
                    command, stdout=log_file, stderr=subprocess.STDOUT
                )
            state[key].update(
                status="complete" if return_code == 0 else "failed",
                returncode=return_code,
                finished=time.strftime("%Y-%m-%d %H:%M:%S"),
            )
            write_status(status_path, state)
            print("END", key, return_code, flush=True)
            changed = True

        if changed:
            write_status(status_path, state)
        finished = all(
            state.get(job_key(job), {}).get("status") in ("complete", "failed")
            for job in jobs
        )
        if args.once or finished:
            break
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
