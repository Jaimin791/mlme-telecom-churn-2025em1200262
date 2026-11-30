"""Rebuild and verify the project in a new directory without precomputed artifacts.
Jaimin Ashokkumar Purohit, 2025EM1200262.
"""

from pathlib import Path
import argparse, subprocess, sys, shutil, os, json

ROOT = Path(__file__).resolve().parent


def run(output, profile=True):
    target = Path(output).resolve()
    if target.exists():
        raise FileExistsError(
            "Choose a new output folder to preserve previous results."
        )
    target.mkdir(parents=True)
    for name in ["src", "serving", "tests", "data"]:
        shutil.copytree(
            ROOT / name,
            target / name,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    (target / "artifacts").mkdir()
    (target / "reports").mkdir()
    stages = [
        ("train", ["-m", "src.train"]),
        ("evaluate", ["-m", "src.evaluate"]),
        ("monitor", ["-m", "src.monitor"]),
        ("monitor_validation", ["-m", "src.monitor_validation"]),
        ("tests", ["-m", "pytest", "-q"]),
    ]
    if profile:
        stages.append(("profile", ["-m", "serving.profile_local"]))
        stages.append(("independent_verify", ["-m", "tests.verify_evidence"]))
    for name, args in stages:
        print("Running", name, flush=True)
        with (target / (name + ".log")).open("w") as f:
            p = subprocess.run(
                [sys.executable, *args], cwd=target, stdout=f, stderr=subprocess.STDOUT
            )
        if p.returncode:
            raise RuntimeError(f"{name} failed. Inspect {target / name}.log")
    summary = {
        "student": "Jaimin Ashokkumar Purohit",
        "student_id": "2025EM1200262",
        "checks": "PASS",
        "clean_directory": True,
        "trained_from_raw_csv": True,
        "tests_passed": True,
        "real_http_profiled": profile,
    }
    (target / "reproduction_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return target


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="reproduction_run")
    p.add_argument("--skip-profile", action="store_true")
    a = p.parse_args()
    run(a.output, not a.skip_profile)
