import argparse
import csv
import json
import os
import tempfile
from pathlib import Path
from urllib.error import URLError

from filelock import FileLock, Timeout

from coursekit import resources, submissions, training
from coursekit.common import CourseError, digest, read_toml, write_json
from coursekit.labs import MODULES, get_lab


def main():
    parser = argparse.ArgumentParser(
        description="Course solution workflow (paths relative to this project)."
    )
    commands = parser.add_subparsers(dest="step", required=True)
    update = commands.add_parser("update", help="Prepare the data for your assigned lab.")
    update.add_argument("lab", choices=MODULES, help="Lab identifier from the assignment.")
    update.add_argument(
        "--archive",
        type=Path,
        help="Read a lab archive from disk and verify it against the published manifest.",
    )
    new = commands.add_parser("new", help="Copy a lab template into work/.")
    new.add_argument("lab")
    new.add_argument(
        "variant", nargs="?", help="Name of the working copy (default: template name)."
    )
    new.add_argument(
        "--template",
        choices=["starter", "baseline"],
        default="starter",
        help="Template to copy from labs/<lab>/ (default: %(default)s).",
    )
    for step in ("train", "adapt", "evaluate", "pack", "check"):
        command = commands.add_parser(step)
        command.add_argument("path", type=Path)
        if step in ("train", "adapt", "evaluate", "check"):
            command.add_argument("--seed", type=int, default=0)
            command.add_argument("--device", default="cpu")
        if step == "adapt":
            command.add_argument("--data", type=Path, required=True)
            command.add_argument("--base", type=Path, required=True)
            command.add_argument("--runs", type=Path, required=True)
            command.add_argument(
                "--limits",
                type=Path,
                required=True,
                help="Practice limits in TOML; local calls are not sandboxed.",
            )
        if step == "train":
            command.add_argument("--stage", default="all")
            command.add_argument(
                "--input", action="append", default=[], metavar="NAME=PATH"
            )
    args = parser.parse_args()
    root = Path.cwd()
    try:
        if args.step == "update":
            data = root / "data" / args.lab
            spec = resources.manifest(root / "labs" / args.lab / "resources.toml")
            if args.archive is not None:
                if "archive" not in spec:
                    raise CourseError("This lab does not use a resource archive.")
                archive = args.archive.resolve()
                entry = spec["archive"]
                if (
                    not archive.is_file()
                    or archive.stat().st_size != entry["size"]
                    or digest(archive) != entry["sha256"]
                ):
                    raise CourseError("The supplied archive does not match the manifest.")
                local = spec | {"archive": entry | {"url": archive.as_uri()}}
                resources.sync(data, local)
            try:
                resources.sync(data, spec)
            except (URLError, TimeoutError) as exc:
                message = f"Cannot download the {args.lab} dataset ({exc})."
                if "archive" in spec:
                    name = spec["archive"]["url"].rsplit("/", 1)[-1]
                    launcher = (
                        r".\step_0_update_resources.cmd"
                        if os.name == "nt"
                        else "./step_0_update_resources"
                    )
                    message += (
                        f" Ask your instructor for {name}. With the ZIP in the project "
                        f'directory, run {launcher} {args.lab} --archive "{name}".'
                    )
                raise CourseError(message) from exc
            return
        if args.step == "new":
            print(training.new_solution(root, args.lab, args.template, args.variant))
            return
        if args.step == "pack":
            submissions.pack(args.path, root / "dist")
            return
        if args.step == "adapt":
            training.adapt_local(
                args.path,
                args.data,
                args.base,
                run_dir=args.runs,
                limits=read_toml(args.limits),
                seed=args.seed,
                device=args.device,
            )
            return
        if args.step == "train":
            inputs = {}
            for item in args.input:
                name, separator, value = item.partition("=")
                if not separator or not name or not value or name in inputs:
                    raise CourseError("Inputs must be unique NAME=PATH pairs.")
                inputs[name] = Path(value)
            training.train_local(
                args.path,
                root,
                args.seed,
                device=args.device,
                stage=args.stage,
                inputs=inputs,
            )
            return
        with tempfile.TemporaryDirectory(prefix="course-check-") as temporary:
            solution = (
                Path(temporary) / "solution"
                if args.step == "check"
                else args.path.resolve()
            )
            info = (
                submissions.extract(args.path, solution)
                if args.step == "check"
                else submissions.metadata((solution / "submission.toml").read_bytes())
            )
            data = root / "data" / info["lab"]
            spec = resources.manifest(root / "labs" / info["lab"] / "resources.toml")
            run_dir = root / "runs" / info["lab"] / info["variant"]
            run_dir.mkdir(parents=True, exist_ok=True)
            result_path = run_dir / f"{args.step}.json"
            result_path.unlink(missing_ok=True)
            cases = []
            case_path = run_dir / f"{args.step}.cases.json"
            csv_path = case_path.with_suffix(".csv")
            lab_name = info["lab"]
            episode_lab = lab_name in {"line_following", "synthetic_trading"}
            if episode_lab:
                case_path.unlink(missing_ok=True)
                csv_path.unlink(missing_ok=True)

            def record_case(event):
                if "metrics" in event:
                    cases.append({"case": event["case"], **event["metrics"]})

            with FileLock(str(data / ".update.lock"), timeout=0):
                resource_hash = resources.ready(data, spec)
                complete = False
                failure = None
                try:
                    lab = get_lab(info["lab"])
                    if lab_name in {"visual_queries", "neura"}:
                        result = lab.evaluate_solution(
                            solution,
                            data,
                            seed=args.seed,
                            device=args.device,
                            run_dir=run_dir / args.step,
                        )
                    else:
                        instance = training.load_solution(
                            solution, args.seed, device=args.device
                        )
                        result = lab.evaluate(
                            instance,
                            data,
                            **({"progress": record_case} if episode_lab else {}),
                        )
                    complete = True
                except BaseException as exc:
                    failure = {"type": type(exc).__name__, "message": str(exc)}
                    raise
                finally:
                    if episode_lab:
                        if lab_name == "line_following":
                            from coursekit.labs.line_following_results import (
                                EPISODE_COLUMNS,
                                text_table,
                            )

                            fields = [*EPISODE_COLUMNS, "reference_time", "outward_time"]
                            print(text_table(cases))
                        else:
                            from coursekit.labs.synthetic_trading import EPISODE_COLUMNS

                            fields = EPISODE_COLUMNS

                        write_json(
                            case_path,
                            {"complete": complete, "cases": cases, "error": failure},
                        )
                        with csv_path.open("w", encoding="utf-8", newline="") as stream:
                            writer = csv.DictWriter(stream, fieldnames=fields)
                            writer.writeheader()
                            writer.writerows(cases)
                        print(f"Episode diagnostics: {case_path}\nCSV: {csv_path}")
                        if not complete:
                            print(
                                "Incomplete evaluation; diagnostics have no official aggregate score."
                            )
                result["resource_hash"] = resource_hash
                write_json(result_path, result)
                if info["lab"] == "visual_queries":
                    print(lab.result_table(result, lab.metadata(data)))
                    print(
                        f"Full results: {result_path}\nPredictions: {result['recording']}"
                    )
                else:
                    print(json.dumps(result, indent=2))
                print(
                    "Local archive check passed in your Python environment."
                    if args.step == "check"
                    else "Local evaluation complete."
                )
    except (CourseError, Timeout) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
