"""Argument parsing for the ``stream`` and ``training`` commands.

Split from :mod:`dagnam.cli.training` (the handlers) so neither grows past a readable size.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from dagnam.cli.common import add_collection_output_args, add_run_start_args
from dagnam.cli.training import (
    cmd_stream,
    cmd_training_allowed_strategies,
    cmd_training_archive,
    cmd_training_archive_download,
    cmd_training_archive_status,
    cmd_training_attach,
    cmd_training_cancel,
    cmd_training_create,
    cmd_training_dag,
    cmd_training_delete,
    cmd_training_download_code,
    cmd_training_estimate,
    cmd_training_get,
    cmd_training_list,
    cmd_training_logs,
    cmd_training_metrics,
    cmd_training_metrics_summary,
    cmd_training_options,
    cmd_training_pause,
    cmd_training_restart,
    cmd_training_restore,
    cmd_training_resume,
    cmd_training_save_model,
)

if TYPE_CHECKING:
    from dagnam.cli.common import SubParsersAction


def register_training(subparsers: SubParsersAction) -> None:
    """Register the ``stream`` and ``training`` commands on the top-level subparsers."""
    stream = subparsers.add_parser(
        "stream",
        help="Stream live training events.",
        description="Stream training events for a job over SSE.",
    )
    stream.add_argument("job_id", help="ID of the training job.")
    stream.add_argument("--heartbeats", action="store_true", help="Include heartbeat events.")
    stream.add_argument("--json", action="store_true", help="Emit raw JSON events.")
    stream.set_defaults(func=cmd_stream)

    training_cmd = subparsers.add_parser(
        "training",
        help="Create, inspect, and manage training jobs.",
        description="Create, list, inspect, cancel, delete, or attach metrics to training jobs.",
    )
    training_sub = training_cmd.add_subparsers(dest="training_command", required=True)

    for name, handler in (
        ("create", cmd_training_create),
        ("estimate", cmd_training_estimate),
        ("options", cmd_training_options),
    ):
        parser = training_sub.add_parser(name, help=f"Training {name} for a project.")
        parser.add_argument("project_id")
        parser.add_argument("--framework", default="pytorch")
        parser.add_argument("--epochs", type=int)
        parser.add_argument("--batch-size", type=int)
        parser.add_argument("--learning-rate", type=float)
        parser.add_argument("--optimizer")
        parser.add_argument("--loss-function")
        parser.add_argument("--dataset-id", action="append", metavar="ID[:ROLE]")
        parser.add_argument(
            "--dataset-version",
            action="append",
            metavar="ID=VERSION",
            help="Pin a dataset's version; with --base, one bare version id.",
        )
        parser.add_argument("--seed", type=int)
        for split in ("train", "val", "test"):
            parser.add_argument(f"--{split}-split", type=float)
            if split != "train":
                parser.add_argument(f"--{split}-dataset-id")
        parser.add_argument("--config", help="JSON overrides or @path")
        parser.add_argument(
            "--no-final-evaluation",
            action="store_true",
            default=None,
            help="Skip the pass over the test split at the end of a platform run.",
        )
        if name == "create":
            parser.add_argument("--execution-mode", choices=("local", "platform"))
            parser.add_argument("--audit-id")
            parser.add_argument(
                "--init-from",
                metavar="VERSION",
                help="Start from the weights of this registry version (platform PyTorch runs).",
            )
            parser.add_argument("--gpu", metavar="CLASS[:COUNT]")
            parser.add_argument(
                "--rate-id",
                help="Create at this quoted price (rate_id of a `training options --json` row); "
                "refused if the price changed.",
            )
            parser.add_argument("--confirm-resource-warning", action="store_true", default=None)
            parser.add_argument(
                "--max-credits", type=int, help="Most this run may be charged, in Usage Credits."
            )
        else:
            add_collection_output_args(parser)
        if name == "options":
            parser.add_argument(
                "--base",
                help="Price a fine-tune of this base model; needs --recipe and --dataset-version.",
            )
            parser.add_argument("--recipe", help="Recipe key for --base.")
            parser.add_argument("--hyperparameters", help="JSON object for --base.")
        if name != "estimate":
            parser.add_argument("--max-duration-seconds", type=int)
        parser.set_defaults(func=handler)

    pause = training_sub.add_parser("pause", help="Request a pause.")
    pause.add_argument("job_id")
    pause.set_defaults(func=cmd_training_pause)

    save = training_sub.add_parser(
        "save-model",
        help="Save the model of a completed design run.",
        description=(
            "Save the model a completed run of your design made as a registry version, and wait "
            "until its files are checked. Safe to repeat."
        ),
    )
    save.add_argument("job_id", help="ID of the completed training job.")
    save.set_defaults(func=cmd_training_save_model)

    training_list = training_sub.add_parser(
        "list", help="List training jobs.", description="List your training jobs."
    )
    for flag in ("framework", "device", "created-after", "kind", "order"):
        training_list.add_argument("--" + flag)
    training_list.add_argument("--status", help="Filter by status (comma-separated).")
    training_list.add_argument("--project-id", help="Filter by project ID.")
    training_list.add_argument("--cursor", help="The previous page's next_cursor.")
    training_list.add_argument(
        "--limit", type=int, default=20, help="Results per page (default: 20)."
    )
    add_collection_output_args(training_list)
    training_list.set_defaults(func=cmd_training_list)

    training_get = training_sub.add_parser(
        "get", help="Show a training job.", description="Show details for one training job."
    )
    training_get.add_argument("job_id", help="ID of the training job.")
    add_collection_output_args(training_get)
    training_get.set_defaults(func=cmd_training_get)

    training_cancel = training_sub.add_parser(
        "cancel", help="Cancel a training job.", description="Cancel a non-terminal training job."
    )
    training_cancel.add_argument("job_id", help="ID of the training job.")
    training_cancel.set_defaults(func=cmd_training_cancel)

    training_restart = training_sub.add_parser(
        "restart",
        help="Restart a training job.",
        description="Restart a terminal training job as a fresh run.",
    )
    training_restart.add_argument("job_id", help="ID of the training job.")
    training_restart.set_defaults(func=cmd_training_restart)

    training_resume = training_sub.add_parser(
        "resume",
        help="Resume a paused training job.",
        description=(
            "Continue a paused training job from its last saved checkpoint, as a new job. "
            "The next stretch is charged up front."
        ),
    )
    training_resume.add_argument("job_id", help="ID of the paused training job.")
    training_resume.set_defaults(func=cmd_training_resume)

    training_restore = training_sub.add_parser(
        "restore",
        help="Restart a job from a checkpoint.",
        description="Start a new job from a checkpoint, under the same checks as restart.",
    )
    training_restore.add_argument("job_id", help="ID of the training job.")
    training_restore.add_argument("checkpoint_id", help="ID of the checkpoint to restore from.")
    training_restore.set_defaults(func=cmd_training_restore)

    for starting in (training_restart, training_resume, training_restore):
        add_run_start_args(starting)

    for continuing in (training_resume, training_restore):
        continuing.add_argument(
            "--optimizer-state",
            choices=("required", "weights_only"),
            help=(
                "weights_only starts with a fresh optimizer; a TensorFlow run needs it. "
                "Default: required."
            ),
        )

    training_archive = training_sub.add_parser(
        "archive",
        help="Ask for a ZIP of a run's files.",
        description=(
            "Ask for a ZIP of a finished run's files: by default its checkpoints and the model of "
            "a fine-tuning run. A record of its settings and results is always in it. It is made "
            "later and kept for 7 days from when you ask, but deleting the run deletes its ZIP "
            "too, so download it first. A run that is still going is refused. You can have one "
            "ZIP being made at a time, and ask for 3 a day."
        ),
    )
    training_archive.add_argument("job_id", help="ID of the training job.")
    training_archive.add_argument(
        "--parts",
        nargs="+",
        metavar="PART",
        help="What goes into the ZIP: any of checkpoints, model, code, design, metrics, logs "
        "(default: checkpoints model).",
    )
    training_archive.set_defaults(func=cmd_training_archive)

    archive_status = training_sub.add_parser(
        "archive-status",
        help="Show where a run's ZIP is.",
        description="Show the latest ZIP asked for of a run: its status, size and expiry.",
    )
    archive_status.add_argument("job_id", help="ID of the training job.")
    archive_status.set_defaults(func=cmd_training_archive_status)

    archive_download = training_sub.add_parser(
        "archive-download",
        help="Download a run's finished ZIP.",
        description="Download the finished ZIP of a run.",
    )
    archive_download.add_argument("job_id", help="ID of the training job.")
    archive_download.add_argument(
        "--output-dir",
        default=".",
        help="Directory to save into (default: current directory). A file of the same name there"
        " is replaced.",
    )
    archive_download.set_defaults(func=cmd_training_archive_download)

    training_strategies = training_sub.add_parser(
        "allowed-strategies",
        help="List available distribution strategies.",
        description="List the distribution strategies available to your credential.",
    )
    add_collection_output_args(training_strategies)
    training_strategies.set_defaults(func=cmd_training_allowed_strategies)

    training_download_code = training_sub.add_parser(
        "download-code",
        help="Download generated training code.",
        description="Download a job's generated training-code ZIP.",
    )
    training_download_code.add_argument("job_id", help="ID of the training job.")
    training_download_code.add_argument(
        "--out", help="Directory to save the ZIP into (default: current directory)."
    )
    training_download_code.set_defaults(func=cmd_training_download_code)

    training_dag = training_sub.add_parser(
        "dag",
        help="Download a job's DAG JSON.",
        description="Download a job's DAG JSON.",
    )
    training_dag.add_argument("job_id", help="ID of the training job.")
    training_dag.add_argument(
        "--out", help="Directory to save the DAG JSON into (default: current directory)."
    )
    training_dag.set_defaults(func=cmd_training_dag)

    training_delete = training_sub.add_parser(
        "delete",
        help="Delete training jobs.",
        description="Delete one or more training jobs (1-100).",
    )
    training_delete.add_argument(
        "job_ids", nargs="+", help="One or more training job IDs to delete."
    )
    training_delete.set_defaults(func=cmd_training_delete)

    training_logs = training_sub.add_parser(
        "logs",
        help="Show historical training logs.",
        description="Fetch paginated logs for one training job.",
    )
    training_logs.add_argument("job_id", help="ID of the training job.")
    training_logs.add_argument(
        "--log-level",
        choices=("debug", "info", "warning", "error", "critical"),
        help="Filter by log level.",
    )
    training_logs.add_argument("--source", help="Filter by source, such as stdout or system.")
    training_logs.add_argument("--cursor", help="The previous page's next_cursor.")
    training_logs.add_argument(
        "--limit", type=int, default=100, help="Results per page (default: 100)."
    )
    training_logs.add_argument("--output", help="Write the full JSON response to this path.")
    training_logs.set_defaults(func=cmd_training_logs)

    training_metrics = training_sub.add_parser(
        "metrics",
        help="Show historical training metrics.",
        description="Fetch paginated metrics for one training job.",
    )
    training_metrics.add_argument("job_id", help="ID of the training job.")
    training_metrics.add_argument("--metric-type", help="Filter by metric type.")
    training_metrics.add_argument("--epoch-start", type=int, help="Start epoch, inclusive.")
    training_metrics.add_argument("--epoch-end", type=int, help="End epoch, inclusive.")
    training_metrics.add_argument(
        "--epoch-summary",
        action="store_true",
        help="Return the final metric value for each epoch and metric type.",
    )
    training_metrics.add_argument("--cursor", help="The previous page's next_cursor.")
    training_metrics.add_argument(
        "--limit", type=int, default=100, help="Results per page (default: 100)."
    )
    training_metrics.add_argument("--output", help="Write the full JSON response to this path.")
    training_metrics.set_defaults(func=cmd_training_metrics)

    training_metrics_summary = training_sub.add_parser(
        "metrics-summary",
        help="Show aggregate training metrics.",
        description="Fetch aggregate metrics for one training job.",
    )
    training_metrics_summary.add_argument("job_id", help="ID of the training job.")
    training_metrics_summary.add_argument(
        "--output", help="Write the full JSON response to this path."
    )
    training_metrics_summary.set_defaults(func=cmd_training_metrics_summary)

    attach = training_sub.add_parser(
        "attach",
        help="Upload local JSONL training metrics for a job.",
        description=(
            "Attach a local training run to a Dagnam job. Use '--' before a "
            "training command, for example: dagnam training attach <job-id> -- python train.py"
        ),
    )
    attach.add_argument("job_id", help="ID of the training job.")
    attach.add_argument("--metrics-path", help="Metrics JSONL path to watch.")
    attach.add_argument(
        "--replay",
        action="store_true",
        help=(
            "Upload existing file contents first. If no command is provided, "
            "replay existing events and exit."
        ),
    )
    attach.add_argument("command", nargs="*", help="Command to run after '--'.")
    attach.set_defaults(func=cmd_training_attach)
