from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import uvicorn

from lmh_runner.app import create_app
from lmh_runner.config import RunnerConfig


def main() -> None:
    parser = argparse.ArgumentParser(prog="lmh-runner", description=__doc__)
    parser.add_argument("--config", "-c", type=Path, default=os.environ.get("LMH_RUNNER_CONFIG"))
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--list", action="store_true", help="print known models and exit")
    args = parser.parse_args()

    path = args.config or (Path("runner.toml") if Path("runner.toml").exists() else None)
    config = RunnerConfig.load(path)
    if args.host:
        config.runner.host = args.host
    if args.port:
        config.runner.port = args.port
    if path:  # relative paths in config are relative to the config file
        base = path.resolve().parent
        config.runner.logs_dir = base / config.runner.logs_dir

    if args.list:
        for name, spec in config.models.items():
            flag = " (hidden)" if spec.hidden else ""
            print(f"{name:40} {spec.path or spec.hf_repo}{flag}")
        return

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    if not config.runner.resolved_api_key():
        logging.warning("no API key configured: the runner accepts unauthenticated requests")
    uvicorn.run(
        create_app(config), host=config.runner.host, port=config.runner.port, log_level="info"
    )


if __name__ == "__main__":
    main()
