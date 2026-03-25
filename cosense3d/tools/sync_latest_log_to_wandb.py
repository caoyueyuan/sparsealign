import os
import re
import time
import glob
import argparse
from typing import Dict, Optional, Tuple

import wandb


LINE_PATTERN = re.compile(
    r"E:(?P<epoch>\d+)\s+"
    r"I:\[\s*(?P<iter>\d+)/(?P<iter_total>\d+)\]\s+"
    r"(?P<rest>.*)"
)

KV_PATTERN = re.compile(r"([A-Za-z0-9_.]+):\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")


def parse_line(line: str) -> Optional[Dict[str, float]]:
    line = line.strip()
    if not line:
        return None

    m = LINE_PATTERN.match(line)
    if not m:
        return None

    data = {
        "epoch": int(m.group("epoch")),
        "iter": int(m.group("iter")),
        "iter_total": int(m.group("iter_total")),
    }

    rest = m.group("rest")
    for key, value in KV_PATTERN.findall(rest):
        try:
            data[key] = float(value)
        except ValueError:
            continue

    data["global_step"] = data["epoch"] * data["iter_total"] + data["iter"]
    if data["iter_total"] > 0:
        data["epoch_progress"] = data["iter"] / data["iter_total"]

    return data


def find_latest_log(log_dir: str) -> Optional[str]:
    candidates = glob.glob(os.path.join(log_dir, "*.log"))
    if not candidates:
        return None
    candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return candidates[0]


def open_log_at_position(filepath: str, start_from_end: bool):
    f = open(filepath, "r", encoding="utf-8", errors="ignore")
    if start_from_end:
        f.seek(0, os.SEEK_END)
    return f


def build_log_data(parsed: Dict[str, float]) -> Tuple[Dict[str, float], int]:
    step = int(parsed["global_step"])
    log_data = {
        "train/epoch": parsed["epoch"],
        "train/iter": parsed["iter"],
        "train/iter_total": parsed["iter_total"],
        "train/epoch_progress": parsed.get("epoch_progress", 0.0),
    }

    for k, v in parsed.items():
        if k in {"epoch", "iter", "iter_total", "global_step", "epoch_progress"}:
            continue
        log_data[f"train/{k}"] = v

    return log_data, step


def maybe_save_config(config_path: Optional[str]):
    if config_path and os.path.exists(config_path):
        try:
            wandb.save(config_path)
            print(f"Saved config to wandb: {config_path}")
        except Exception as e:
            print(f"Warning: failed to save config {config_path}: {e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_dir", type=str, required=True, help="Directory containing .log files")
    parser.add_argument("--project", type=str, default="SparseAlign")
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--entity", type=str, default=None)
    parser.add_argument("--config_path", type=str, default=None, help="Optional config.yaml path")
    parser.add_argument("--poll_interval", type=float, default=1.0, help="Seconds between checks")
    parser.add_argument(
        "--switch_wait",
        type=float,
        default=10.0,
        help="Switch to newer log only if current log has been idle for this many seconds"
    )
    parser.add_argument(
        "--start_from_end",
        action="store_true",
        help="Only sync newly appended lines"
    )
    args = parser.parse_args()

    wandb.init(
        project=args.project,
        entity=args.entity,
        name=args.run_name,
        config={
            "log_dir": args.log_dir,
            "sync_mode": "follow_latest_log_file",
            "poll_interval": args.poll_interval,
            "switch_wait": args.switch_wait,
        },
    )

    maybe_save_config(args.config_path)

    current_log = find_latest_log(args.log_dir)
    if current_log is None:
        raise FileNotFoundError(f"No .log files found in: {args.log_dir}")

    print(f"Initial log file: {current_log}")
    f = open_log_at_position(current_log, args.start_from_end)
    last_logged_step = None
    current_idle_start = None

    while True:
        line = f.readline()

        if line:
            current_idle_start = None
            parsed = parse_line(line)
            if parsed is None:
                continue

            log_data, step = build_log_data(parsed)

            if last_logged_step is not None and step <= last_logged_step:
                continue

            wandb.log(log_data, step=step)
            last_logged_step = step
            print(
                f"[{os.path.basename(current_log)}] "
                f"step={step}, total_loss={parsed.get('total_loss', 'N/A')}"
            )
            continue

        latest_log = find_latest_log(args.log_dir)

        if latest_log is not None and os.path.abspath(latest_log) != os.path.abspath(current_log):
            if current_idle_start is None:
                current_idle_start = time.time()

            idle_time = time.time() - current_idle_start
            if idle_time >= args.switch_wait:
                print(f"Switching log file: {current_log} -> {latest_log}")
                f.close()
                current_log = latest_log
                f = open_log_at_position(current_log, args.start_from_end)
                current_idle_start = None
                continue

        time.sleep(args.poll_interval)


if __name__ == "__main__":
    main()