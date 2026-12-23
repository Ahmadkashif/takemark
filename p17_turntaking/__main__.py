"""Command line for every experiment: ./vl -m p17_turntaking <command> --help"""
from __future__ import annotations

import argparse
import importlib

from p17_turntaking.fetch import GROUPS
from p17_turntaking.marks import REPEATS
from p17_turntaking.net.jitter import BUFFER_MS
from p17_turntaking.net.relay import CONDITIONS
from p17_turntaking.run_marks import FAULTS, TOGETHER
from p17_turntaking.run_transport import KINDS


def add_network(sub) -> None:
    p = sub.add_parser("fetch", help="download models and data, pinned")
    p.add_argument("--only", choices=GROUPS)
    p.add_argument("--list", action="store_true", help="show what is here, download nothing")
    p = sub.add_parser("align", help="check the aligner and freeze the answer keys")
    p.add_argument("--check", action="store_true", help="measure the aligner first")
    p.add_argument("--split", choices=("dev", "test", "all"), default="all")
    p.add_argument("--show", action="store_true", help="list every mark")
    p = sub.add_parser("marks", help="where do the director's marks land?")
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    p.add_argument("--condition", nargs="+", choices=CONDITIONS, metavar="NAME", help=f"default: all of {', '.join(CONDITIONS)}".replace("%", "%%"))
    p.add_argument("--seeds", type=int, nargs="+", default=[1])
    p.add_argument("--repeats", type=int, default=REPEATS, help="copies of each mark; 0 sends one reliable message instead")
    p.add_argument("--buffer-ms", type=float, default=BUFFER_MS)
    p.add_argument("--reaction-ms", type=float, default=0.0, help="add a human hand's delay")
    p.add_argument("--burst", type=float, default=1.0, help="mean length of a run of lost packets")
    p.add_argument("--together", type=int, default=TOGETHER, help="calls at the same time")
    p.add_argument("--inject", choices=FAULTS, default="none")
    p.add_argument("--budget-s", type=float)
    p.add_argument("--show", action="store_true", help="only print the saved table")
    p = sub.add_parser("channel", help="lost for good, or late? The data channel in three modes")
    p.add_argument("--condition", nargs="+", choices=CONDITIONS, metavar="NAME")
    p.add_argument("--messages", type=int, default=400)
    p.add_argument("--seed", type=int, default=1)
    p = sub.add_parser("transport", help="WebRTC against a WebSocket, with a stand-in agent")
    p.add_argument("--kind", nargs="+", choices=KINDS)
    p.add_argument("--condition", nargs="+", choices=CONDITIONS, metavar="NAME")
    p.add_argument("--rounds", type=int, default=30)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--buffer-ms", type=float, default=BUFFER_MS)
    p.add_argument("--tag", default="", help="a name for a separate results file")
    p.add_argument("--show", action="store_true")


def add_turns(sub) -> None:
    eot = sub.add_parser("eot", help="is the speaker finished? Data, training and tests").add_subparsers(dest="step", required=True)
    p = eot.add_parser("clips", help="take the clips out of the downloads")
    p.add_argument("--keep", action="store_true", help="don't delete the downloads afterwards")
    eot.add_parser("anchor", help="Smart Turn against its published figure, and timers")
    p = eot.add_parser("train-audio", help="train the audio model; run it again to go on")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--minutes", type=float, default=18)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--languages", nargs="+", choices=("en", "es"), default=["en", "es"])
    p.add_argument("--name", default="main")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="./vl -m p17_turntaking", description="Takemark: a click in one city, pinned to a word in another")
    sub = parser.add_subparsers(dest="command", required=True)
    add_network(sub)
    add_turns(sub)
    return parser


HOMES = {"fetch": "fetch", "align": "run_align", "marks": "run_marks", "channel": "run_channel", "transport": "run_transport"}
STEPS = {"clips": "data", "anchor": "evaluate", "train-audio": "train_audio"}


def main() -> None:
    args = build_parser().parse_args()
    home, name = (f"eot.{STEPS[args.step]}", args.step) if args.command == "eot" else (HOMES[args.command], args.command)
    getattr(importlib.import_module(f"p17_turntaking.{home}"), f"run_{name.replace('-', '_')}")(args)


if __name__ == "__main__":
    main()
