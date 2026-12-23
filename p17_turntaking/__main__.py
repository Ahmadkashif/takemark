"""Command line for every experiment: ./vl -m p17_turntaking <command> --help"""
from __future__ import annotations

import argparse
import importlib
import sys

from p17_turntaking.fetch import GROUPS
from p17_turntaking.marks import REPEATS
from p17_turntaking.net.jitter import BUFFER_MS
from p17_turntaking.net.links import LINKS
from p17_turntaking.net.relay import CONDITIONS
from p17_turntaking.run_agent import EARS, FEW_CONDITIONS
from p17_turntaking.run_marks import FAULTS, TOGETHER
from p17_turntaking.run_transport import KINDS
from p17_turntaking.run_turns import ARMS
from p17_turntaking.turns.mind import FALLBACK_MS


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
    p = sub.add_parser("demo", help="two tabs, one story")
    p.add_argument("--take", default="dev01", help="dev01 to dev04; the test takes stay unseen")
    p.add_argument("--condition", nargs="+", choices=CONDITIONS, metavar="NAME", default=["clean", "loss 5%, jitter, RTT"])
    p.add_argument("--port", type=int, default=8717)
    p.add_argument("--threads", type=int, default=4, help="for Whisper")
    p.add_argument("--stay-s", type=float, default=30, help="how long the tabs stay alive after the story")
    p.add_argument("--no-browser", action="store_true", help="tell the story in the terminal only")
    p = sub.add_parser("reproduce", help="check the saved work, or list the commands that made it")
    p.add_argument("--check", action="store_true")
    p.add_argument("--name", default="main", help="which of our models")
    p = sub.add_parser("deck-data", help="write the numbers the deck draws")
    p.add_argument("--to", required=True, help="a .json file")
    p = sub.add_parser("plots", help="draw the deck's figures from saved results")
    p.add_argument("--name", default="main", help="which of our models")
    p = sub.add_parser("agent", help="P16's whole agent, across a network")
    p.add_argument("--kind", nargs="+", choices=tuple(LINKS), default=list(LINKS))
    p.add_argument("--condition", nargs="+", choices=CONDITIONS, metavar="NAME", default=list(FEW_CONDITIONS))
    p.add_argument("--ears", nargs="+", choices=EARS, default=["hold"])
    p.add_argument("--calls", type=int, default=4)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--name", default="main", help="which of our audio models")
    p.add_argument("--show", action="store_true")
    p = sub.add_parser("turns", help="does it cut people off, and does a hum stop it?")
    p.add_argument("--set", choices=("pauses", "backchannel"), default="pauses")
    p.add_argument("--made", choices=("parts", "flow"), default="parts", help="pauses: say the two halves apart, or in one go and cut")
    p.add_argument("--arm", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--fallback-ms", type=int, default=FALLBACK_MS, help="how long to wait after the judge says no")
    p.add_argument("--threads", type=int, default=4, help="for Whisper")
    p.add_argument("--name", default="main", help="which of our audio models")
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
    p.add_argument("--states-only", action="store_true", help="only work out the frozen layers' output, which one thread can do")
    p = eot.add_parser("words", help="write down the English clips with Whisper, for the text model")
    p.add_argument("--splits", nargs="+", choices=("train", "test", "pauses"), default=["train", "test", "pauses"])
    p.add_argument("--threads", type=int, default=1)
    p = eot.add_parser("train-text", help="train the text model")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minutes", type=float, default=18)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--name", default="main")
    p = eot.add_parser("fuse", help="join sound, words and pitch, then test every judge")
    p.add_argument("--fit", action="store_true", help="choose the weights on held-back clips, and score no test clip")
    p.add_argument("--splits", nargs="+", default=["test", "pauses"], choices=("test", "pauses"))
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--name", default="main")
    p = eot.add_parser("compare", help="what each part of the fused model adds, from saved scores")
    p.add_argument("--name", default="main")
    p = eot.add_parser("export", help="the audio model as int8 ONNX, checked and timed")
    p.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    p.add_argument("--count", type=int, default=200, help="clips to time")
    p.add_argument("--name", default="main")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="./vl -m p17_turntaking", description="Takemark: a click in one city, pinned to a word in another")
    sub = parser.add_subparsers(dest="command", required=True)
    add_network(sub)
    add_turns(sub)
    return parser


HOMES = {"fetch": "fetch", "align": "run_align", "marks": "run_marks", "channel": "run_channel", "transport": "run_transport", "turns": "run_turns", "agent": "run_agent", "demo": "demo", "plots": "plots", "deck-data": "deck_data", "reproduce": "reproduce"}
STEPS = {"clips": "data", "anchor": "evaluate", "train-audio": "train_audio", "words": "train_text", "train-text": "train_text", "fuse": "fusion", "compare": "compare", "export": "export"}


def main() -> int | None:
    args = build_parser().parse_args()
    home, name = (f"eot.{STEPS[args.step]}", args.step) if args.command == "eot" else (HOMES[args.command], args.command)
    return getattr(importlib.import_module(f"p17_turntaking.{home}"), f"run_{name.replace('-', '_')}")(args)


if __name__ == "__main__":
    sys.exit(main())
