"""
Practice run:   python run_practice.py map_A
                python run_practice.py map_B

Plays your agent.py on a practice map, then prints the result and a picture
of the sector (it shows the mines, so use it AFTER the run, not inside your agent).
Add --trace to print every action and what happened.
"""
import argparse
import importlib
import sys
import traceback

from sim import Sim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("map", nargs="?", default="map_A")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--danger", action="store_true")
    args = ap.parse_args()
    sim = Sim.practice(args.map)
    try:
        agent = importlib.import_module("agent")
        agent.run(sim)
    except Exception:
        traceback.print_exc()
    if args.trace:
        for i, (action, result, pos) in enumerate(sim._trace, 1):
            print("%3d  %-18s -> %-10s at %s" % (i, action, result, pos))
    if args.danger:
        import os
        log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trace.log")
        threats = []
        if os.path.exists(log_path):
            with open(log_path, encoding="utf-8") as lf:
                threats = [line.strip() for line in lf if line.startswith("SURROUNDING THREAT:")]
        for i, (action, result, pos) in enumerate(sim._trace, 1):
            print("%3d  %-18s -> %-10s at %s" % (i, action, result, pos))
            if i - 1 < len(threats):
                print("     " + threats[i - 1])
    print(sim.summary())
    print(sim.render())


if __name__ == "__main__":
    main()
