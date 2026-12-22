"""Continue only untouched requests after an independently documented ground shutdown.

The original campaign and failed run are read-only. The second ledger uses a new
simulator and the same frozen launch, controller, preflight and cleanup functions.
"""
import argparse
from pathlib import Path
import shutil

from dual_target_control.simulator import port_open
import run_g4_attitude as runner
from run_g3_retiming import ROOT, provenance, read_json, write_json
from run_g4_c import schedule
from run_g4_refined import completed_trial


PREFIX = "ac1efb3f3c64561f3d4ae302bcde57224ae7002ea9b24273d13921094815dd17"
KEY = "3/random-4via-02/precision"
DESIGN = "8aa008ca122f159a3a7bed90d8b559c8c958e267e26a11eff38228c3be538a6f"


def require(test, message):
    if not test:
        raise ValueError(message)


def ground(row):
    return (row["landed"] is True and row["api"] is False and row["paused"] is False
            and row["vel"] == [0.]*3 and row["angular_speed"] == row["thrust"] == [0.]*4)


def confirm_stop(original, recovery):
    initial, independent, idle, closed = [read_json(recovery/name) for name in (
        "initial_ground_check.json", "independent_release.json", "idle_shutdown.json", "session.json")]
    source = provenance(original/"campaign.json")
    require(source["sha256"] == closed["original_campaign"].lower() == PREFIX, "Changed original ledger")
    old = read_json(original/"campaign.json")
    require(old["design_sha256"] == provenance(original/"design.json")["sha256"] == DESIGN,
            "Changed frozen design")
    study = read_json(original/"design.json")
    full = [key for key, *_ in schedule(study)]
    kept = list(old["results"])
    require(initial["key"] == kept[-1] == KEY and kept == full[:216] and len(full) == 270
            and "finished" not in old, "Unexpected interruption point")
    for key in kept[:-1]:
        for record in old["results"][key]:
            completed_trial(record)
    require(old["results"][KEY] == [initial["original"]], "Ambiguous failed attempt")
    failed = initial["original"]
    run = Path(failed["run"]).resolve()
    require(run.parent == ROOT/"logs" and failed["status"] == "runtime_failed" and not failed["safe_landing"]
            and not failed["runtime_closed"] and failed["samples"]==0 and not (run/"cleanup.json").exists(),
            "Reconcile a changed failure or new cleanup evidence")
    summary = read_json(run/"summary.json")
    require(summary["outcome"] == "FAILED" and summary["airsim_reference_execution_calls"] == 0
            and summary["airsim_search_calls"] == 0 and not read_json(run/"trace.json")["states"],
            "Attempt unexpectedly tracked a reference")
    require(read_json(run/"live_manifest.json")["plan"] ==
            study["routes"][KEY.split("/")[1]]["references"][KEY.split("/")[2]]["plan"],
            "Failed attempt used a different plan")
    takeoff, landing = read_json(run/"takeoff.json"), read_json(run/"landing.json")
    # There was motion during the failed ascent. Only the final ground observation
    # is a release check. The takeoff history is retained, including both jumps.
    require(len(takeoff)>100 and len(landing)>=8 and all(s["contact"] for s in landing[-8:])
            and all(s["position"][2]<.12 and s["velocity"]==[0.,0.,0.] for s in takeoff[-100:]+landing),
            "No stable final ground state")
    jumps = [dict(t_s=b["t"], before_z=a["position"][2], after_z=b["position"][2])
             for a,b in zip(takeoff,takeoff[1:]) if abs(b["position"][2]-a["position"][2])>.15]
    before, after = initial["observed_before"], independent["observed_after"]
    require(len(before)==len(after)==12 and all(ground(r) for r in before+after+[idle["ground"]])
            and all(r["stamp"]<s["stamp"] for r,s in zip(before+after, before[1:]+after+[idle["ground"]])),
            "Independent ground observations changed")
    require(independent["control"] and independent["released"] and independent["disarm_ack"] is False
            and idle["command"]=="quit" and closed["ue_exited"] and closed["launcher_stopped"]
            and initial["launcher_pid"]==closed["launcher_pid"]
            and read_json(run/"dynamics.json")["pid"]==closed["ue_pid"]==initial["simulator_pid"]
            and "LogExit: Exiting." in (recovery/"ue_exit.log").read_text(encoding="utf-8-sig",errors="replace"),
            "Unresolved simulation instance")
    names = ("takeoff.json", "landing.json", "summary.json", "trace.json", "live_manifest.json",
             "dynamics.json", "states.csv")
    files = ("initial_ground_check.json", "independent_release.json", "idle_shutdown.json",
             "session.json", "ue_exit.log")
    return dict(key=KEY, original_campaign=source, design_sha256=DESIGN, retained=kept,
                takeoff_samples=len(takeoff), landing_samples=len(landing), height_jumps=jumps,
                remaining=full[len(kept):], ground_samples=len(before)+len(after)+1,
                observations=dict(landed=True, api_released=True, all_rotors_zero=True,
                                  disarm_acknowledged=False, normal_cleanup=False, simulator_exited=True),
                recovery_sources=[provenance(recovery/name) for name in files],
                run_sources=[provenance(run/name) for name in names],
                runner=provenance(Path(__file__).resolve()))


def continue_batch(original, recovery, destination, fly):
    manifest = confirm_stop(original, recovery)
    print("Preserving",len(manifest["retained"]),"requests including",KEY,flush=True)
    print("Remaining",len(manifest["remaining"]),manifest["remaining"][0],flush=True)
    if not fly:
        return
    require(not port_open("127.0.0.1",41460), "Expected a fresh local simulator")
    if not destination.exists():
        destination.mkdir()
        for name in ("design.json","design.sha256","frozen.json"):
            shutil.copyfile(original/name,destination/name)
        shutil.copytree(original/"source", destination/"source")
        write_json(destination/"continuation.json", manifest)
    require(read_json(destination/"continuation.json")==manifest
            and provenance(destination/"design.json")["sha256"] == DESIGN, "Changed continuation")
    if (destination/"campaign.json").exists():
        present = list(read_json(destination/"campaign.json")["results"])
        require(present == manifest["remaining"][:len(present)], "Overlapping or reordered ledger")

    def remaining(study):
        for item in schedule(study):
            if item[0] in manifest["remaining"]:
                yield item

    # Restrict the iterator only. All preflight, launch and close checks still run.
    runner.schedule = remaining
    try:
        runner.fly(destination)
    finally:
        runner.schedule = schedule
    record = read_json(destination/"campaign.json")
    require(record.get("finished") and list(record["results"])==manifest["remaining"],
            "Incomplete continuation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("recovery", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--airsim", action="store_true")
    args = parser.parse_args()
    continue_batch(args.original.resolve(),args.recovery.resolve(),args.destination.resolve(),args.airsim)
