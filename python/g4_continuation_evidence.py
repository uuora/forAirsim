"""Portable checks for the single documented interruption of the G4 development batch."""
import hashlib
import json
from pathlib import Path

from g4_route_evidence import host_timestamp


# The continuation was written before the remaining 54 requests. It covers the
# original 216 entries, the stopped UE instance, raw log identities and order.
CONTINUATION_SHA = "b891ec2edc69a41ccb1452893845f55e56af58fc0aac6cd44495b46a4d0b3203"
DESIGN_SHA = "8aa008ca122f159a3a7bed90d8b559c8c958e267e26a11eff38228c3be538a6f"
ORIGINAL_SHA = "ac1efb3f3c64561f3d4ae302bcde57224ae7002ea9b24273d13921094815dd17"
SUFFIX_SHA = "de98503f8f8081f3084eb09ddcc173c02c77f9690e9c968fad3a6bbda3d27023"
SLEEP_SHA = "69436b014d9890bca76b063dca95e8c4b2837b90d5bb32d68ec2946f63eaa10b"
FAILED_KEY = "3/random-4via-02/precision"
SLEEP_KEY = "1/random-5via-10/attitude6"
STOP_FILES = ("initial_ground_check.json", "independent_release.json", "idle_shutdown.json", "session.json")


def expect(condition, message):
    if not condition:
        raise ValueError("G4 recovery: "+message)


def checked_json(file, expected):
    data = file.read_bytes()
    expect(hashlib.sha256(data).hexdigest() == expected, "changed "+file.name)
    return json.loads(data.decode("utf-8-sig"))


def basename(item):
    return Path(item["path"].replace("\\", "/")).name


def check_stop(folder, keys):
    """Check immutable files independently of the local AirSim environment."""
    proof = checked_json(folder/"continuation.json", CONTINUATION_SHA)
    kept, rest = proof["retained"], proof["remaining"]
    expect(proof["design_sha256"] == DESIGN_SHA and proof["original_campaign"]["sha256"] == ORIGINAL_SHA
           and len(kept) == 216 and len(rest) == 54 and kept[-1] == proof["key"] == FAILED_KEY
           and len(set(keys)) == 270 and list(keys) == kept+rest, "missing, reordered or repeated request")
    hashes = {basename(x): x["sha256"] for x in proof["recovery_sources"]}
    before, release, stop, session = [checked_json(folder/name, hashes[name]) for name in STOP_FILES]
    failed = before["original"]
    expect(before["key"] == FAILED_KEY and failed["samples"] == 0 and failed["status"] == "runtime_failed"
           and failed["runtime_closed"] is False and failed["safe_landing"] is False
           and failed["audit"]["outcome"] == "FAILED" and failed["audit"]["passed"] is False,
           "changed takeoff failure")
    rows = before["observed_before"] + release["observed_after"] + [stop["ground"]]
    expect(len(rows) == proof["ground_samples"] == 25
           and all(s["landed"] and not s["api"] and not s["paused"] and s["vel"] == [0.]*3
                   and s["thrust"] == s["angular_speed"] == [0.]*4 for s in rows)
           and all(a["stamp"] < b["stamp"] for a,b in zip(rows,rows[1:])), "changed ground checks")
    expect(release["control"] and release["disarm_ack"] is False and release["released"]
           and stop["command"] == "quit" and session["ue_exited"] and session["launcher_stopped"]
           and session["ue_pid"] == before["simulator_pid"] and session["launcher_pid"] == before["launcher_pid"]
           and session["original_campaign"].lower() == ORIGINAL_SHA, "changed release evidence")
    log = "logs/"+before["run"]
    expect(failed["run"].replace("\\", "/").endswith("/"+log), "different failed run")
    state = next(item for item in proof["run_sources"] if basename(item) == "states.csv")
    expect(state["path"].replace("\\", "/") == log+"/states.csv", "different state file")
    return dict(key=FAILED_KEY, run=log, failed_at=failed["finished"], stopped_at=session["saved_at"],
                error=failed["runtime_error"], states_sha256=state["sha256"],
                records_before=len(kept), records_after=len(rest), ground_samples=len(rows),
                takeoff_samples=proof["takeoff_samples"], landing_samples=proof["landing_samples"],
                height_jumps=proof["height_jumps"], observations=proof["observations"],
                original_campaign=proof["original_campaign"], runner=proof["runner"],
                continuation_sha256=CONTINUATION_SHA, source_hashes=hashes)


def check_recovery(folder, summary, index):
    info = summary.get("recovery")
    if not info:
        expect(summary["design_sha256"] != DESIGN_SHA, "missing recovery evidence")
        return None
    expect(summary["design_sha256"] == DESIGN_SHA and summary["stage"] == "development"
           and summary["requested"] == summary["flights"] == 270 and summary["reference_started"] == 269,
           "wrong design or denominator")
    proof = check_stop(folder/"recovery", list(index))
    expect(proof == info["stop"], "changed failure or ground observations")
    sleep = summary.get("host_interruption")
    expect(sleep and sleep["source"]["sha256"] == SLEEP_SHA and sleep["event"]["key"] == SLEEP_KEY
           and sleep["event"] == checked_json(folder/"recovery"/"host_sleep.json", SLEEP_SHA),
           "changed host event")
    suffix = info["suffix_campaign"]
    expect(basename(suffix) == "campaign.json" and suffix["sha256"] == SUFFIX_SHA
           and summary["campaign"]["sha256"] not in (ORIGINAL_SHA, SUFFIX_SHA),
           "invalid suffix identity")
    when = [host_timestamp(t) for t in (summary["batch"]["started"], proof["failed_at"], proof["stopped_at"],
                                        info["resumed_at"], summary["batch"]["finished"])]
    expect(all(a<b for a,b in zip(when,when[1:]))
           and abs((when[3]-when[1]).total_seconds()-info["recovery_interval_s"]) < 1e-6,
           "wrong recovery interval")
    row = index[FAILED_KEY]
    expect(row["run"] == proof["run"] and row["status"] == "runtime_failed" and row["attempts"] == "1"
           and row["error"] == proof["error"] and not any(row[k] for k in
               ("handoff_ms", "csv_sha256", "condition", "confirm_s", "p95_m", "reexit", "rmse_m")),
           "failed attempt was replaced, measured or retried")
    return proof
