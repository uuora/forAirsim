"""Audit the two immutable development ledgers. This program never contacts the simulator."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil

from audit_small_field import audit_trial
from g4_continuation_evidence import (CONTINUATION_SHA, DESIGN_SHA, FAILED_KEY, SLEEP_KEY, SLEEP_SHA, SUFFIX_SHA,
                                      STOP_FILES, check_stop, checked_json, expect)
from g4_route_evidence import host_timestamp
from resume_g4_attitude import confirm_stop
from run_g3_retiming import ROOT, provenance, read_json, write_json
from run_g4_c import schedule
from run_g4_refined import completed_trial
from verify_g4_joint import write_csv
from verify_g4_refined import compare, details, increment, measure


def assemble(original, recovery, suffix, folder):
    expect(len({original,recovery,suffix,folder}) == 4 and folder.parent == original.parent
           and folder.name == "attitude_development_combined_v1", "choose a separate derived directory")
    proof = checked_json(suffix/"continuation.json", CONTINUATION_SHA)
    expect(proof == confirm_stop(original, recovery), "changed original run or recovery files")
    checked_json(original/"host_sleep.json", SLEEP_SHA)
    design = checked_json(original/"design.json", DESIGN_SHA)
    prefix = read_json(original/"campaign.json")
    tail = checked_json(suffix/"campaign.json", SUFFIX_SHA)
    expect(tail["design_sha256"] == DESIGN_SHA and tail.get("finished")
           and list(tail["results"]) == proof["remaining"], "unfinished or changed second ledger")
    results = {**prefix["results"], **tail["results"]}
    keys = [key for key, *_ in schedule(design)]
    expect(list(results) == keys == proof["retained"]+proof["remaining"]
           and len(keys) == 270 and list(design["catalog"]) == list(design["routes"])
           and all(t["status"] == "ready" and sorted(t["order"]) == sorted(design["arms"])
                   for t in design["routes"].values()), "overlap, reorder or missing method")
    for name in ("design.json", "frozen.json", "design.sha256"):
        expect(provenance(original/name)["sha256"] == provenance(suffix/name)["sha256"], "changed "+name)
    expect((original/"design.sha256").read_text("ascii") == DESIGN_SHA, "wrong saved design digest")
    for item in design["inputs"] + design["sources"]:
        expect(provenance(ROOT/item["path"]) == item, "changed input "+item["path"])
    frozen = read_json(original/"frozen.json")
    expect(all(design[k] == value for k,value in frozen.items() if k not in ("inputs","routes")),
           "changed protocol after planning")
    for source in design["sources"]:
        for part in (original,suffix):
            expect(provenance(part/"source"/source["path"])["sha256"] == source["sha256"],
                   "snapshot changed "+source["path"])
    # Leave the original logs, the continuation and both campaign files untouched.
    # A second invocation may verify an existing derived directory but may not
    # silently replace an earlier extraction from different evidence.
    evidence = folder/"recovery"
    files = [(original/x,folder/x) for x in ("design.json","design.sha256","frozen.json","host_sleep.json")]
    files += [(original/"source"/s["path"],folder/"source"/s["path"]) for s in design["sources"]]
    files += [(recovery/name,evidence/name) for name in STOP_FILES]
    files.append((suffix/"continuation.json",evidence/"continuation.json"))
    files.append((original/"host_sleep.json",evidence/"host_sleep.json"))
    for source,dest in files:
        if not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,dest)
        expect(provenance(dest)["sha256"] == provenance(source)["sha256"], "changed "+str(dest))
    stop = check_stop(evidence, keys)
    interval = (host_timestamp(tail["started"])-host_timestamp(stop["failed_at"])).total_seconds()
    expect(host_timestamp(tail["started"]) > host_timestamp(stop["stopped_at"]), "overlapping sessions")
    chain = dict(stop=stop, suffix_campaign=provenance(suffix/"campaign.json"),
                 resumed_at=tail["started"], recovery_interval_s=interval)
    ledger = dict(started=prefix["started"], finished=tail["finished"], design_sha256=DESIGN_SHA,
                  derived=True, recovery=chain, results=results)
    if not (folder/"campaign.json").exists():
        write_json(folder/"campaign.json",ledger)
    saved = read_json(folder/"campaign.json")
    expect(saved == ledger and list(saved["results"]) == keys, "derived ledger differs from sources")
    return design, ledger


def trial_evidence(key, row, run, ref):
    manifest = read_json(run/"live_manifest.json")
    summary = read_json(run/"summary.json")
    inputs = dict(conditions=manifest["conditions"], sources=manifest["source_sha256"])
    digest = hashlib.sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest()
    expect(manifest["plan"] == ref["plan"] == read_json(run/"config.json")["curve_experiment"]["plan"]
           and manifest["condition_fingerprint"] == digest and summary["sources_unchanged"]
           and summary["airsim_search_calls"] == 0 and row["reference_duration_s"] == ref["duration_s"],
           "plan, condition or code changed for "+key)
    audit = audit_trial(run)
    expect(audit["passed"] == (row["status"]=="passed") and audit["safe_landing"] == row["safe_landing"]
           and audit["outcome"] == row["audit"]["outcome"], "changed outcome for "+key)
    timing = dict(key=key,status=row["status"],stage=None,handoff_ms=None,fault_ms=None,fault_time_s=None,
                  reference_s=ref["duration_s"],run=str(run.relative_to(ROOT)))
    if key == FAILED_KEY:
        # confirm_stop and check_stop have already verified this precise raw
        # failure, with zero reference calls and a missing normal release.
        expect(summary["airsim_reference_execution_calls"] == row["samples"] == 0
               and row["status"] == "runtime_failed" and not audit["passed"]
               and not (run/"cleanup.json").exists(), "unexpected tracking during takeoff failure")
        timing["stage"] = "takeoff"
        return digest,timing
    expect(summary["airsim_reference_execution_calls"] == 1 and row["fingerprint"] == digest,
           "no reference start or changed condition for "+key)
    states = read_json(run/"trace.json")["states"]
    fault = read_json(run/"tracking_fault.json") if (run/"tracking_fault.json").exists() else None
    expect(len(states) == row["samples"] and (states or fault), "missing samples for "+key)
    prep = read_json(run/"preparation.json")["samples"][-1]["sim_timestamp_ns"]
    first = (states[0] if states else fault)["sim_timestamp_ns"]
    gap = (first-prep)*1e-6
    stage = "passed" if audit["passed"] else "other"
    if fault:
        elapsed = (fault["sim_timestamp_ns"]-first)*1e-9
        previous = states[-1]["sim_timestamp_ns"] if states else prep
        ms = (fault["sim_timestamp_ns"]-previous)*1e-6
        expect(abs(ms-1000.*fault["sample_gap_s"]) < 1e-6, "fault gap changed")
        timing.update(fault_ms=ms,fault_time_s=elapsed)
        if ms>100.:
            stage = "handoff" if not states else "tracking" if elapsed<=ref["duration_s"] else "observation"
    expect(gap >= 0. and (gap > 100.) == (stage == "handoff") and (stage == "passed") == audit["passed"],
           "inconsistent timing for "+key)
    if key == SLEEP_KEY:
        expect(stage == "other" and summary["outcome"] == "CLOSED", "changed host interruption")
    timing.update(stage=stage,handoff_ms=gap)
    return digest,timing


def verify(original, recovery, suffix, folder):
    design,ledger = assemble(original,recovery,suffix,folder)
    seen, records, receipts, timing = set(), [], [], []
    matched, conditions, measured = defaultdict(dict), defaultdict(set), {}
    for key, route, task, arm in schedule(design):
        number = int(key.split("/")[0])
        ref = task["references"][arm]
        history = ledger["results"][key]
        expect(1 <= len(history) <= 2 and history[-1].get("run") and not any(h.get("run") for h in history[:-1]),
               "missing or repeated flight for "+key)
        for i,entry in enumerate(history,1):
            if key != FAILED_KEY:
                completed_trial(entry)
            error = entry.get("runtime_error") or entry.get("audit",{}).get("error")
            receipts.append(dict(key=key,attempt=i,status=entry["status"],run=entry.get("run"),
                                 safe_landing=entry.get("safe_landing"),runtime_closed=entry["runtime_closed"],
                                 error=error))
        row = history[-1]
        run = Path(row["run"]).resolve()
        expect(run.parent == ROOT/"logs" and run not in seen, "unexpected or reused run")
        seen.add(run)
        digest,clock = trial_evidence(key,row,run,ref)
        conditions[route].add(digest)
        timing.append(dict(cohort=folder.name,**clock))
        result = dict(route=route,round=number,arm=arm,status=row["status"],attempts=len(history),run=row["run"],
                      reference_s=ref["duration_s"],selected=ref.get("selected"),fallback=ref.get("fallback"),
                      predicted_confirm_s=ref["predicted"]["confirm_s"],predicted_p95_m=ref["predicted"]["p95_m"],
                      error=receipts[-1]["error"],increment_s=increment(task,arm))
        if row["status"] == "passed":
            data = measure(run,ref,row)
            data.update(details(run,row,ref,data))
            data.update({k:result[k] for k in ("fallback","predicted_confirm_s","predicted_p95_m","increment_s")})
            expect(data["condition"] == digest and data["handoff_ms"] == clock["handoff_ms"],
                   "inconsistent condition or handoff")
            measured[key] = data
            result.update({k:v for k,v in data.items() if not isinstance(v,(dict,list))})
            if data["observed"] and data["confirm_s"] is not None:
                matched[route,number][arm] = data
            else:
                result["status"] = "unconfirmed"
        records.append(result)
        if len(records)%30 == 0:
            print("Audited",len(records),flush=True)
    expect(len(seen) == 270 and all(len(values)==1 for values in conditions.values())
           and sum(t["stage"]=="takeoff" for t in timing)==1, "mixed conditions or incomplete denominator")
    pairs,contrasts = compare(design,matched)
    outcome = lambda group: dict(Counter(r["status"] for r in group))
    summary = dict(requested=len(records),stage=design["stage"],outcomes=outcome(records),attempts=outcome(receipts),
                   by_arm={a:outcome(r for r in records if r["arm"]==a) for a in design["arms"]},
                   failures=dict(Counter(r["error"] or "unclassified" for r in records
                                         if r["status"] not in ("passed","unconfirmed"))),
                   flights=len(seen),reference_started=sum(t["stage"]!="takeoff" for t in timing),
                   audited=len(measured),reexits=sum(v["reexit"] is True for v in measured.values()))
    report = dict(**summary,runs=measured,contrasts=contrasts,design_sha256=DESIGN_SHA,
                  recovery=ledger["recovery"],recovery_timing=timing,
                  planning_wall_s={r:t["planning_wall_s"] for r,t in design["routes"].items()},
                  campaign=provenance(folder/"campaign.json"),verifier=provenance(Path(__file__).resolve()),
                  metric_source=provenance(ROOT/"python/verify_g4_refined.py"),
                  evidence_source=provenance(ROOT/"python/g4_continuation_evidence.py"))
    columns = list(dict.fromkeys(k for row in records for k in row))
    write_csv(folder/"runs.csv",[{k:r.get(k) for k in columns} for r in records])
    write_csv(folder/"attempts.csv",receipts)
    write_csv(folder/"pairs.csv",pairs)
    write_json(folder/"verified.json",report)
    print(summary)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original","recovery","suffix","folder"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    verify(args.original.resolve(),args.recovery.resolve(),args.suffix.resolve(),args.folder.resolve())
