"""Preserve an interrupted, logless dispatch separately and resume the exact G4 holdout schedule."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil

from dual_target_control.simulator import port_open
from run_g3_retiming import ROOT, provenance, read_json, write_json
from run_g4_attitude import fly, schedule, completed_trial


INTERRUPTED = "3/fresh-3via-03/curvature"
ORIGINAL = "9cab87d2e6f027aa5f78406e87db85b9f677607c9a6c13e4e23755e3862504e0"
DESIGN = "0391ef0b40c9f616b91366e44c5d6a320f659dd194572230ba1e89f9fa6279b7"
LAST_UE = "f45346971f611dfefd0ad20049c2e839d14e28a6da6aeb262927b7c5314353eb"
LAST_RUN = "dual_target_airsim_20261221_175339_877767"


def require(yes, message):
    if not yes:
        raise ValueError(message)


def prefix(source):
    require(provenance(source/"campaign.json")["sha256"]==ORIGINAL and
            provenance(source/"design.json")["sha256"]==DESIGN, "Changed original ledger or design")
    study = read_json(source/"design.json")
    old = read_json(source/"campaign.json")
    keys = list(old["results"])
    expected = [k for k,*_ in schedule(study)]
    require(keys==expected[:205] and len(expected)==270 and keys[-1]==INTERRUPTED
            and old["design_sha256"]==DESIGN and "finished" not in old,"Unexpected interruption")
    interrupted = old["results"].pop(INTERRUPTED)
    require(len(interrupted)==1 and interrupted[0]["status"]=="running" and not interrupted[0].get("run")
            and Path(old["results"][keys[-2]][-1]["run"]).name==LAST_RUN, "Unexpected partial attempt")
    for history in old["results"].values():
        for entry in history:
            completed_trial(entry)
    return old,interrupted,expected


def resume(source,dest,launch):
    require(source.parent==dest.parent and source.name=="attitude_holdout_v1"
            and dest.name=="attitude_holdout_resumed_v1","Use the separate resumed directory")
    kept,interrupted,expected = prefix(source)
    if not dest.exists():
        require(not port_open("127.0.0.1",41460),"This experiment needs a fresh simulator")
        latest = max((ROOT/"logs").glob("dual_target_airsim_*/"),key=lambda p:p.name)
        log = ROOT/"logs/dual_target_control_ue.log"
        require(latest.name==LAST_RUN and provenance(log)["sha256"]==LAST_UE
                and not (source/"campaign.tmp").exists(),"Check for a later trace before resuming")
        receipt = dict(original_campaign=provenance(source/"campaign.json"),design_sha256=DESIGN,
                       interrupted_key=INTERRUPTED,interrupted_attempt=interrupted,
                       latest_prior_run=latest.name,latest_prior_ue_log_sha256=LAST_UE,
                       port_in_use=False,matching_log=None,landing_verified=None,
                       runtime_closed_verified=None,observed_at=datetime.now(timezone.utc).isoformat(),
                       preserved_keys=list(kept["results"]),remaining_keys=expected[204:],
                       script=provenance(Path(__file__).resolve()))
        print("Keeping 204 completed outcomes. Interrupted dispatch retained separately.",flush=True)
        if not launch:
            return
        dest.mkdir()
        for name in ("design.json","design.sha256","frozen.json"):
            shutil.copyfile(source/name,dest/name)
        shutil.copytree(source/"source",dest/"source")
        shutil.copyfile(log,dest/"previous_ue.log")
        write_json(dest/"interruption.json",receipt)
        write_json(dest/"campaign.json",kept)
    check(source,dest,False)
    if launch:
        require(not port_open("127.0.0.1",41460),"This experiment needs a fresh simulator")
        fly(dest)
        check(source,dest,True)


def check(source,dest,finished=True):
    kept,interrupted,expected = prefix(source)
    receipt = read_json(dest/"interruption.json")
    current = read_json(dest/"campaign.json")
    require(receipt["original_campaign"]==provenance(source/"campaign.json")
            and receipt["interrupted_key"]==INTERRUPTED and receipt["interrupted_attempt"]==interrupted
            and receipt["preserved_keys"]==list(kept["results"]) and receipt["remaining_keys"]==expected[204:]
            and receipt["matching_log"] is receipt["landing_verified"] is receipt["runtime_closed_verified"] is None
            and receipt["script"]==provenance(Path(__file__).resolve()) and receipt["port_in_use"] is False
            and provenance(dest/"previous_ue.log")["sha256"]==receipt["latest_prior_ue_log_sha256"]==LAST_UE
            and receipt["latest_prior_run"]==LAST_RUN, "Changed interruption evidence")
    require(current["design_sha256"]==receipt["design_sha256"]==provenance(dest/"design.json")["sha256"]==DESIGN
            and current["started"]==kept["started"] and list(current["results"])==expected[:len(current["results"])]
            and all(current["results"][k]==v for k,v in kept["results"].items()),"Changed schedule or history")
    if finished:
        require(current["finished"] and list(current["results"])==expected,"Incomplete schedule")
        require(datetime.fromisoformat(current["results"][INTERRUPTED][0]["started"]) >
                datetime.fromisoformat(receipt["observed_at"]), "Inconsistent restart")
    return receipt


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("dest",type=Path)
    parser.add_argument("--airsim",action="store_true")
    args=parser.parse_args()
    resume(args.source.resolve(),args.dest.resolve(),args.airsim)
