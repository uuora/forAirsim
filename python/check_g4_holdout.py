"""Independently replay the locked PCG64 coordinate stream and verify parent references."""
import argparse
from collections import Counter
import hashlib
import json
from math import dist, hypot
from pathlib import Path

from check_g4_tables import check_reference, check_registration, read, require, sha256


def sample_routes(seed):
    import numpy as np
    stream = np.random.PCG64(seed)
    catalog = {}
    for via in (3,4,5):
        for number in range(1,4):
            route = [[4.,4.,.5]]
            for count in range(1,10001):
                # Reconstruct the U[0,1) doubles from raw 64-bit words.
                unit = [(int(stream.random_raw()) >> 11)*2.**-53 for _ in range(3)]
                point = [round(a+b*u,3) for a,b,u in zip((1.,1.,.65),(6.,6.,1.25),unit)]
                if not 1.5 <= dist(route[-1],point) <= 4.25 or any(dist(p,point)<.90 for p in route):
                    continue
                if len(route)>1:
                    u = [x-y for x,y in zip(route[-1],route[-2])]
                    v = [x-y for x,y in zip(point,route[-1])]
                    cos = sum(a*b for a,b in zip(u,v))/(hypot(*u)*hypot(*v))
                    if not -.6<=cos<=.9:
                        continue
                route.append(point)
                if len(route)==via+2:
                    break
            require(len(route)==via+2, "Incomplete rejection sampler")
            catalog[f"fresh-{via}via-{number:02}"] = dict(start=route[0], waypoints=route[1:], draws=count)
    return catalog


def check_holdout(folder, parent=None):
    summary = read(folder/"summary.json")
    protocol = summary["protocol"]
    check_registration(folder, protocol, summary)
    catalog = sample_routes(protocol["seed"])
    require(protocol["stage"]=="holdout" and catalog == protocol["catalog"]
            and list(catalog) == list(summary["routes"]), "Seed or route list changed")
    require(protocol["parent"] == protocol["inputs"][0], "Parent identity changed")
    prior = None
    if parent:
        require(sha256(parent/"design.json") == protocol["parent"]["sha256"], "Changed original design")
        prior = read(parent/"design.json")
        require(prior["catalog"] == catalog == read(parent/"frozen.json")["catalog"], "Parent sampler changed")
    inherited, ready, refusals = 0, 0, Counter()
    for name,task in summary["routes"].items():
        if task["status"] == "rejected":
            require(task["error"] and task["order"] == [], "Unexplained rejection")
            refusals[task["error"]] += 1
            continue
        require(not task["g2_reused"] and task["start"]==catalog[name]["start"]
                and task["waypoints"] == catalog[name]["waypoints"], "Inconsistent generation")
        check_reference(task, protocol["arms"])
        ready += 1
        if prior:
            source = prior["routes"][name]
            require(source["status"]=="ready" and not source["g2_reused"], "Invalid parent trial")
            for arm in ("g0", "g2", "rapid", "uniform", "curvature", "precision"):
                plan = source["base"] if arm=="g0" else source["references"][arm]["plan"]
                data = json.dumps(plan, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("ascii")
                ref = task["references"][arm]
                require(hashlib.sha256(data).hexdigest()==ref["plan_sha256"], "Changed inherited plan")
                if arm != "g0":
                    require(ref["translational_prediction"] == source["references"][arm]["predicted"],
                            "Changed translation forecast")
                inherited += 1
    return dict(seed=protocol["seed"], routes=len(catalog), ready=ready, rejections=dict(refusals),
                draws=sum(v["draws"] for v in catalog.values()),
                waypoint_count=sum(len(v["waypoints"]) for v in catalog.values()),
                checked_parent_references=inherited if parent else None,
                design_sha256=summary["design_sha256"], parent_sha256=protocol["parent"]["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--parent", type=Path)
    args = parser.parse_args()
    print(json.dumps(check_holdout(args.folder, args.parent), indent=2))
