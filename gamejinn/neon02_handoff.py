"""Hardware-lane preparation and frozen evaluator for NEON-LUDO-02.

Writes only fresh procedural references and visible development/confirmation
tasks. Old exported model outputs require separate target-specific approval.
The evaluator runs in a trusted process with the private confirmation seed.
"""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path

from .neon02 import (fresh_cases, case_manifest, native_training_examples, seed_commitment,
                     score, paired_cluster_test, fit_router, route_batch, digest)
from .verify import assess


def file_hash(path):
    with Path(path).open("rb") as f:
        h = sha256()
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
        return h.hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def write_rows(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True, allow_nan=False)+"\n")


def read_rows(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def visible_row(c):
    return {"case_id": c.id, "root": c.root, "competency": c.competency, "split": c.split,
            "visible": c.visible()}


def prepare(output, train_seed, dev_seed):
    if train_seed == dev_seed:
        raise ValueError("distinct seeds required")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows = list(native_training_examples(train_seed))
    groups = {
        "native_train": rows,
        "rq17_math_performance": [r for r in rows if r["competency"] in ("game_design_math","performance")],
        "rq19_visual_character": [r for r in rows if r["competency"] in ("character_design","art_assets")],
        "dev_visible": [visible_row(c) for c in fresh_cases("nl02_dev",dev_seed)],
    }
    files = {}
    for k,v in groups.items():
        path = output/(k+".jsonl")
        write_rows(path,v)
        files[k] = {"name":path.name,"records":len(v),"sha256":file_hash(path)}
    result = {"schema":"NEON-LUDO-02/hardware-handoff/v1",
              "training_source":"first-party procedural references only",
              "legacy_export_used":False,
              "train_seed_commitment":seed_commitment(train_seed),
              "dev_seed_commitment":seed_commitment(dev_seed),
              "train_case_manifest":case_manifest(fresh_cases("nl02_train",train_seed)),
              "dev_case_manifest":case_manifest(fresh_cases("nl02_dev",dev_seed)),
              "files":files}
    write_json(output/"manifest.json",result)
    return result


def freeze_manifest(policy, checkpoint, config, training_manifest, confirm_commitment):
    if len(confirm_commitment)!=64 or any(c not in "0123456789abcdef" for c in confirm_commitment):
        raise ValueError("invalid confirmation commitment")
    return {"schema":"NEON-LUDO-02/freeze/v1",
            "policy_sha256":file_hash(policy),"checkpoint_sha256":file_hash(checkpoint),
            "config_sha256":file_hash(config),"train_manifest_sha256":file_hash(training_manifest),
            "confirm_seed_commitment":confirm_commitment}


def check_frozen(freeze, policy, checkpoint, config, training_manifest):
    if freeze != freeze_manifest(policy,checkpoint,config,training_manifest,
                                  freeze["confirm_seed_commitment"]):
        raise PermissionError("frozen artifacts changed")


def checked_scores(cases, predictions):
    """Every case must have exactly one submitted answer. Missing answers fail."""
    cases = list(cases)
    expected = {c.id:c for c in cases}
    outputs = {}
    for row in predictions:
        key=row["case_id"]
        if key not in expected or key in outputs:
            raise ValueError("foreign or duplicate prediction ID")
        if not isinstance(row["answer"],str):
            raise ValueError("answer must be raw text")
        outputs[key]=row["answer"]
    out=[]
    for c in cases:
        passed=c.id in outputs and bool(assess(c,outputs[c.id])["pass"])
        out.append({"case_id":c.id,"root":c.root,"competency":c.competency,
                    "passed":passed,"submitted":c.id in outputs})
    return out


def paired_train(seed, local, api, *, penalty=0.0):
    """Score paired native task attempts; do not export teacher response text.

    Only use this after independently checking provider/model permissions
    for fitting the target routing policy, including derived labels.
    """
    cases=list(fresh_cases("nl02_train",seed))
    ll,aa=checked_scores(cases,local),checked_scores(cases,api)
    if not all(r["submitted"] for r in ll+aa):
        raise ValueError("complete paired attempts required")
    data=[{"split":"nl02_train","permitted_for_target":True,
           "competency":x["competency"],"local_pass":x["passed"],"api_pass":y["passed"]}
          for x,y in zip(ll,aa)]
    return {"schema":"NEON-LUDO-02/router/v1",
            "policy":fit_router(data,api_penalty=penalty),
            "train_cases_sha256":case_manifest(cases)["sha256"],
            "local_train":score(ll),"api_train":score(aa)}


def main():
    p=argparse.ArgumentParser()
    sp=p.add_subparsers(dest="cmd",required=True)
    prep=sp.add_parser("prepare")
    prep.add_argument("--train-seed",required=True); prep.add_argument("--dev-seed",required=True)
    prep.add_argument("--output",type=Path,required=True)
    fr=sp.add_parser("freeze")
    for k in ("policy","checkpoint","config","training-manifest"):
        fr.add_argument("--"+k,type=Path,required=True)
    fr.add_argument("--confirm-commitment",required=True)
    fr.add_argument("--output",type=Path,required=True)
    rt=sp.add_parser("fit-router")
    rt.add_argument("--train-seed",required=True)
    rt.add_argument("--local",type=Path,required=True); rt.add_argument("--api",type=Path,required=True)
    rt.add_argument("--rights-review",type=Path,required=True)
    rt.add_argument("--penalty",type=float,default=0.)
    rt.add_argument("--output",type=Path,required=True)
    for command in ("release","score"):
        q=sp.add_parser(command)
        q.add_argument("--split",choices=("nl02_dev","nl02_confirm"),required=True)
        q.add_argument("--seed-file",type=Path,required=True)
        for k in ("policy","checkpoint","config","training-manifest","freeze"):
            q.add_argument("--"+k,type=Path)
        q.add_argument("--output",type=Path,required=True)
        if command=="score":
            q.add_argument("--predictions",type=Path,required=True)
            q.add_argument("--baseline",type=Path)
    a=p.parse_args()
    if a.cmd=="prepare":
        prepare(a.output,a.train_seed,a.dev_seed)
        return
    if a.cmd=="freeze":
        write_json(a.output,freeze_manifest(a.policy,a.checkpoint,a.config,a.training_manifest,a.confirm_commitment))
        return
    if a.cmd=="fit-router":
        review=json.loads(a.rights_review.read_text(encoding="utf-8"))
        if (review.get("approved_for_derived_routing_labels") is not True
            or not str(review.get("reviewer","")).strip()
            or review.get("local_predictions_sha256") != file_hash(a.local)
            or review.get("api_predictions_sha256") != file_hash(a.api)):
            raise PermissionError("target-specific reviewed label permission required")
        result=paired_train(a.train_seed,read_rows(a.local),read_rows(a.api),penalty=a.penalty)
        result["rights_review_sha256"]=file_hash(a.rights_review)
        write_json(a.output,result)
        return
    seed=a.seed_file.read_text(encoding="utf-8").strip()
    kwargs={}
    if a.split=="nl02_confirm":
        if not all((a.policy,a.checkpoint,a.config,a.training_manifest,a.freeze)):
            raise PermissionError("confirmation requires frozen artifacts")
        f=json.loads(a.freeze.read_text(encoding="utf-8"))
        check_frozen(f,a.policy,a.checkpoint,a.config,a.training_manifest)
        kwargs={"commitment":f["confirm_seed_commitment"],"freeze":f}
    cases=list(fresh_cases(a.split,seed,**kwargs))
    if a.cmd=="release":
        write_rows(a.output,(visible_row(c) for c in cases))
    else:
        rows=checked_scores(cases,read_rows(a.predictions))
        result={"split":a.split,"score":score(rows),"case_manifest_sha256":case_manifest(cases)["sha256"],
                "predictions_sha256":file_hash(a.predictions),"rows":rows}
        if a.baseline:
            base=checked_scores(cases,read_rows(a.baseline))
            result["baseline"]=score(base)
            result["paired"]=paired_cluster_test(rows,base)
            result["baseline_predictions_sha256"]=file_hash(a.baseline)
        write_json(a.output,result)


if __name__=="__main__":
    main()
