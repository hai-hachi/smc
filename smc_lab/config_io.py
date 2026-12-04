"""Validated JSON export/import for the SMC experiment laboratory.

Only configuration, selections and inspector preferences are serialized:
trajectories, user files and cached simulation state are never saved.
"""
from __future__ import annotations

from dataclasses import asdict, fields
import json
from .study import StudyConfig, PATHS, STARTS, CONTROLLERS

FORMAT_VERSION=1


def encode_config(cfg:StudyConfig, experiments, controllers, inspector=None)->str:
    cfg.validate()
    choices=[[str(p),str(c)] for p,c in experiments]
    if any(p not in PATHS or c not in STARTS for p,c in choices):
        raise ValueError("Unknown experiment selection")
    controllers=list(controllers)
    if any(c not in CONTROLLERS for c in controllers):
        raise ValueError("Unknown controller selection")
    selection=inspector or {"path":"straight","start":"a","controller":"II.2"}
    return json.dumps({
        "format":"scrobot-smc-study","version":FORMAT_VERSION,
        "study":asdict(cfg),"experiments":choices,
        "controllers":controllers,"inspector":selection,
    },indent=2,sort_keys=True,allow_nan=False)


def decode_config(raw:str)->dict:
    """Decode a configuration atomically before touching Streamlit state."""
    obj=json.loads(raw)
    if not isinstance(obj,dict) or obj.get("format")!="scrobot-smc-study" or obj.get("version")!=FORMAT_VERSION:
        raise ValueError("Not an SMC laboratory configuration (version 1)")
    study=obj.get("study")
    if not isinstance(study,dict):
        raise ValueError("Missing simulation settings")
    allowed={f.name for f in fields(StudyConfig)}
    unexpected=set(study)-allowed
    if unexpected:
        raise ValueError("Unknown settings: "+", ".join(sorted(unexpected)))
    cfg=StudyConfig(**study).validate()
    cases=obj.get("experiments",[])
    if not isinstance(cases,list):
        raise ValueError("Experiments must be a list")
    experiments=[]
    for entry in cases:
        if not isinstance(entry,(list,tuple)) or len(entry)!=2:
            raise ValueError("Each experiment must be [path, initial_pose]")
        p,c=entry
        if p=="square": p="rectilinear"  # migrate old saved experiments
        if p not in PATHS or c not in STARTS:
            raise ValueError(f"Unknown experiment {entry}")
        if (p,c) not in experiments:
            experiments.append((p,c))
    controls=obj.get("controllers",[])
    if not isinstance(controls,list) or any(c not in CONTROLLERS for c in controls):
        raise ValueError("Unknown controller selected")
    inspector=obj.get("inspector",{})
    if not isinstance(inspector,dict):
        raise ValueError("Inspector must be an object")
    path=inspector.get("path","straight")
    if path=="square":path="rectilinear"
    case=inspector.get("start","a")
    controller=inspector.get("controller","II.2")
    if path not in PATHS or case not in STARTS or controller not in CONTROLLERS:
        raise ValueError("Unknown inspector selection")
    return {"study":cfg,"experiments":experiments,"controllers":list(dict.fromkeys(controls)),
            "inspector":{"path":path,"start":case,"controller":controller}}
