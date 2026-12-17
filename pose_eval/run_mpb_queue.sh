#!/bin/sh
# Multi-pose base fit: seeds, motion split and two more bodies (see multi_pose_base_ab.py).
PY=../.venv/Scripts/python.exe
$PY multi_pose_base_ab.py final mp75a_m10x3_p100_b --tag r2
$PY multi_pose_base_ab.py final orig bind_m10x3 mp25a_m10x3_b mp75a_m10x3_p100 mp75a_m10x3_p100_b --seeds 101,102 --tag r2
$PY multi_pose_base_ab.py final orig mp25a_m10x3_b mp75a_m10x3_p100 --split 40 --tag r2
$PY multi_pose_base_ab.py mannequin orig bind_m10x3 mp25a_m10x3_b mp75a_m10x3_p100 --tag r2
$PY multi_pose_base_ab.py mpb_smplx_female_mean orig bind_m10x3 mp25a_m10x3_b mp75a_m10x3_p100 --tag r2
