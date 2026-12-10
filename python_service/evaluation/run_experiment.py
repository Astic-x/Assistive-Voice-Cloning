"""Scripted A/B + ablation runner. (TODO)

Usage idea:  python -m python_service.evaluation.run_experiment --engine xtts --dsp-config full
Loops over seeds and manifest speakers/prompts, writes one CSV row per utterance to results/.
Running it for BOTH engines shows whether the DSP effect holds across two architectures.
"""
