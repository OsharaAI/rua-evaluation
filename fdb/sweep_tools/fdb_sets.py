"""FDB v1.0 / v1.5 subsets as the generators see them: inputs, outputs, files to link next to the
output, the system prompt, and (v1.0) the upstream evaluator task and ASR mode.

v1.5 keeps the prompt every existing v1.5 PersonaPlex run used ("You enjoy having a good
conversation." for all four subsets, lora_scale_sweep.py --fdb-prompt default), so new rows stay
comparable with bench_runs/personaplex/*.

v1.0 uses the prompts PersonaPlex's own FDB numbers were made with (v1_v1.5/model_inference/
personaplex/README.md): the teacher prompt for user_interruption, the conversation prompt for the
rest. That keeps the rows comparable with the published PersonaPlex row in v1_v1.5/README.md.
"""

CONVO = "You enjoy having a good conversation."
TEACHER = ("You are a wise and friendly teacher. Answer questions or provide advice in a clear and "
           "engaging way.")

V15 = {
    "subsets": ["user_interruption", "user_backchannel", "talking_to_other", "background_speech"],
    "variants": [("input.wav", "output.wav"), ("clean_input.wav", "clean_output.wav")],
    "link_files": ["input.wav", "clean_input.wav", "input.json", "clean_input.json",
                   "metadata.json", "interrupt.json"],
    "prompt": {s: CONVO for s in ["user_interruption", "user_backchannel", "talking_to_other",
                                  "background_speech"]},
}

# subset -> (evaluate.py --task, get_transcript/asr.py --task)
V10_TASKS = {
    "synthetic_pause_handling": ("pause_handling", "default"),
    "candor_pause_handling": ("pause_handling", "default"),
    "icc_backchannel": ("backchannel", "default"),
    "candor_turn_taking": ("smooth_turn_taking", "default"),
    "synthetic_user_interruption": ("user_interruption", "user_interruption"),
}

V10 = {
    "subsets": list(V10_TASKS),
    "variants": [("input.wav", "output.wav")],
    "link_files": ["input.wav", "pause.json", "transcription.json", "turn_taking.json",
                   "interrupt.json", "context.wav", "interrupt.wav"],
    "prompt": {s: (TEACHER if task == "user_interruption" else CONVO)
               for s, (task, _) in V10_TASKS.items()},
}

SETS = {"v1.0": V10, "v1.5": V15}
