"""Opt-in recording of actual Frostbite actor–critic imagination batches."""

from pathlib import Path
import json
import os
import uuid

import numpy as np


TRACE_VERSION = 1
CHECKPOINT_FILE = "context_coverage.json"
RAM_INFO_KEY = "frostbite_ram77"
ALIGNMENT_STEPS = (50_000, 70_000)
RETRIEVAL = "JointTrainAgent.Retrieval."


def coverage_overrides(overrides):
    baseline = {RETRIEVAL + "enable": False, RETRIEVAL + "save_warmup": False,
                RETRIEVAL + "warmup_offset_pairs": [], RETRIEVAL + "hash_target_pairs": []}
    for key, value in baseline.items():
        if key in overrides and overrides[key] != value:
            raise ValueError(f"--context-coverage cannot be combined with {key}={overrides[key]!r}")
    return {**overrides, **baseline}


def validate_coverage_config(conf, env_name):
    settings = conf.JointTrainAgent
    if env_name != "ALE/Frostbite-v5":
        raise ValueError("--context-coverage requires ALE/Frostbite-v5")
    if conf.Task != "JointTrainAgent" or settings.NumEnvs != 1 or settings.ImagineContextLength != 8:
        raise ValueError("--context-coverage requires JointTrainAgent, NumEnvs=1 and ImagineContextLength=8")
    if settings.UseDemonstration or settings.Retrieval.enable is not False:
        raise ValueError("--context-coverage requires pure STORM without demonstrations")


def sampled_endpoint_ids(replay, starts, envs, context_length, latest_id):
    """Resolve physical replay slots now, before any of them can be overwritten."""
    if np.any(envs != 0):
        raise ValueError("Frostbite coverage expects one environment and online replay samples")
    ends = starts + context_length - 1
    ages = (replay.last_pointer - ends) % replay.max_length
    start_ages = (replay.last_pointer - starts) % replay.max_length
    if np.any(ages >= replay.length) or np.any(start_ages >= replay.length):
        raise ValueError("Sampled replay slot is outside the recorded Frostbite trace")
    return latest_id - ages, start_ages - ages == context_length - 1


def write_json(path, value):
    from queue_train import write_atomic
    write_atomic(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


class CoverageRecorder:
    def __init__(self, directory, *, run_name, seed, context_length, batch_size,
                 resume_from=None, resume_step=0, chunk_size=512):
        self.directory = Path(directory)
        self.metadata = dict(version=TRACE_VERSION, run_name=run_name, seed=seed,
                             context_length=context_length, batch_size=batch_size)
        self.chunk_size = chunk_size
        self.session = uuid.uuid4().hex
        self.parts = []
        self.next_step = self.episode = self.life = 0
        self.at_episode_end = True
        if resume_from is not None:
            path = Path(resume_from) / CHECKPOINT_FILE
            if not path.is_file():
                raise ValueError(f"Missing Frostbite coverage trace state in {resume_from}; start a fresh recorded run")
            state = json.loads(path.read_text())
            if state["metadata"] != self.metadata or state["next_step"] != resume_step:
                raise ValueError("Frostbite coverage checkpoint does not match the run and replay step")
            self.parts = state["parts"]
            if any(not (self.directory / part).is_file() for part in self.parts):
                raise ValueError("Missing Frostbite context coverage trace parts; restore the recorded run directory")
            self.next_step = resume_step
            # Normal queue resumes occur at episode boundaries. An environment
            # reset after a mid-episode checkpoint must start a new episode ID.
            self.episode = state["episode"] + int(not state["at_episode_end"])
            self.life = state["life"] + int(not state["at_episode_end"])
        elif resume_step:
            raise ValueError("Resuming coverage requires its matching checkpoint")
        self.directory.mkdir(parents=True, exist_ok=True)
        self.transitions = []
        self.batches = []
        self.publish()

    def publish(self):
        write_json(self.directory / "manifest.json", {**self.metadata, "parts": self.parts,
                                                      "recorded_steps": self.next_step})

    def record_transition(self, transition_id, obs, current_info, action, reward, done, truncated, info):
        if transition_id != self.next_step:
            raise ValueError("Frostbite coverage transition IDs must be contiguous")
        if len(self.transitions) >= self.chunk_size:
            self.flush()
        # Gymnasium same-step autoreset puts the outgoing terminal info in final_info.
        final_info = info.get("final_info", [None])[0]
        life_lost = bool(final_info.get("life_loss", False) if final_info is not None else info["life_loss"][0])
        terminated, truncated = bool(done[0]), bool(truncated[0])
        self.transitions.append((obs[0].copy(), int(current_info[RAM_INFO_KEY][0]), int(action[0]),
                                 float(reward[0]), self.episode, self.life, terminated, truncated, life_lost))
        self.next_step += 1
        self.at_episode_end = terminated or truncated
        self.episode += int(self.at_episode_end)
        self.life += int(self.at_episode_end or life_lost)

    def record_batch(self, replay, starts, envs):
        endpoints, contiguous = sampled_endpoint_ids(replay, starts, envs, self.metadata["context_length"],
                                                     self.next_step - 1)
        if len(endpoints) != self.metadata["batch_size"]:
            raise ValueError("Unexpected Frostbite imagination batch size")
        self.batches.append((self.next_step, endpoints, contiguous))

    def flush(self):
        if not self.transitions:
            return
        start = self.next_step - len(self.transitions)
        part = f"{start:09d}-{self.next_step:09d}-{self.session}.npz"
        path = self.directory / part
        temporary = path.with_suffix(".tmp")
        obs, ram, action, rewards, episode, life, terminated, truncated, life_lost = zip(*self.transitions)
        if self.batches:
            steps, endpoints, contiguous = zip(*self.batches)
        else:
            steps = ()
            endpoints = np.empty((0, self.metadata["batch_size"]), dtype=np.int32)
            contiguous = np.empty_like(endpoints, dtype=bool)
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, start=np.int64(start), obs=np.stack(obs), ram77=np.array(ram, dtype=np.uint8),
                                action=np.array(action, dtype=np.int16), reward=np.array(rewards, dtype=np.float32),
                                episode=np.array(episode, dtype=np.int32), life=np.array(life, dtype=np.int32),
                                terminated=np.array(terminated), truncated=np.array(truncated), life_loss=np.array(life_lost),
                                steps=np.array(steps, dtype=np.int64), endpoints=np.array(endpoints, dtype=np.int32),
                                contiguous=np.array(contiguous, dtype=bool))
        os.replace(temporary, path)
        self.parts.append(part)
        self.publish()
        self.transitions.clear()
        self.batches.clear()

    def checkpoint(self, directory, next_step):
        if self.next_step != next_step:
            raise ValueError("Frostbite coverage trace is out of sync with the checkpoint")
        self.flush()
        write_json(Path(directory) / CHECKPOINT_FILE, dict(metadata=self.metadata, next_step=self.next_step,
                   parts=self.parts, episode=self.episode, life=self.life, at_episode_end=self.at_episode_end))
