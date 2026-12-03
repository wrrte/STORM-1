"""Evaluate the live Frostbite critic on the shared contexts during training."""

import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np

from frostbite_coverage import write_json
from training_branches import capture_rng_state, restore_rng_state
from .eval_frostbite_value import (
    DEFAULT_ALIGNMENT_SEED, DEFAULT_CONTEXT_DATA, DEFAULT_TEMPLATE_DIR,
    evaluate_values, load_templates, prepare_contexts,
)
from .frostbite_value_stats import correlations


ALIGNMENT_INTERVAL = 10_000
METRICS = ("spearman", "kendall")
KV_CACHE_FIELDS = ("_projected_cache_active", "_cache_position", "_projected_cache", "kv_cache_list")


class PeriodicFrostbiteAlignment:
    def __init__(self, run_dir, resume_step=0):
        run_dir = Path(run_dir)
        self.run_name = run_dir.name
        self.directory = run_dir / "value_alignment"
        self.data_path = DEFAULT_CONTEXT_DATA
        if not self.data_path.is_file():
            raise FileNotFoundError(f"Missing shared Frostbite alignment dataset: {self.data_path}")
        with np.load(self.data_path, allow_pickle=False) as panel:
            data = {key: panel[key] for key in panel.files}
        self.blocks, self.metadata = prepare_contexts(data)
        ram = data["ram"]
        if ram.shape != (len(data["obs"]), 128) or np.all(ram == 0, axis=1).any():
            raise ValueError(f"Invalid Frostbite RAM in {self.data_path}")
        self.data = {key: data[key] for key in ("obs", "action")}
        self.templates = load_templates(DEFAULT_TEMPLATE_DIR)
        self.protocol = dict(data_path=str(self.data_path), data_sha256=hashlib.sha256(self.data_path.read_bytes()).hexdigest(),
                             seed=DEFAULT_ALIGNMENT_SEED, collected_frames=len(self.data["obs"]))
        self.directory.mkdir(parents=True, exist_ok=True)
        # A retry can roll back farther than the last published score. Keep old
        # score files available without presenting them as results for this attempt.
        archive = self.directory / "prior_attempts" / uuid4().hex
        for path in sorted(self.directory.glob("step_*")):
            step = path.name.removeprefix("step_")
            if step.isdecimal() and int(step) > resume_step:
                archive.mkdir(parents=True, exist_ok=True)
                path.rename(archive / path.name)

    def maybe_evaluate(self, step, world_model, agent, logger):
        if step <= 0 or step % ALIGNMENT_INTERVAL:
            return
        print(f"Measuring Frostbite critic alignment at {step:,} environment steps", flush=True)
        modes = [(module, module.training) for model in (world_model, agent) for module in model.modules()]
        transformer = world_model.storm_transformer
        cache = {key: vars(transformer)[key] for key in KV_CACHE_FIELDS if key in vars(transformer)}
        rng = capture_rng_state()
        try:
            world_model.eval()
            agent.eval()
            values = evaluate_values(world_model, agent, self.data, self.templates, self.blocks, DEFAULT_ALIGNMENT_SEED)
        finally:
            restore_rng_state(rng)
            for module, mode in modes:
                module.training = mode
            for key in KV_CACHE_FIELDS:
                if key in cache:
                    setattr(transformer, key, cache[key])
                else:
                    vars(transformer).pop(key, None)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite Frostbite critic values at step {step}")
        per_context = correlations(values)
        metrics = {}
        for index, name in enumerate(METRICS):
            defined = per_context[np.isfinite(per_context[:, index]), index]
            metrics[name] = dict(mean=float(defined.mean()) if len(defined) else None,
                                 n=len(defined), undefined_contexts=len(values) - len(defined))
        result = dict(mode="single", run_name=self.run_name, checkpoint_step=step, metrics=metrics,
                      evaluated_frames=len(values), evaluated_blocks=len(self.blocks),
                      evaluated_episodes=len(np.unique(self.metadata["episode_id"])))
        target = self.directory / f"step_{step}"
        with TemporaryDirectory(prefix=".alignment-", dir=self.directory) as temporary:
            output = Path(temporary)
            np.savez_compressed(output / "model_values.npz", values=values, run_name=np.array(self.run_name),
                                **self.metadata)
            write_json(output / "statistics.json", result)
            write_json(output / "protocol.json", dict(**self.protocol, checkpoint_step=step))
            os.replace(output, target)
        logger.log("frostbite_alignment/env_step", step)
        for name, metric in metrics.items():
            if metric["mean"] is not None:
                logger.log(f"frostbite_alignment/{name}", metric["mean"])
        print(f"Frostbite critic alignment at {step:,} steps: {target / 'statistics.json'}", flush=True)
