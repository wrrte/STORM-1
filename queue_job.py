"""Execute one claimed experiment, retaining branch progress and warmup provenance."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

from queue_train import NO_BRANCH_NEEDED, ROOT, TrainingQueue, WorkerControl, write_atomic


def stage_run_name(command):
    name = command[command.index('-n') + 1]
    if '--context-coverage' in command:
        return name + '_X'
    if '--branch_experiment' in command:
        return name + '_' + command[command.index('--branch_experiment') + 1]
    return name + '_Shared'


def resume_command(command, *, root=ROOT):
    command = list(command)
    locator = root / 'ckpt' / stage_run_name(command) / 'queue_resume.json'
    if locator.exists():
        record = json.loads(locator.read_text())
        checkpoint = Path(record['checkpoint'])
        if not checkpoint.is_relative_to(locator.parent.resolve()):
            raise ValueError('Invalid queue resume locator')
        if all((checkpoint / name).is_file() for name in ('training_state.pt', 'replay_buffer.npz')):
            if '--resume_from' in command:
                command[command.index('--resume_from') + 1] = str(checkpoint)
            else:
                command += ['--resume_from', str(checkpoint)]
            if '--rebuild_retrieval_on_resume' in command:
                command.remove('--rebuild_retrieval_on_resume')
    return command


class JobRunner:
    def __init__(self, queue, job, root=ROOT, *, control=None):
        self.queue, self.job, self.root = queue, job, Path(root)
        self.control = control
        self.stopping = False
        self.ran_branch = False
        self.child = None
        self.fds = tuple(int(fd) for fd in os.environ.get('STORM_QUEUE_FDS', '').split(',') if fd)

    def stop(self, *_):
        self.stopping = True

    def has_completion_marker(self, command, stage):
        marker = self.root / 'ckpt' / stage_run_name(command) / 'queue_stage_complete.json'
        return marker.exists() and json.loads(marker.read_text()).get('stage') == f"{self.job['id']}:{stage}"

    def execute(self, command, stage, *, collect=False):
        """Return the trainer exit code, or None if a stop request prevented launch."""
        if self.stopping:
            return 143
        env = {**os.environ, 'STORM_QUEUE_JOB': self.job['id'],
               'STORM_QUEUE_STAGE': f"{self.job['id']}:{stage}",
               'STORM_GPU_TYPE': self.job['gpu_type'],
               'STORM_QUEUE_COLLECT_ONLY': '1' if collect else '0'}
        if self.job.get('seed_fill') and not self.job.get('fill_reference'):
            # Keep all local W&B attempts with the candidate, including interrupted runs.
            log_dir = self.root / 'runs' / stage_run_name(command)
            log_dir.mkdir(parents=True, exist_ok=True)
            env['WANDB_DIR'] = str(log_dir)
        command = resume_command(command, root=self.root)
        start = self.control.allow_start() if self.control is not None else nullcontext(True)
        with start as allowed:
            if not allowed:
                return None
            print(f"[{self.job['gpu_type']}] {stage}: {' '.join(command[:5])}", flush=True)
            self.child = subprocess.Popen(command, cwd=self.root, env=env, start_new_session=True, pass_fds=self.fds)
        deadline = None
        try:
            while self.child.poll() is None:
                if self.stopping and deadline is None:
                    os.killpg(self.child.pid, signal.SIGTERM)
                    deadline = time.monotonic() + max(0, float(os.environ.get("STORM_QUEUE_STOP_GRACE", "120")))
                if deadline is not None and time.monotonic() >= deadline:
                    os.killpg(self.child.pid, signal.SIGKILL)
                    break
                time.sleep(0.2)
            return self.child.wait()
        finally:
            # Reap environment subprocesses even when the trainer failed.
            try:
                os.killpg(self.child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            self.child = None

    def run(self, *, once=False):
        from warmup_catalog import discover, choose_warmup, request_config, branch_commands, prune_replaced
        job, queue = self.job, self.queue
        if (self.control is not None and self.control.stop_file.exists()
                and not (job.get('seed_fill') and 'baseline' in job.get('completed_branches', ()))):
            return 0
        if job.get('context_coverage') and not job.get('plan'):
            directory = queue.directory / 'requests' / job['id']
            directory.mkdir(parents=True, exist_ok=True)
            config = directory / 'context_coverage.yaml'
            write_atomic(config, request_config(job).dump())
            job['plan'] = {'baseline': [job['python'], '-u', str(self.root / 'train.py'),
                '-n', job['name'], '-seed', str(job['seed']), '-config_path', str(config),
                '-env_name', f"ALE/{job['game']}-v5", '-trajectory_path',
                str(self.root / 'D_TRAJ' / f"{job['game']}.pkl"), '--context-coverage']}
            queue.update_job(job)
        if not job.get('plan'):
            def inventory():
                return discover(job['gpu_type'], root=self.root, queue_dir=queue.directory,
                                seed_dir=queue.seed_directory, candidate_id=job['id'])

            report = inventory()
            if job.get('fill_reference'):
                report['available'] = [r for r in report['available'] if r['source'] == job['fill_reference']]
            record, incompatible = choose_warmup(job, report)
            if record is None and job.get('fill_reference'):
                raise ValueError(f"Original shared warmup unavailable or incompatible: {job['fill_reference']}")
            if record is None:
                conf = request_config(job)
                conf.JointTrainAgent.Retrieval.enable = ['baseline']
                conf.JointTrainAgent.Retrieval.save_warmup = True
                conf.JointTrainAgent.Retrieval.warmup_offset_pairs = []
                conf.JointTrainAgent.Retrieval.hash_target_pairs = []
                directory = queue.directory / 'requests' / job['id']
                directory.mkdir(parents=True, exist_ok=True)
                config = directory / 'collector.yaml'
                write_atomic(config, conf.dump())
                name = job['name'] + '_collector'
                trajectory = self.root / 'D_TRAJ' / f"{job['game']}.pkl"
                if job['game'] == 'Freeway' and not trajectory.exists():
                    trajectory = self.root / 'Freeway.pkl'
                command = [job['python'], '-u', str(self.root / 'train.py'), '-n', name,
                           '-seed', str(job['seed']), '-config_path', str(config),
                           '-env_name', f"ALE/{job['game']}-v5",
                           '-trajectory_path', str(trajectory)]
                if not self.has_completion_marker(command, 'collect'):
                    code = self.execute(command, 'collect', collect=True)
                    if code is None:
                        return 0
                    if code or self.stopping:
                        return code or 143
                report = inventory()
                record, _ = choose_warmup(job, report)
                if record is None:
                    raise ValueError('Collector completed without publishing a compatible shared warmup')
            if self.stopping:
                return 143
            job['warmup_source'] = record['source']
            job['resume_warmup'] = record['resume_warmup']
            job['plan'] = branch_commands(job, record, root=self.root)
            queue.update_job(job)  # Pin the source and exact plan before training starts.
            if not job.get('seed_fill'):
                for source in prune_replaced(job, record, incompatible, queue, root=self.root):
                    print(f"Removed replaced incompatible warmup: {source}", flush=True)
        completed = job.setdefault('completed_branches', [])
        for stage, command in job['plan'].items():
            if stage in completed:
                continue
            if not self.has_completion_marker(command, stage):
                if once and self.ran_branch:
                    break
                code = self.execute(command, stage)
                if code is None:
                    break
                if code or self.stopping:
                    return code or 143
                self.ran_branch = True
            completed.append(stage)
            queue.update_job(job)
            if not job.get('seed_fill'):
                self.archive_completed()
        if job.get('seed_fill') and 'baseline' in completed:
            from enqueue_five_seeds import record_baseline
            record_baseline(queue, job, root=self.root)
            # A committed screening decision may have accepted earlier candidates too.
            self.archive_completed()
        return 0

    def archive_completed(self):
        if (self.job.get('gpu_type') != 'A6000' or socket.gethostname().split('.')[0].upper() != 'A6000'
                or self.root != ROOT or self.queue.directory != ROOT / 'training_queue'):
            return
        # warmup_catalog already adds the shared training helpers to sys.path.
        try:
            from archive_100k import launch
            launch(ROOT, self.queue.directory, self.job['id'])
        except ImportError as exc:
            print(f'NAS archive deferred: {exc}', file=sys.stderr, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queue-dir', type=Path, required=True)
    parser.add_argument('--job-id', required=True)
    parser.add_argument('--worker-key', help=argparse.SUPPRESS)
    parser.add_argument('--once', action='store_true', help='Run at most one unfinished training branch')
    args = parser.parse_args(argv)
    queue = TrainingQueue(args.queue_dir)
    with queue.connect() as db:
        row = db.execute("SELECT payload,status FROM jobs WHERE id=?", (args.job_id,)).fetchone()
    if row is None or row['status'] != 'running':
        parser.error('Job must already be claimed by a worker')
    control = WorkerControl(queue.directory, args.worker_key) if args.worker_key else None
    runner = JobRunner(queue, json.loads(row['payload']), control=control)
    handlers = {sig: signal.signal(sig, runner.stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    code = 1
    try:
        code = runner.run(once=args.once)
    except Exception as error:
        print(f"Job failed: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        with queue.connect() as db:
            queue.event(db, args.job_id, 'error', message=str(error))
    finally:
        if runner.stopping or code < 0 or code in (130, 143):
            status = 'pending'
        elif code:
            status = 'failed'
        elif runner.job.get('plan') and runner.job['plan'].keys() <= set(runner.job.get('completed_branches', ())):
            status = 'completed'
        else:
            status = 'pending'
        queue.finish(args.job_id, status, code)
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    if args.once and status == 'completed' and not runner.ran_branch:
        return NO_BRANCH_NEEDED
    return code if code >= 0 else 128 - code


if __name__ == '__main__':
    raise SystemExit(main())
