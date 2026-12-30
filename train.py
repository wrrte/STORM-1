import gymnasium
import argparse
from tensorboardX import SummaryWriter
import cv2
import numpy as np
from einops import rearrange
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
from tqdm import tqdm
import copy
import colorama
import random
import json
import shutil
import pickle
import os
import socket

from utils import seed_np_torch, Logger, load_config, configure_performance
from replay_buffer import ReplayBuffer
import env_wrapper
import agents
from sub_models.functions_losses import symexp
from sub_models.precision import get_amp_dtype, evaluation_precisions
from sub_models.world_models import WorldModel, MSELoss
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from retrieval import RetrievalContextManager
from storm_dynamic_warmup import DynamicWarmup
from training_branches import (
    configure_storm_retrieval_run, parse_storm_training_args,
    save_storm_warmup_metadata, launch_storm_warmup_followup,
    capture_rng_state, launch_training_branches, save_final_models, restore_rng_state,
    rebuild_retrieval_for_resume,
)
import pandas as pd
import queue_checkpoint
from seed_screening import configure_seed_screen, SCREEN_REJECTED_EXIT_CODE

def check_dynamic_warmup(episode_rewards, window_size=20, multiplier=2.6):
    if len(episode_rewards) < window_size + 5: 
        return False
        
    s_rewards = pd.Series(list(episode_rewards))
    smoothed = s_rewards.rolling(window=5, min_periods=1).mean()
    
    rolling_mean = smoothed.rolling(window=window_size, min_periods=5).mean()
    rolling_std = smoothed.rolling(window=window_size, min_periods=5).std()
    
    upper_band = rolling_mean + (multiplier * rolling_std)
    upper_band = upper_band.fillna(float('inf'))
    
    if smoothed.iloc[-1] > upper_band.iloc[-1]:
        return True
    return False


def build_single_env(env_name, image_size, seed, *, context_coverage=False):
    env = gymnasium.make(env_name, full_action_space=False, render_mode="rgb_array", frameskip=1)
    env = env_wrapper.SeedEnvWrapper(env, seed=seed)
    env = env_wrapper.MaxLast2FrameSkipWrapper(env, skip=4)
    env = gymnasium.wrappers.ResizeObservation(env, shape=image_size)
    env = env_wrapper.LifeLossInfo(env)
    if context_coverage:
        env = env_wrapper.FrostbiteRamInfo(env)
    return env


def build_vec_env(env_name, image_size, num_envs, seed, *, context_coverage=False):
    # lambda pitfall refs to: https://python.plainenglish.io/python-pitfalls-with-variable-capture-dcfc113f39b7
    def lambda_generator(env_name, image_size):
        return lambda: build_single_env(env_name, image_size, seed, context_coverage=context_coverage)
    env_fns = []
    env_fns = [lambda_generator(env_name, image_size) for i in range(num_envs)]
    vec_env = gymnasium.vector.AsyncVectorEnv(env_fns=env_fns)
    return vec_env


def train_world_model_step(replay_buffer: ReplayBuffer, world_model: WorldModel, batch_size, demonstration_batch_size, batch_length, logger, agent=None, retrieval_manager=None, imagine_context_length=8, is_warmup=False):
    obs, action, reward, termination, base_indexes, base_envs = replay_buffer.sample(batch_size, demonstration_batch_size, batch_length)
    latent, dist_feat = world_model.update(obs, action, reward, termination, logger=logger)

    if agent is not None and retrieval_manager is not None and retrieval_manager.enabled:
        with torch.no_grad():
            agent_state = torch.cat([latent, dist_feat], dim=-1)
            v_t = agent.value(agent_state).squeeze(-1) # shape: (batch_size, batch_length)
            gamma = getattr(agent, "gamma", 0.995)
            num_trig = retrieval_manager.add_batch_transitions(v_t, reward, termination, gamma, base_indexes, base_envs, replay_buffer.max_length, skip_len=imagine_context_length, is_warmup=is_warmup)
            return num_trig
    return 0


@torch.no_grad()
def world_model_imagine_data(replay_buffer: ReplayBuffer,
                             world_model: WorldModel, agent: agents.ActorCriticAgent,
                             retrieval_manager,
                             imagine_batch_size, imagine_demonstration_batch_size,
                             imagine_context_length, imagine_batch_length,
                             log_video, logger, is_warmup=False, coverage_recorder=None,
                             flush_separate=False):
    '''
    Sample context from replay buffer, then imagine data with world model and agent
    '''
    world_model.eval()
    agent.eval()

    retrieved_count = 0
    lazy_hit_rate = 0.0
    if retrieval_manager is not None and retrieval_manager.enabled and not is_warmup:
        cfg = retrieval_manager.config
        schedule = getattr(retrieval_manager, "separate_replay", None)
        capacity = cfg.get("max_contexts", 256) if hasattr(cfg, "get") else getattr(cfg, "max_contexts", 256)
        if schedule is not None:
            capacity = min(capacity, imagine_batch_size)
        ret_obs, ret_action, candidates_before_max, avg_hit_rate, retrieved_weights, num_valid_anchors = retrieval_manager.retrieve_contexts(
            replay_buffer, world_model, 
            max_anchors=cfg.get("max_anchors", 10) if hasattr(cfg, "get") else getattr(cfg, "max_anchors", 10),
            multiplier=cfg.get("multiplier", 5) if hasattr(cfg, "get") else getattr(cfg, "multiplier", 5),
            target=cfg.get("target", 5) if hasattr(cfg, "get") else getattr(cfg, "target", 5),
            max_contexts=capacity,
            **({"flush_separate": flush_separate} if schedule is not None else {})
        )
        if schedule is not None:
            for name, value in schedule.metrics.items():
                logger.log("SeparateReplay/" + name, value)
        if ret_obs is not None:
            retrieved_count = ret_obs.shape[0]
            logger.log("Retrieval/candidates_before_max", candidates_before_max)
            logger.log("Retrieval/lazy_rebuild_hit_rate", avg_hit_rate)
            lazy_hit_rate = avg_hit_rate
            
    if retrieved_count > 0:
        cfg = retrieval_manager.config
        batch_reduction_mode = cfg.get("batch_size_reduction", "anchors") if hasattr(cfg, "get") else getattr(cfg, "batch_size_reduction", "anchors")
        
        if batch_reduction_mode == "retrieved":
            random_batch_size = max(0, imagine_batch_size - retrieved_count)
        elif batch_reduction_mode == "half":
            random_batch_size = max(0, imagine_batch_size - (retrieved_count+num_valid_anchors)//2)
        else:
            random_batch_size = max(0, imagine_batch_size - num_valid_anchors)
    else:
        random_batch_size = imagine_batch_size
            
    if random_batch_size > 0 or imagine_demonstration_batch_size > 0:
        sample_obs, sample_action, _, _, base_indexes, base_envs = replay_buffer.sample(
            random_batch_size, imagine_demonstration_batch_size, imagine_context_length)
        if coverage_recorder is not None:
            coverage_recorder.record_batch(replay_buffer, base_indexes, base_envs)
        batch_weights = torch.ones(sample_obs.shape[0], device=sample_obs.device, dtype=torch.float32)
    else:
        # Retrieval may consume the entire imagination batch.
        sample_obs, sample_action = ret_obs[:0], ret_action[:0]
        batch_weights = torch.empty(0, device=ret_obs.device, dtype=torch.float32)
        
    if retrieved_count > 0:
        sample_obs = torch.cat([sample_obs, ret_obs], dim=0)
        sample_action = torch.cat([sample_action, ret_action], dim=0)
        
        ret_weights = torch.tensor(retrieved_weights, device=sample_obs.device, dtype=torch.float32)
        batch_weights = torch.cat([batch_weights, ret_weights], dim=0)
        
        logger.log("Retrieval/retrieved_contexts", retrieved_count)
        logger.log("Retrieval/active_anchors_queue", len(retrieval_manager.active_anchors))
        
        if len(retrieval_manager.hash_memory) > 0:
            sizes = [len(b) for b in retrieval_manager.hash_memory.values()]
            avg_size = sum(sizes) / len(sizes)
            logger.log("Retrieval/avg_bucket_size", avg_size)
            logger.log("Retrieval/num_active_buckets", len(sizes))
            
            # Record bucket distribution occasionally (e.g., if sizes has items)
            # wandb histograms need a list of values
            logger.log("Retrieval/bucket_size_hist", np.array(sizes))
                
    final_batch_size = sample_obs.shape[0]

    latent, action, reward_hat, termination_hat = world_model.imagine_data(
        agent, sample_obs, sample_action,
        imagine_batch_size=final_batch_size,
        imagine_batch_length=imagine_batch_length,
        log_video=log_video,
        logger=logger
    )
    return latent, action, None, None, reward_hat, termination_hat, lazy_hit_rate, batch_weights


def joint_train_world_model_agent(env_name, max_steps, num_envs, image_size,
                                  replay_buffer: ReplayBuffer,
                                  world_model: WorldModel, agent: agents.ActorCriticAgent,
                                  train_dynamics_every_steps, train_agent_every_steps,
                                  batch_size, demonstration_batch_size, batch_length,
                                  imagine_batch_size, imagine_demonstration_batch_size,
                                  imagine_context_length, imagine_batch_length,
                                  save_every_steps, seed, logger,
                                  eval_mode="final_only", eval_every_steps=25000, eval_episodes=20, eval_start_step=0,
                                  resume_step=0, resume_last_rebuild_step=None,
                                  warmup_finished_resume=False, episode_rewards_resume=None,
                                  dynamic_warmup_met_step_resume=-1,
                                  retrieval_state_resume=None, rng_state_resume=None,
                                  branch_commands=None, eval_precision="auto", eval_seed=0,
                                  rebuild_retrieval_on_resume=False, seed_screen=None,
                                  on_world_model_update=None, save_final_checkpoint=True,
                                  preserve_rebuild_rng=False, coverage_recorder=None):
    if branch_commands is not None and num_envs != 1:
        raise ValueError("Shared warmup episode-boundary branching requires NumEnvs=1; parallel environments cannot be paused independently")

    # create ckpt dir
    os.makedirs(f"ckpt/{args.n}", exist_ok=True)

    # build vec env, not useful in the Atari100k setting
    # but when the max_steps is large, you can use parallel envs to speed up
    vec_env = build_vec_env(env_name, image_size, num_envs=num_envs, seed=seed,
                            context_coverage=coverage_recorder is not None)
    vec_env.action_space.seed(seed)
    print("Current env: " + colorama.Fore.YELLOW + f"{env_name}" + colorama.Style.RESET_ALL)

    # reset envs and variables
    sum_reward = np.zeros(num_envs)
    current_obs, current_info = vec_env.reset()
    context_obs = deque(maxlen=16)
    context_action = deque(maxlen=16)
    at_episode_boundary = True  # The freshly reset environment has no unfinished episode.
    waiting_to_branch = False
    
    warmup_finished = warmup_finished_resume
    dynamic_warmup_met_step = dynamic_warmup_met_step_resume
    episode_rewards = deque(episode_rewards_resume or [], maxlen=200)
    episode_rewards_changed = True
    
    # retrieval setup
    retrieval_config = conf.JointTrainAgent.Retrieval.clone()
    retrieval_config.defrost()
    if hasattr(retrieval_config, 'update'): # if it's a dict or omegaconf
        retrieval_config['context_length'] = imagine_context_length
    else: # if it's omegaconf DictConfig, we can set attribute
        setattr(retrieval_config, 'context_length', imagine_context_length)
        
    latent_dim = 32 * 32 # CategoricalDim * ClassDim for hashing only the single-frame latent
    retrieval_manager = RetrievalContextManager(
        num_envs=num_envs, config=retrieval_config, latent_dim=latent_dim,
        statistics_mode=getattr(getattr(conf, "Performance", None), "RetrievalStatisticsMode", "legacy"))
    if retrieval_state_resume is not None:
        method_changed = not retrieval_manager.hash_method_matches(retrieval_state_resume)
        unfitted = retrieval_manager.use_pca and retrieval_state_resume.get("hash_mean") is None
        if not warmup_finished_resume and unfitted:
            # An in-progress warmup uses the same random projection for both methods.
            method_changed = False
        if (retrieval_manager.enabled and not rebuild_retrieval_on_resume
                and (method_changed or (warmup_finished_resume and unfitted))):
            rebuild_retrieval_on_resume = True
            preserve_rebuild_rng = True
        retrieval_manager.load_state_dict(retrieval_state_resume,
                                          restore_hash=not (rebuild_retrieval_on_resume or method_changed))
    is_first_step = np.ones(num_envs, dtype=bool)

    # Rebuild retrieval hash buckets if resuming with retrieval enabled
    if (resume_step > 0 and retrieval_state_resume is None and retrieval_manager.enabled
            and replay_buffer.ready() and not rebuild_retrieval_on_resume):
        print(colorama.Fore.CYAN + "Rebuilding retrieval hash buckets from replay buffer..." + colorama.Style.RESET_ALL)
        retrieval_manager.rebuild_all_hash_buckets(replay_buffer, world_model, chunk_size=1024)

    # global rebuild tracking
    if resume_last_rebuild_step is not None:
        last_rebuild_step = resume_last_rebuild_step
    else:
        last_rebuild_step = -getattr(retrieval_config, "global_rebuild_cooldown", 2000)

    # signal-based checkpoint save
    save_requested = False
    signal_path = f"ckpt/{args.n}/SAVE_SIGNAL"

    # Constructors, environment resets, and optional index rebuilds may consume
    # randomness. Restore last, so both branches start with the identical state.
    if rng_state_resume is not None:
        restore_rng_state(rng_state_resume)

    pending_resume_rebuild = False
    if rebuild_retrieval_on_resume:
        # Raw sweep snapshots leave the collector's PCA/hash and RNG untouched.
        # Prepare every branch from the restored RNG, including the baseline,
        # so all variants of one checkpoint start after the same preparation.
        if rebuild_retrieval_for_resume(retrieval_manager, replay_buffer, world_model,
                                        preserve_rng=preserve_rebuild_rng):
            last_rebuild_step = resume_step
        else:
            pending_resume_rebuild = True
        logger.log("Retrieval/shared_warmup_ended_at_step", resume_step * num_envs)

    sweep = branch_commands if getattr(branch_commands, "is_warmup_sweep", False) else None
    if sweep is not None:
        sweep.initialize(resume_step)
        # Raw snapshots mark children ready to train. A resumed collector must
        # still track its pending targets independently of that child flag.
        warmup_finished = False

    warmup_steps_config = getattr(retrieval_config, "warmup_steps", 5000)
    use_dynamic = sweep.has_dynamic if sweep is not None else warmup_steps_config == -1
    dynamic = DynamicWarmup(retrieval_config, dynamic_warmup_met_step) if use_dynamic else None
    coverage_checkpoints = ()
    periodic_alignment = None
    if coverage_recorder is not None:
        from frostbite_coverage import ALIGNMENT_STEPS
        from probing.periodic_frostbite_alignment import ALIGNMENT_INTERVAL, PeriodicFrostbiteAlignment
        coverage_checkpoints = (*ALIGNMENT_STEPS, conf.JointTrainAgent.FinalEvalStep)
        if max_steps >= ALIGNMENT_INTERVAL:
            periodic_alignment = PeriodicFrostbiteAlignment(f"runs/{args.n}", resume_step * num_envs)

    # sample and train
    for total_steps in tqdm(range(resume_step, max_steps//num_envs)):
        current_total_steps = total_steps * num_envs
        if current_total_steps in coverage_checkpoints:
            save_numbered_models(f"ckpt/{args.n}", world_model, agent, total_steps)
        dynamic_ready = False
        if dynamic is not None and (sweep is not None or not warmup_finished):
            previous_detection = dynamic.detected_step
            dynamic_ready = dynamic.update(
                current_total_steps, episode_rewards, check_dynamic_warmup,
                rewards_changed=episode_rewards_changed,
            )
            dynamic_warmup_met_step = dynamic.detected_step
            if dynamic.detected_step != previous_detection:
                logger.log("Retrieval/dynamic_warmup_detected_at_step", dynamic.detected_step)
                logger.log("Retrieval/dynamic_warmup_target_step", dynamic.end_step)
                print(colorama.Fore.YELLOW + f"Dynamic warmup condition met at step {dynamic.detected_step}; "
                      f"target {dynamic.end_step}, then wait for the episode to end." + colorama.Style.RESET_ALL)

        if warmup_steps_config == -1:
            if not warmup_finished and dynamic_ready and at_episode_boundary:
                warmup_finished = True
                logger.log("Retrieval/warmup_ended_at_step", current_total_steps)
                print(colorama.Fore.YELLOW + f"Dynamic warmup finished at episode boundary {current_total_steps} "
                      f"(target {dynamic.end_step})." + colorama.Style.RESET_ALL)
                if branch_commands is None and retrieval_manager.enabled and replay_buffer.ready():
                    world_model.eval()
                    retrieval_manager.rebuild_all_hash_buckets(replay_buffer, world_model, chunk_size=1024)
                    last_rebuild_step = total_steps
            is_retrieval_warmup = not warmup_finished
        else:
            is_retrieval_warmup = not warmup_finished and (total_steps * num_envs) < warmup_steps_config

        if sweep is not None and at_episode_boundary:
            targets = sweep.due(current_total_steps, dynamic_ready=dynamic_ready)
            if targets:
                from storm_warmup_sweep import validate_branch_step
                validate_branch_step(conf, total_steps * num_envs)
                ckpt_dir = os.path.abspath(f"ckpt/{args.n}/shared_warmup_{total_steps}")
                snapshot_rng = capture_rng_state()
                try:
                    logger.log("Retrieval/shared_warmup_ended_at_step", total_steps * num_envs)
                    logger.flush_wandb()
                    save_full_checkpoint(
                        ckpt_dir, world_model, agent, replay_buffer, total_steps, logger,
                        last_rebuild_step, True, list(episode_rewards), dynamic_warmup_met_step,
                        retrieval_manager=retrieval_manager, shared_warmup=True,
                        rng_state_override=snapshot_rng,
                    )
                    queue_checkpoint.warmup_saved(ckpt_dir)
                    sweep.register_snapshot(ckpt_dir, total_steps * num_envs, targets,
                                            conf, args, retrieval_manager.statistics_signals,
                                            dynamic_state=dynamic.state_dict() if dynamic is not None else None)
                finally:
                    restore_rng_state(snapshot_rng)
            if sweep.complete:
                vec_env.close()
                logger.writer.close()
                import wandb
                wandb.finish()
                if os.environ.get("STORM_QUEUE_COLLECT_ONLY") == "1":
                    queue_checkpoint.stage_complete(args.n)
                    sys.exit(0)
                sweep.launch()

        if sweep is None and branch_commands is not None and not is_retrieval_warmup and at_episode_boundary:
            # The previous iteration collected and trained on the episode's
            # final transition. Resume at this next step without inventing a
            # terminal label. Zero warmup can branch before the first action.
            if retrieval_manager.enabled and replay_buffer.ready():
                world_model.eval()
                retrieval_manager.rebuild_all_hash_buckets(replay_buffer, world_model, chunk_size=1024)
                last_rebuild_step = total_steps
                logger.log("Retrieval/global_rebuild_triggered", 1.0)
            logger.log("Retrieval/shared_warmup_ended_at_step", total_steps * num_envs)
            ckpt_dir = os.path.abspath(f"ckpt/{args.n}/shared_warmup_{total_steps}")
            logger.flush_wandb()
            save_full_checkpoint(
                ckpt_dir, world_model, agent, replay_buffer, total_steps, logger,
                last_rebuild_step, True, list(episode_rewards), dynamic_warmup_met_step,
                retrieval_manager=retrieval_manager, shared_warmup=True,
            )
            # Every shared snapshot is reusable, including manually launched Both runs.
            queue_checkpoint.warmup_saved(ckpt_dir)
            save_storm_warmup_metadata(
                ckpt_dir, conf, args, total_steps, retrieval_manager.statistics_signals,
                dynamic_warmup=dynamic.state_dict() if dynamic is not None else None)
            vec_env.close()
            logger.writer.close()
            import wandb
            wandb.finish()
            if os.environ.get("STORM_QUEUE_COLLECT_ONLY") == "1":
                queue_checkpoint.stage_complete(args.n)
                sys.exit(0)
            if isinstance(branch_commands, dict):
                launch_training_branches(ckpt_dir, experiments={
                    name: command + ["--resume_from", ckpt_dir]
                    for name, command in branch_commands.items()
                })
            else:
                enabled_command, disabled_command = branch_commands
                launch_training_branches(
                    ckpt_dir,
                    enabled_command + ["--resume_from", ckpt_dir],
                    disabled_command + ["--resume_from", ckpt_dir],
                )
            raise RuntimeError("The branch supervisor unexpectedly returned")

        if branch_commands is not None:
            if not is_retrieval_warmup and not waiting_to_branch:
                print(colorama.Fore.YELLOW + f"Warmup target reached at step {total_steps * num_envs}; waiting for the current episode to end before branching." + colorama.Style.RESET_ALL)
                waiting_to_branch = True
            # Keep the shared trajectory retrieval-free until the actual split.
            is_retrieval_warmup = True

        # sample part >>>
        if replay_buffer.ready():
            world_model.eval()
            agent.eval()
            with torch.no_grad():
                current_obs_tensor = rearrange(torch.Tensor(current_obs).cuda(), "B H W C -> B 1 C H W")/255
                if len(context_action) == 0:
                    action = vec_env.action_space.sample()
                    current_latent_for_hash = None
                    agent_state = None
                else:
                    context_latent = world_model.encode_obs(torch.cat(list(context_obs), dim=1))
                    model_context_action = np.stack(list(context_action), axis=1)
                    model_context_action = torch.Tensor(model_context_action).cuda()
                    prior_flattened_sample, last_dist_feat = world_model.calc_last_dist_feat(context_latent, model_context_action)
                    agent_state = torch.cat([prior_flattened_sample, last_dist_feat], dim=-1)
                    action = agent.sample_as_env_action(
                        agent_state,
                        greedy=False
                    )
                    # Hash the same observation that is appended to replay below.
                    current_latent_for_hash = world_model.encode_obs(
                        current_obs_tensor,
                        sample_mode=getattr(retrieval_config, "hash_sample_mode", "probs")
                    ).squeeze(1)

            context_obs.append(current_obs_tensor)
            context_action.append(action)
        else:
            action = vec_env.action_space.sample()
            agent_state = None
            current_latent_for_hash = None

        obs, reward, done, truncated, info = vec_env.step(action)
        replay_buffer.append(current_obs, action, reward, np.logical_or(done, info["life_loss"]))
        if coverage_recorder is not None:
            coverage_recorder.record_transition(total_steps, current_obs, current_info, action,
                                                reward, done, truncated, info)
        
        if replay_buffer.ready() and current_latent_for_hash is not None:
            retrieval_manager.add_transition(
                pointer=replay_buffer.last_pointer,
                env_idx=-1,
                latent_b=current_latent_for_hash
            )
        
        is_first_step = done

        done_flag = np.logical_or(done, truncated)
        at_episode_boundary = bool(done_flag.all())
        episode_rewards_changed = bool(done_flag.any())
        # Include the terminal transition in its own episode, before resetting.
        sum_reward += reward
        if seed_screen is not None:
            screen_decision = seed_screen.observe((total_steps + 1) * num_envs, sum_reward)
            if screen_decision is not None:
                seed_screen.record(logger)
        if done_flag.any():
            for i in range(num_envs):
                if done_flag[i]:
                    logger.log(f"sample/{env_name}_reward", sum_reward[i])
                    logger.log(f"sample/{env_name}_episode_steps", info["episode_frame_number"][i]//4)  # frameskip=4
                    logger.log("replay_buffer/length", len(replay_buffer))
                    episode_rewards.append(sum_reward[i])
                    sum_reward[i] = 0

        if seed_screen is not None and seed_screen.passed is False:
            if coverage_recorder is not None:
                coverage_recorder.flush()
            logger.flush_wandb()
            vec_env.close()
            return False

        # update current_obs and current_info
        current_obs = obs
        current_info = info
        # <<< sample part

        # checkpoint signal detection >>>
        if not save_requested and os.path.exists(signal_path):
            save_requested = True
            try:
                os.remove(signal_path)
            except OSError:
                pass
            print(colorama.Fore.CYAN + f"[Step {total_steps}] Save signal detected! Will save full checkpoint at next episode termination." + colorama.Style.RESET_ALL)

        # <<< checkpoint signal detection

        # train world model part >>>
        
        if pending_resume_rebuild and rebuild_retrieval_for_resume(
                retrieval_manager, replay_buffer, world_model, preserve_rng=preserve_rebuild_rng):
            last_rebuild_step = total_steps
            pending_resume_rebuild = False

        if replay_buffer.ready() and total_steps % (train_dynamics_every_steps//num_envs) == 0:

            num_trig = train_world_model_step(
                replay_buffer=replay_buffer,
                world_model=world_model,
                batch_size=batch_size,
                demonstration_batch_size=demonstration_batch_size,
                batch_length=batch_length,
                logger=logger,
                agent=agent,
                retrieval_manager=retrieval_manager,
                imagine_context_length=imagine_context_length,
                is_warmup=is_retrieval_warmup
            )
            
            logger.log("Retrieval/triggered_anchors_step", num_trig)
            if on_world_model_update is not None:
                on_world_model_update(current_total_steps, num_trig, is_retrieval_warmup)
            if retrieval_manager is not None and retrieval_manager.enabled:
                for signal in retrieval_manager.statistics_signals:
                    signal_mean, signal_var = retrieval_manager.get_ema_stats(signal)
                    logger.log(f"Retrieval/{signal}_mean", signal_mean.mean())
                    logger.log(f"Retrieval/{signal}_var", signal_var.mean())
        # <<< train world model part

        # train agent part >>>
        if replay_buffer.ready() and total_steps % (train_agent_every_steps//num_envs) == 0 and total_steps*num_envs >= 0:
            if total_steps % (save_every_steps//num_envs) == 0:
                log_video = True
                
                video_columns = 5
                video_temporal_length = 5
                num_videos = video_columns * video_temporal_length
                openloop_obs, openloop_action, _, _, _, _ = replay_buffer.sample(
                    num_videos, 0, imagine_context_length + imagine_batch_length)
                
                world_model.log_openloop_video(
                    openloop_obs, openloop_action, imagine_context_length, imagine_batch_length, logger, video_columns=video_columns)
            else:
                log_video = False

            # (is_retrieval_warmup is already evaluated before the train block)

            # Finish any one-update delay before the evaluated checkpoint and
            # the training cutoff, without adding an extra optimizer step.
            last_update = total_steps + train_agent_every_steps // num_envs >= max_steps // num_envs
            eval_checkpoint = getattr(conf.JointTrainAgent, "FinalEvalStep", None)
            imagine_latent, agent_action, agent_logprob, agent_value, imagine_reward, imagine_termination, lazy_hit_rate, batch_weights = world_model_imagine_data(
                replay_buffer=replay_buffer,
                world_model=world_model,
                agent=agent,
                retrieval_manager=retrieval_manager,
                imagine_batch_size=imagine_batch_size,
                imagine_demonstration_batch_size=imagine_demonstration_batch_size,
                imagine_context_length=imagine_context_length,
                imagine_batch_length=imagine_batch_length,
                log_video=log_video,
                logger=logger,
                is_warmup=is_retrieval_warmup or pending_resume_rebuild,
                coverage_recorder=coverage_recorder,
                flush_separate=last_update or total_steps == eval_checkpoint,
            )
            
            # Global Rebuild Check
            if retrieval_manager is not None and retrieval_manager.enabled and not pending_resume_rebuild:
                gr_enabled = getattr(retrieval_config, "global_rebuild_enable", True)
                gr_threshold = getattr(retrieval_config, "global_rebuild_threshold", 0.2)
                gr_cooldown = getattr(retrieval_config, "global_rebuild_cooldown", 2000)
                
                warmup_steps = getattr(retrieval_config, "warmup_steps", 15000)
                buffer_warmup = getattr(conf.JointTrainAgent, "BufferWarmUp", 1024)
                
                train_freq = max(1, train_agent_every_steps // num_envs)
                next_train_step = total_steps + train_freq
                
                is_just_before_warmup_end = (
                    branch_commands is None
                    and is_retrieval_warmup
                    and warmup_steps > buffer_warmup 
                    and (next_train_step * num_envs >= warmup_steps)
                )
                
                if is_retrieval_warmup and not is_just_before_warmup_end:
                    logger.log("Retrieval/global_rebuild_triggered", 0.0)
                else:
                    if is_just_before_warmup_end or (gr_enabled and lazy_hit_rate < gr_threshold and total_steps - last_rebuild_step >= gr_cooldown):
                        retrieval_manager.rebuild_all_hash_buckets(replay_buffer, world_model, chunk_size=1024)
                        last_rebuild_step = total_steps
                        logger.log("Retrieval/global_rebuild_triggered", 1.0)
                    else:
                        logger.log("Retrieval/global_rebuild_triggered", 0.0)

            agent.update(
                latent=imagine_latent,
                action=agent_action,
                old_logprob=agent_logprob,
                old_value=agent_value,
                reward=imagine_reward,
                termination=imagine_termination,
                logger=logger,
                weights=batch_weights
            )
        # <<< train agent part

        if periodic_alignment is not None:
            periodic_alignment.maybe_evaluate((total_steps + 1) * num_envs, world_model, agent, logger)

        # save model per episode
        if total_steps % (save_every_steps//num_envs) == 0 and current_total_steps not in coverage_checkpoints:
            print(colorama.Fore.GREEN + f"Saving model at total steps {total_steps}" + colorama.Style.RESET_ALL)
            save_numbered_models(f"ckpt/{args.n}", world_model, agent, total_steps)

        # intermediate evaluation
        if eval_mode == "active" and (total_steps * num_envs) >= eval_start_step and total_steps > 0 and (total_steps * num_envs - eval_start_step) % eval_every_steps == 0:
            print(colorama.Fore.GREEN + f"Intermediate evaluation at total steps {total_steps}..." + colorama.Style.RESET_ALL)
            import eval
            episode_avg_return, individual_returns = eval.evaluate_and_log(
                logger=logger,
                precision=eval_precision,
                seed=eval_seed,
                num_episode=eval_episodes,
                env_name=env_name,
                num_envs=eval_episodes,
                max_steps=max_steps,
                image_size=image_size,
                world_model=world_model,
                agent=agent
            )

        # flush all buffered wandb metrics for this step
        logger.flush_wandb()

        if queue_checkpoint.STOP_REQUESTED and done_flag.any():
            queue_checkpoint.save_resume(args.n, lambda path: save_full_checkpoint(
                path, world_model, agent, replay_buffer, total_steps + 1, logger,
                last_rebuild_step, warmup_finished, list(episode_rewards),
                dynamic_warmup_met_step, retrieval_manager=retrieval_manager,
                coverage_recorder=coverage_recorder))
            vec_env.close()
            logger.writer.close()
            import wandb
            wandb.finish()
            sys.exit(143)

        if save_requested and done_flag.any():
            # Resume starts at the next collection/update iteration.
            next_step = total_steps + 1
            ckpt_dir = f"ckpt/{args.n}/resume_ckpt_{next_step}"
            save_full_checkpoint(ckpt_dir, world_model, agent, replay_buffer, next_step, logger, last_rebuild_step, warmup_finished, list(episode_rewards), dynamic_warmup_met_step, retrieval_manager=retrieval_manager, coverage_recorder=coverage_recorder)
            save_requested = False

    vec_env.close()
    if coverage_recorder is not None:
        coverage_recorder.flush()
        if max_steps in coverage_checkpoints:
            save_numbered_models(f"ckpt/{args.n}", world_model, agent, max_steps)
    if branch_commands is None and os.environ.get("STORM_QUEUE_JOB"):
        # Keep full training state until final evaluation also succeeds.
        queue_checkpoint.save_resume(args.n, lambda path: save_full_checkpoint(
            path, world_model, agent, replay_buffer, max_steps // num_envs, logger,
            last_rebuild_step, warmup_finished, list(episode_rewards),
            dynamic_warmup_met_step, retrieval_manager=retrieval_manager,
            coverage_recorder=coverage_recorder))
    if branch_commands is None and save_final_checkpoint:
        save_final_models(f"ckpt/{args.n}", world_model, agent, max_steps // num_envs)
    return True


def save_numbered_models(directory, world_model, agent, step):
    torch.save(world_model.state_dict(), os.path.join(directory, f"world_model_{step}.pth"))
    torch.save(agent.state_dict(), os.path.join(directory, f"agent_{step}.pth"))


def build_world_model(conf, action_dim):
    model = WorldModel(
        in_channels=conf.Models.WorldModel.InChannels,
        action_dim=action_dim,
        transformer_max_length=conf.Models.WorldModel.TransformerMaxLength,
        transformer_hidden_dim=conf.Models.WorldModel.TransformerHiddenDim,
        transformer_num_layers=conf.Models.WorldModel.TransformerNumLayers,
        transformer_num_heads=conf.Models.WorldModel.TransformerNumHeads
    ).cuda()

    model.batch_scalar_logging = conf.Performance.BatchScalarLogging
    model.storm_transformer.projected_kv_cache = conf.Performance.ProjectedKVCache
    return model


def build_agent(conf, action_dim):
    agent = agents.ActorCriticAgent(
        feat_dim=32*32+conf.Models.WorldModel.TransformerHiddenDim,
        num_layers=conf.Models.Agent.NumLayers,
        hidden_dim=conf.Models.Agent.HiddenDim,
        action_dim=action_dim,
        gamma=conf.Models.Agent.Gamma,
        lambd=conf.Models.Agent.Lambda,
        entropy_coef=conf.Models.Agent.EntropyCoef,
    ).cuda()

    agent.batch_scalar_logging = conf.Performance.BatchScalarLogging
    return agent


def load_final_eval_models(ckpt_dir, world_model, agent, checkpoint_step=None):
    """Select saved evaluation weights without changing final training artifacts."""
    if checkpoint_step is None:
        return
    if type(checkpoint_step) is not int or checkpoint_step < 0:
        raise ValueError("JointTrainAgent.FinalEvalStep must be a nonnegative integer or null")

    world_model_path = os.path.join(ckpt_dir, f"world_model_{checkpoint_step}.pth")
    agent_path = os.path.join(ckpt_dir, f"agent_{checkpoint_step}.pth")
    for path in (world_model_path, agent_path):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Final evaluation checkpoint not found: {path}")

    world_model_state = torch.load(world_model_path, map_location="cpu", weights_only=True)
    agent_state = torch.load(agent_path, map_location="cpu", weights_only=True)
    world_model.load_state_dict(world_model_state)
    agent.load_state_dict(agent_state)


def save_full_checkpoint(ckpt_dir, world_model, agent, replay_buffer, total_steps, logger, last_rebuild_step, warmup_finished, episode_rewards_list, dynamic_warmup_met_step=-1, retrieval_manager=None, shared_warmup=False, rng_state_override=None, coverage_recorder=None):
    """Save all training state for resume."""
    os.makedirs(ckpt_dir, exist_ok=True)

    training_state = {
        'total_steps': total_steps,
        'world_model_state_dict': world_model.state_dict(),
        'agent_state_dict': agent.state_dict(),
        'world_model_optimizer_state_dict': world_model.optimizer.state_dict(),
        'agent_optimizer_state_dict': agent.optimizer.state_dict(),
        'world_model_scaler_state_dict': world_model.scaler.state_dict(),
        'agent_scaler_state_dict': agent.scaler.state_dict(),
        'agent_lowerbound_ema_scalar': agent.lowerbound_ema.scalar,
        'agent_upperbound_ema_scalar': agent.upperbound_ema.scalar,
        'logger_tag_step': copy.deepcopy(logger.tag_step),
        'last_rebuild_step': last_rebuild_step,
        'warmup_finished': warmup_finished,
        'dynamic_warmup_met_step': dynamic_warmup_met_step,
        'episode_rewards': episode_rewards_list,
        'random_states': capture_rng_state() if rng_state_override is None else rng_state_override,
        'retrieval_state': retrieval_manager.state_dict() if retrieval_manager is not None else None,
        'shared_warmup': shared_warmup,
        'shared_warmup_logdir': os.path.abspath(f"runs/{args.n}") if shared_warmup else None,
    }

    torch.save(training_state, os.path.join(ckpt_dir, 'training_state.pt'))
    replay_buffer.save_state(ckpt_dir)
    if coverage_recorder is not None:
        coverage_recorder.checkpoint(ckpt_dir, total_steps)

    print(colorama.Fore.CYAN + f"Full checkpoint saved to {ckpt_dir}" + colorama.Style.RESET_ALL)


def load_full_checkpoint(ckpt_dir, world_model, agent, replay_buffer):
    """Load all training state for resume."""
    training_state = torch.load(os.path.join(ckpt_dir, 'training_state.pt'), map_location='cpu', weights_only=False)

    world_model.load_state_dict(training_state['world_model_state_dict'])
    agent.load_state_dict(training_state['agent_state_dict'])
    world_model.optimizer.load_state_dict(training_state['world_model_optimizer_state_dict'])
    agent.optimizer.load_state_dict(training_state['agent_optimizer_state_dict'])
    world_model.scaler.load_state_dict(training_state['world_model_scaler_state_dict'])
    agent.scaler.load_state_dict(training_state['agent_scaler_state_dict'])

    agent.lowerbound_ema.scalar = training_state['agent_lowerbound_ema_scalar']
    agent.upperbound_ema.scalar = training_state['agent_upperbound_ema_scalar']
    if isinstance(agent.lowerbound_ema.scalar, torch.Tensor):
        agent.lowerbound_ema.scalar = agent.lowerbound_ema.scalar.cuda()
    if isinstance(agent.upperbound_ema.scalar, torch.Tensor):
        agent.upperbound_ema.scalar = agent.upperbound_ema.scalar.cuda()

    replay_buffer.load_state(ckpt_dir)

    # Restored again after environment and retrieval construction in the loop.
    random_states = training_state['random_states']
    restore_rng_state(random_states)

    resume_step = training_state['total_steps']
    logger_tag_step = training_state.get('logger_tag_step', {})
    last_rebuild_step = training_state.get('last_rebuild_step', 0)
    warmup_finished = training_state.get('warmup_finished', False)
    dynamic_warmup_met_step = training_state.get('dynamic_warmup_met_step', -1)
    episode_rewards = training_state.get('episode_rewards', [])

    return (resume_step, logger_tag_step, last_rebuild_step, warmup_finished,
            episode_rewards, dynamic_warmup_met_step,
            training_state.get('retrieval_state'), random_states,
            training_state.get('shared_warmup_logdir'))


if __name__ == "__main__":
    # ignore warnings
    import warnings
    warnings.filterwarnings('ignore')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    queue_checkpoint.install_handlers()

    # parse arguments
    args, extra_args = parse_storm_training_args()
    print(f"AMP dtype: {get_amp_dtype()} "
          f"(STORM_AMP_DTYPE={os.environ.get('STORM_AMP_DTYPE', 'auto')})", flush=True)
    if args.resume_warmup is not None:
        launch_storm_warmup_followup(args, extra_args, __file__, load_config)
    conf = load_config(args.config_path)
    if args.context_coverage:
        from frostbite_coverage import CoverageRecorder, coverage_overrides, validate_coverage_config
        from queue_train import override_args
        extra_args = override_args(coverage_overrides({})) + extra_args
    branch_commands = configure_storm_retrieval_run(conf, args, extra_args, __file__)
    if args.context_coverage:
        validate_coverage_config(conf, args.env_name)
        if branch_commands is not None:
            raise ValueError("--context-coverage requires a standalone baseline without shared warmup")
    seed_screen, branch_commands = configure_seed_screen(conf, args, branch_commands)
    evaluation_precisions(conf.JointTrainAgent.EvalPrecision)
    if conf.JointTrainAgent.EvalEpisodes <= 0 or not (0 <= conf.JointTrainAgent.EvalSeed <= 2**32 - 1):
        raise ValueError("EvalEpisodes must be positive and EvalSeed must be between 0 and 2**32 - 1")
    configure_performance(conf)
    print(colorama.Fore.RED + str(args) + " extra: " + str(extra_args) + colorama.Style.RESET_ALL)

    # # EvalMode가 active인 경우 결정론적(deterministic) 환경 강제 설정
    # if conf.JointTrainAgent.EvalMode == "active":
    #     print(colorama.Fore.CYAN + "EvalMode is active. Enabling deterministic algorithms and disabling TF32 for reproducibility." + colorama.Style.RESET_ALL)
    #     import os
    #     os.environ['CUBLAS_WORKSPACE_CONFIG'] = ":4096:8"
    #     torch.use_deterministic_algorithms(True)
    #     torch.backends.cuda.matmul.allow_tf32 = False
    #     torch.backends.cudnn.allow_tf32 = False

    # set seed
    seed_np_torch(seed=args.seed)
    # Direct torch.save() follows symlinks. A reused name must never overwrite
    # an archived result, even if the NAS is temporarily unavailable.
    archive_host = socket.gethostname().split('.')[0].upper()
    local_gpu = {"A6000": "A6000", "GPUSERVER3090": "3090"}.get(archive_host)
    archive_gpu = local_gpu is not None and os.environ.get("STORM_GPU_TYPE", local_gpu) == local_gpu
    if archive_gpu and any(os.path.islink(f"ckpt/{args.n}/{filename}") for filename in
           ("agent_100000.pth", "world_model_100000.pth", "agent_final.pth", "world_model_final.pth")):
        raise FileExistsError(f"Archived run {args.n!r} already exists. Use a new -n name.")
    # tensorboard writer
    logger = Logger(path=f"runs/{args.n}", config=conf, seed=args.seed)
    # Save the effective config, including branch mode and CLI overrides.
    with open(f"runs/{args.n}/config.yaml", "w") as config_file:
        config_file.write(conf.dump())

    # distinguish between tasks, other debugging options are removed for simplicity
    if conf.Task == "JointTrainAgent":
        # getting action_dim with dummy env
        dummy_env = build_single_env(args.env_name, conf.BasicSettings.ImageSize, seed=0)
        action_dim = dummy_env.action_space.n
        dummy_env.close()

        # build world model and agent
        world_model = build_world_model(conf, action_dim)
        agent = build_agent(conf, action_dim)

        # build replay buffer
        replay_buffer = ReplayBuffer(
            obs_shape=(conf.BasicSettings.ImageSize, conf.BasicSettings.ImageSize, 3),
            num_envs=conf.JointTrainAgent.NumEnvs,
            max_length=conf.JointTrainAgent.BufferMaxLength,
            warmup_length=conf.JointTrainAgent.BufferWarmUp,
            store_on_gpu=conf.BasicSettings.ReplayBufferOnGPU,
            vectorized_sampling=conf.Performance.VectorizedReplaySampling
        )

        # The replay checkpoint does not include the external demonstration buffer.
        if conf.JointTrainAgent.UseDemonstration:
            print(colorama.Fore.MAGENTA + f"loading demonstration trajectory from {args.trajectory_path}" + colorama.Style.RESET_ALL)
            replay_buffer.load_trajectory(path=args.trajectory_path)

        # resume from checkpoint if specified
        resume_step = 0
        resume_last_rebuild_step = None
        warmup_finished_resume = False
        dynamic_warmup_met_step_resume = -1
        episode_rewards_resume = []
        retrieval_state_resume = None
        rng_state_resume = None
        rebuild_retrieval_on_resume = args.rebuild_retrieval_on_resume
        if args.resume_from:
            print(colorama.Fore.CYAN + f"Resuming from checkpoint: {args.resume_from}" + colorama.Style.RESET_ALL)
            (resume_step, logger_tag_step, resume_last_rebuild_step,
             warmup_finished_resume, episode_rewards_resume, dynamic_warmup_met_step_resume,
             retrieval_state_resume, rng_state_resume, shared_warmup_logdir) = load_full_checkpoint(
                args.resume_from, world_model, agent, replay_buffer
            )
            logger.tag_step = logger_tag_step
            warmup_metadata_path = os.path.join(args.resume_from, "warmup_metadata.json")
            if os.path.isfile(warmup_metadata_path):
                with open(warmup_metadata_path) as metadata_file:
                    rebuild_retrieval_on_resume |= json.load(metadata_file).get("rebuild_on_resume", False)
            if shared_warmup_logdir:
                with open(f"runs/{args.n}/shared_warmup.json", "w") as shared_info:
                    json.dump({"checkpoint_dir": os.path.abspath(args.resume_from),
                               "warmup_logdir": shared_warmup_logdir,
                               "resume_step": resume_step,
                               "environment_reset_at_branch": True}, shared_info, indent=2)
            print(colorama.Fore.CYAN + f"Resumed from step {resume_step}, replay buffer length: {len(replay_buffer)}" + colorama.Style.RESET_ALL)

        # train
        coverage_recorder = None
        if args.context_coverage:
            coverage_recorder = CoverageRecorder(f"runs/{args.n}/context_coverage", run_name=args.n, seed=args.seed,
                                                  context_length=conf.JointTrainAgent.ImagineContextLength,
                                                  batch_size=conf.JointTrainAgent.ImagineBatchSize,
                                                  resume_from=args.resume_from, resume_step=resume_step)
        training_completed = joint_train_world_model_agent(
            env_name=args.env_name,
            num_envs=conf.JointTrainAgent.NumEnvs,
            max_steps=conf.JointTrainAgent.SampleMaxSteps,
            image_size=conf.BasicSettings.ImageSize,
            replay_buffer=replay_buffer,
            world_model=world_model,
            agent=agent,
            train_dynamics_every_steps=conf.JointTrainAgent.TrainDynamicsEverySteps,
            train_agent_every_steps=conf.JointTrainAgent.TrainAgentEverySteps,
            batch_size=conf.JointTrainAgent.BatchSize,
            demonstration_batch_size=conf.JointTrainAgent.DemonstrationBatchSize if conf.JointTrainAgent.UseDemonstration else 0,
            batch_length=conf.JointTrainAgent.BatchLength,
            imagine_batch_size=conf.JointTrainAgent.ImagineBatchSize,
            imagine_demonstration_batch_size=conf.JointTrainAgent.ImagineDemonstrationBatchSize if conf.JointTrainAgent.UseDemonstration else 0,
            imagine_context_length=conf.JointTrainAgent.ImagineContextLength,
            imagine_batch_length=conf.JointTrainAgent.ImagineBatchLength,
            save_every_steps=conf.JointTrainAgent.SaveEverySteps,
            seed=args.seed,
            logger=logger,
            eval_mode=conf.JointTrainAgent.EvalMode,
            eval_every_steps=conf.JointTrainAgent.EvalEverySteps,
            eval_episodes=conf.JointTrainAgent.EvalEpisodes,
            eval_precision=conf.JointTrainAgent.EvalPrecision,
            eval_seed=conf.JointTrainAgent.EvalSeed,
            eval_start_step=getattr(conf.JointTrainAgent, 'EvalStartStep', 0),
            resume_step=resume_step,
            resume_last_rebuild_step=resume_last_rebuild_step,
            warmup_finished_resume=warmup_finished_resume,
            episode_rewards_resume=episode_rewards_resume,
            dynamic_warmup_met_step_resume=dynamic_warmup_met_step_resume,
            retrieval_state_resume=retrieval_state_resume,
            rng_state_resume=rng_state_resume,
            branch_commands=branch_commands,
            rebuild_retrieval_on_resume=rebuild_retrieval_on_resume,
            preserve_rebuild_rng=args.rebuild_retrieval_on_resume,
            seed_screen=seed_screen,
            coverage_recorder=coverage_recorder,
        )

        if training_completed is False:
            # A rejected seed has no final evaluation. Distinguish this expected
            # outcome from both a successful model and an actual process error.
            logger.flush_wandb()
            logger.writer.close()
            import wandb
            wandb.finish()
            sys.exit(SCREEN_REJECTED_EXIT_CODE)

        if branch_commands is not None:
            raise RuntimeError("Shared warmup did not reach an episode boundary after the warmup target and before SampleMaxSteps; no branches were started")

        if conf.JointTrainAgent.EvalMode in ["active", "final_only"]:
            final_eval_step = conf.JointTrainAgent.FinalEvalStep
            load_final_eval_models(f"ckpt/{args.n}", world_model, agent, final_eval_step)
            if final_eval_step is not None:
                print(colorama.Fore.GREEN + f"Final evaluation using checkpoint at step {final_eval_step}..." + colorama.Style.RESET_ALL)
            else:
                final_eval_step = conf.JointTrainAgent.SampleMaxSteps // conf.JointTrainAgent.NumEnvs
                print(colorama.Fore.GREEN + "Evaluating the trained model before finishing..." + colorama.Style.RESET_ALL)
            logger.log("eval/checkpoint_step", final_eval_step)
            import eval
            episode_avg_return, individual_returns = eval.evaluate_and_log(
                logger=logger,
                precision=conf.JointTrainAgent.EvalPrecision,
                seed=conf.JointTrainAgent.EvalSeed,
                num_episode=conf.JointTrainAgent.EvalEpisodes,
                env_name=args.env_name,
                num_envs=conf.JointTrainAgent.EvalEpisodes,
                max_steps=conf.JointTrainAgent.SampleMaxSteps,
                image_size=conf.BasicSettings.ImageSize,
                world_model=world_model,
                agent=agent
            )

            env_base = args.env_name.split('/')[1].split('-')[0]
            # A local result lets queue workers make decisions without W&B polling.
            from training_branches import _write_json
            from pathlib import Path
            archive_info = {}
            if archive_gpu:
                import wandb
                archive_info["wandb_run_id"] = getattr(wandb.run, "id", None)
            _write_json(Path(f"runs/{args.n}/final_evaluation.json"), {
                "run_name": args.n, "seed": args.seed, "env_name": args.env_name,
                **archive_info,
                "checkpoint_step": final_eval_step,
                "sample_max_steps": conf.JointTrainAgent.SampleMaxSteps,
                "precision": "bf16" if conf.JointTrainAgent.EvalPrecision == "both"
                             else conf.JointTrainAgent.EvalPrecision,
                "episode_avg_return": float(episode_avg_return),
                "episode_returns": [float(value) for value in individual_returns],
            })
            baseline_score_avg = 0.0
            try:
                with open("results/storm.json", "r") as f:
                    storm_results = json.load(f)
                    if env_base in storm_results:
                        baseline_score_avg = float(np.mean(storm_results[env_base]))
            except Exception as e:
                print(f"Failed to load baseline scores for {env_base}: {e}")

            logger.log("eval/baseline_score_avg", baseline_score_avg)
            logger.flush_wandb()
        else:
            print(colorama.Fore.YELLOW + f"Skipping final evaluation because EvalMode is {conf.JointTrainAgent.EvalMode}" + colorama.Style.RESET_ALL)

    else:
        raise NotImplementedError(f"Task {conf.Task} not implemented")

    # Finish this branch's logs before the supervisor starts the next branch.
    logger.flush_wandb()
    logger.writer.close()
    import wandb
    wandb.finish()

    queue_checkpoint.stage_complete(args.n)
    # Queued runs must wait for the worker to commit the branch and seed decision.
    if (archive_gpu and not os.getenv("STORM_QUEUE_JOB") and (
            (local_gpu == "3090" and os.path.isfile(f"ckpt/{args.n}/training_complete.json"))
            or (os.getenv("STORM_ARCHIVE_LEGACY_QUEUE") == "1"
                and os.path.isfile(f"runs/{args.n}/final_evaluation.json")))):
        from pathlib import Path
        try:
            from archive_100k import launch
            root = Path(__file__).resolve().parent
            launch(root, root / "training_queue", run_name=args.n)
        except ImportError as exc:
            print(f"NAS archive deferred: {exc}", file=sys.stderr, flush=True)
