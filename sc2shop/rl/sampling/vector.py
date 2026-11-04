"""Spawn-safe workers, synchronous on-policy batches, deterministic replay saves."""
import multiprocessing as mp
from multiprocessing.connection import wait
import traceback
import os

from ..backends import make_environment, backend_name


# Training seeds: [0, 10M) first, then [1e9, 2e9). Evaluation suites use 10M+
# and 11M+ (at most 4500 cases each) and ad-hoc evaluation 20M+, so a long run
# continues past 10M episodes without ever replaying an evaluation seed.
# next_seed counts in the contiguous virtual space; checkpoints written before
# the extension (all below 10M) map to exactly the same seeds.
TRAINING_SEED_LIMIT, TRAINING_SEED_RESUME, TRAINING_SEED_END = 10_000_000, 1_000_000_000, 2_000_000_000


def training_seed(virtual):
    seed = virtual if virtual < TRAINING_SEED_LIMIT else virtual - TRAINING_SEED_LIMIT + TRAINING_SEED_RESUME
    if not 0 <= virtual or seed >= TRAINING_SEED_END:
        raise ValueError('Training seeds exhausted or outside the training ranges')
    return seed


class Slot:
    def __init__(self, config, seed, stride):
        self.env = make_environment(config)
        self.seed_mapping = config.get('training_seed_mapping', 'virtual')
        if self.seed_mapping not in ('literal', 'virtual'): raise ValueError('Unknown training seed mapping')
        self.backend = backend_name(config)
        self.next_seed, self.stride = seed, stride
        from .step_cache import PolicyStepper
        self.stepper=PolicyStepper(self.env)

    def reset(self, seed=None):
        selected = self.next_seed if self.seed_mapping == 'literal' else training_seed(self.next_seed)
        pending=getattr(self.env,'_live_pending',None)
        probabilities=pending[0].get('hero_probabilities',{}) if pending else {}
        biased=seed is None and probabilities and not self.env.hero
        if biased:
            from .hero_distribution import acceptance,select_seed
            pool=self.env.hero_pool
            key=(tuple(pool),tuple(sorted(probabilities.items())))
            if getattr(self,'_hero_distribution_key',None)!=key:
                self._hero_distribution_key=key
                self._hero_acceptance=acceptance(pool,probabilities)
            mapping=(lambda value:value) if self.seed_mapping=='literal' else training_seed
            selected,self.next_seed=select_seed(self.next_seed,self.stride,mapping,pool,self._hero_acceptance)
        obs, _ = self.env.reset(selected if seed is None else seed)
        if seed is None and not biased:self.next_seed += self.stride
        self.stepper.invalidate(obs)
        return obs

    def step(self, arg):
        # A slot owns its environment exclusively. No game mutation occurs
        # between the returned observation and this next action; reuse the
        # exact mask rather than interpreting all legality rules twice.
        return self.stepper.step(arg)

    def command(self, cmd, arg=None):
        if cmd == 'reset': return self.reset(), self.env.schema
        if cmd == 'step':
            obs, reward, done, _, info = self.step(arg)
            episode = None
            if done:
                episode = dict(seed=self.env.seed, steps=self.env.steps, objective=info['objective'],
                               round_scores=info['round_scores'], packs=info['packs'])
                for key in ('shares', 'integrated_power', 'integrated_non_pzt_power', 'round_power',
                            'round_score_weights', 'composition_protocol', 'final_shares', 'final_power',
                            'final_base_power', 'power', 'non_pzt_power', 'non_pzt_fraction'):
                    if key in info: episode[key] = info[key]
                if self.backend == 'native':
                    episode['forced_end_turns'] = info['forced_end_turns']
                    if info.get('hero'):
                        episode['hero'] = info['hero']
                if hasattr(self.env, 'live_rules_active'):
                    episode.update(environment=self.environment_index, live_rules_revision=self.env.live_rules_active['revision'])
                obs = self.reset()
                if 'live_rules_revision' in episode:
                    episode['live_rules_next_revision'] = self.env.live_rules_active['revision']
            return obs, reward, done, episode
        if cmd == 'save': return dict(replay=self.env.replay_state(), next_seed=self.next_seed)
        if cmd == 'load':
            self.next_seed = arg['next_seed']
            obs = self.env.restore_replay(arg['replay'])
            self.stepper.invalidate(obs)
            return obs
        raise ValueError(cmd)


def _failure_payload(slot, command, argument, error, *, environment=None,
                     config=None, failure_dir=None):
    """Keep serial, single-slot and batched worker diagnostics consistent.

    Call inside the command's exception handler so the original traceback is
    retained even if capturing the failed environment also raises an error.
    """
    failure = {
        'traceback': traceback.format_exc(),
        'error_type': type(error).__name__,
        'retryable': isinstance(error, (ConnectionError, EOFError, TimeoutError, MemoryError)),
        'replay': None,
        'failed_command': (command, argument),
    }
    if environment is not None:
        failure['environment'] = environment
    try:
        if slot.env.schema:
            failure['replay'] = slot.env.replay_state()
    except Exception as replay_error:
        failure['replay_error'] = {
            'error_type': type(replay_error).__name__,
            'message': str(replay_error),
            'traceback': traceback.format_exc(),
        }
    if failure_dir:
        from pathlib import Path
        from ..monitoring import atomic_json
        try:
            atomic_json(Path(failure_dir)/('env_{}.json'.format(environment)), dict(config=config, **failure))
        except OSError as write_error:
            failure['diagnostic_write_error'] = str(write_error)
    return failure


def intern_step(results, table):
    """Packed step response with rollout-interned sequences.

    table maps exact (length, float32 bytes) keys of every sequence this
    worker sent during the current rollout to worker-local ids. Repeats travel
    as ids; new sequences travel once, with their first flat position (row *
    slots + slot) in this packet. Fixed-shape fields are stacked per packet.
    """
    from .observation_transport import pack_observations
    packed=pack_observations([data[0] for _,data in results],table)
    return packed, [(index, data[1:]) for index, data in results]


def worker(pipe, config, indices, seed, stride, cpu=None, failure_dir=None):
    if cpu is not None:
        import psutil
        psutil.Process().cpu_affinity([cpu])
    slots = {i: Slot(config, seed+i, stride) for i in indices}
    for index, slot in slots.items(): slot.environment_index = index
    interned = (None, {})
    resources = None
    failure = None
    try:
        while True:
            index, cmd, arg = pipe.recv()
            if cmd == 'close': break
            if failure is not None:
                pipe.send((index, 'error', failure))
                continue
            if cmd == 'stage_live_rules':
                try:
                    result = {str(i): slot.env.stage_live_rules(arg) for i, slot in slots.items()}
                    pipe.send((None, 'ok', result))
                except Exception as exc:
                    failure = _failure_payload(next(iter(slots.values())), cmd, arg, exc, config=config, failure_dir=failure_dir)
                    pipe.send((None, 'error', failure))
                continue
            if cmd in ('step_batch', 'step_batch_interned'):
                if cmd == 'step_batch_interned':
                    generation, arg = arg
                    if interned[0] != generation: interned = (generation, {})
                # Preserve each process's historical slot order. The learner
                # still receives all observations before its next policy call.
                results=[]
                for index,action in arg:
                    slot=slots[index]
                    try:
                        results.append((index,slot.command('step',action)))
                    except Exception as exc:
                        failure = _failure_payload(slot, 'step', action, exc, environment=index,
                                                   config=config, failure_dir=failure_dir)
                        pipe.send((None,'error',failure));break
                else:
                    if cmd == 'step_batch_interned':
                        results = intern_step(results, interned[1])
                    pipe.send((None,'ok',results))
                continue
            slot = slots[index]
            # First reset borrows only the parsed program/read-only catalog.
            # SourceRuntime constructs a new VM, RNG, host and globals per slot.
            if slot.backend == 'legacy' and slot.env.runtime is None and resources is not None:
                slot.env.runtime = resources
            try:
                result = slot.command(cmd, arg)
                if slot.backend == 'legacy':
                    resources = slot.env.runtime
                pipe.send((index, 'ok', result))
            except Exception as exc:
                failure = _failure_payload(slot, cmd, arg, exc, environment=index,
                                           config=config, failure_dir=failure_dir)
                # Another environment sharing this pipe can already have a
                # response in flight. Keep the error latched until close so
                # its next send cannot mask this exception with BrokenPipe.
                pipe.send((index, 'error', failure))
    finally: pipe.close()


class WorkerFailure(RuntimeError):
    def __init__(self, payload):
        super().__init__(payload['traceback'])
        self.payload = payload


class VectorEnv:
    def __init__(self, count, config, seed=0, parallel=True, timeout=180, workers=None, worker_cpus=None, failure_dir=None):
        if config.get('async_sampling'):
            raise ValueError('Asynchronous sampling is unsupported; use synchronous sampling')
        if count < 1: raise ValueError('env count must be positive')
        if worker_cpus is not None and (not worker_cpus or any(type(i) is not int or not 0 <= i < (os.cpu_count() or 1) for i in worker_cpus)):
            raise ValueError('worker_cpus must contain valid logical CPU indices')
        self.count, self.timeout = count, timeout
        self.config=config
        self.pipes, self.processes, self.slots = [], [], []
        self.pending = set()
        self.parallel = parallel and count > 1
        self.worker_count = min(count, workers or count) if self.parallel else 0
        if self.parallel and not 1 <= self.worker_count <= 60:
            raise ValueError('Use 1–60 worker processes; each can host multiple environments')
        self.owner = [i % self.worker_count for i in range(count)] if self.parallel else []
        if self.parallel:
            ctx = mp.get_context('spawn')
            for i in range(self.worker_count):
                parent, child = ctx.Pipe()
                indices = list(range(i, count, self.worker_count))
                cpu = worker_cpus[i % len(worker_cpus)] if worker_cpus else None
                p = ctx.Process(target=worker, args=(child, config, indices, seed, count, cpu, failure_dir), daemon=True)
                p.start(); child.close()
                self.pipes.append(parent); self.processes.append(p)
        else:
            self.slots = [Slot(config, seed+i, count) for i in range(count)]
            for i, slot in enumerate(self.slots): slot.environment_index = i

    def call(self, cmd, args=None, during_step=None):
        if during_step is not None and (cmd != 'step' or backend_name(self.config) != 'native'):
            raise ValueError('Preparation callback requires native synchronous steps')
        if self.pending: raise RuntimeError('Cannot issue barrier command during pending steps')
        args = args if args is not None else [None] * self.count
        if len(args) != self.count: raise ValueError('Expected one argument per worker')
        if not self.parallel:
            if during_step is not None: during_step()
            result = []
            for slot, arg in zip(self.slots, args):
                try: result.append(slot.command(cmd, arg))
                except Exception as exc:
                    raise WorkerFailure(_failure_payload(slot, cmd, arg, exc)) from exc
            return result
        if cmd=='step' and backend_name(self.config)=='native':
            return self._step_batches(args, during_step)
        # Large snapshot loads can exceed a Pipe's buffer. Sending multiple
        # loads to the same worker before reading its first large observation
        # deadlocks both ends. Keep ONE barrier command in flight per process,
        # while distinct worker processes still run concurrently.
        queues = [list(range(owner, self.count, self.worker_count)) for owner in range(self.worker_count)]
        def dispatch(owner):
            index = queues[owner].pop(0)
            self.pipes[owner].send((index, cmd, args[index]))
            self.pending.add(index)
        for owner in range(self.worker_count):
            dispatch(owner)
        result = [None] * self.count
        while self.pending:
            for i, data in self._receive_ready():
                result[i] = data
                if queues[self.owner[i]]:
                    dispatch(self.owner[i])
        return result

    def _step_batches(self,args,during_step=None):
        # One packet per process replaces the per-slot response/dispatch chain.
        # Snapshot loads keep their existing bounded one-command protocol.
        for owner,pipe in enumerate(self.pipes):
            commands=[(i,args[i]) for i in range(owner,self.count,self.worker_count)]
            pipe.send((None,'step_batch',commands))
        # Keep the all-environment barrier and RNG/sample order. CPU input
        # preparation runs while independent workers execute their steps.
        if during_step is not None: during_step()
        waiting=set(range(self.worker_count));result=[None]*self.count
        while waiting:
            pipes=[self.pipes[i] for i in sorted(waiting)]
            ready=wait(pipes,self.timeout)
            if not ready:raise TimeoutError('No worker completed a synchronous step batch within timeout')
            for pipe in ready:
                owner=self.pipes.index(pipe)
                try:_,status,rows=pipe.recv()
                except EOFError:raise RuntimeError('Sampling worker exited without a response')
                if status!='ok':raise WorkerFailure(rows)
                for i,data in rows:result[i]=data
                waiting.remove(owner)
        return result

    def send_steps(self, indices, actions):
        raise NotImplementedError('Asynchronous stepping is unsupported; use call("step", actions)')

    def receive_ready(self, min_ready=1, wait_ms=0):
        raise NotImplementedError('Asynchronous stepping is unsupported; use call("step", actions)')

    def _receive_ready(self):
        """Receive barrier commands; call() keeps one in flight per worker."""
        result = []
        pipes = [self.pipes[i] for i in sorted({self.owner[j] for j in self.pending})]
        ready = wait(pipes, timeout=self.timeout)
        if not ready:raise TimeoutError('No worker completed a step within timeout')
        for pipe in ready:
            try:i,status,data=pipe.recv()
            except EOFError:raise RuntimeError('Sampling worker exited without a response')
            self.pending.remove(i)
            if status!='ok':raise WorkerFailure(data)
            result.append((i,data))
        return result

    def close(self):
        for pipe in self.pipes:
            try: pipe.send((None, 'close', None))
            except (BrokenPipeError, EOFError, OSError): pass
        for p in self.processes:
            p.join(2)
            if p.is_alive(): p.terminate(); p.join(2)
        for pipe in self.pipes: pipe.close()

    def __enter__(self): return self
    def __exit__(self, *_): self.close()
