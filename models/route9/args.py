"""Route9だけの訓練設定。既定のStepは完成軌跡とoptimizer更新。"""
from dataclasses import dataclass, asdict


@dataclass
class Settings:
    episodes: int = 32
    steps_per_episode: int = 128
    execution: str = 'fast'
    native_backend: str = 'auto'
    native_threads: int = 2
    metric_threads: int = 2
    native_memory_mib: int = 4096
    initial_validation: str = 'deferred'
    max_decisions: int = 4
    structural_budget: int = 1024
    scopes: tuple = (1, 4, 16, 64)
    lr: float = 1e-4
    beta: float = 0.
    clip: float = 5.
    root_step_kl: float = .0005
    validation_every: int = 256
    patience: int = 3
    min_broad_updates: int = 16
    min_improve_updates: int = 32
    adapt_window: int = 16
    seed: int = 938
    initial_temperature: float = 2.5
    initial_epsilon: float = .30
    minimum_epsilon: float = .05
    actual_budget: int = 4096
    hours: float = 24.
    def dictionary(self):return asdict(self)


def validate(c):
    for k in ('episodes','steps_per_episode','max_decisions','structural_budget','validation_every','adapt_window','patience','min_broad_updates','min_improve_updates'):
        if c[k]<1:raise ValueError(k+'は1以上')
    if not c['scopes'] or 1 not in c['scopes'] or any(x<1 for x in c['scopes']):raise ValueError('scopesは1を含む正整数列')
    if c.get('execution','legacy') not in ('legacy','fast','streaming'):raise ValueError('executionはlegacy/fast/streaming')
    if c.get('native_backend','cpu') not in ('cpu','hybrid','cuda','auto'):raise ValueError('native-backendはauto/cpu/hybrid/cuda')
    if c.get('initial_validation','before') not in ('before','deferred'):raise ValueError('initial-validationはbefore/deferred')
    if c.get('native_threads',2)<1 or c.get('metric_threads',2)<1:raise ValueError('処理thread数は1以上')
    if c['lr']<=0 or c['beta']<0 or c['clip']<=0 or c['root_step_kl']<0:raise ValueError('学習設定の範囲外')
    if not 0<c['minimum_epsilon']<=c['initial_epsilon']<1 or c['initial_temperature']<=0:raise ValueError('探索設定の範囲外')
