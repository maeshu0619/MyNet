"""後続の実測改善、被覆、ばらつきが揃った場合だけ探索を集中する。"""
import numpy as np
from experiments.route9.curriculum import Curriculum


class SuccessCurriculum(Curriculum):
    def observe(self,step,record):
        previous=self.phase
        result=super().observe(step,record)
        recent=self.history[-self.config['adapt_window']:]
        gains=np.asarray([r['follow_gain'] for r in recent])
        variance=float(gains.var()) if len(gains) else 0.
        margin=float(gains.mean()-2*np.sqrt(variance/max(len(gains),1))) if len(gains) else 0.
        # これは探索制御用の保守的な指標であり、独立標本の統計的保証とは呼ばない。
        if previous==2 and self.phase==3 and margin<=0:
            self.phase=2;self.entered=step
            self.temperature=self.config['initial_temperature']*.8
            self.epsilon=self.config['initial_epsilon']*.75
        if self.phase==3 and margin<=0:
            self.temperature=min(self.config['initial_temperature'],self.temperature+.05)
            self.epsilon=min(self.config['initial_epsilon'],self.epsilon+.02)
        result.update(self.settings(),gain_variance=variance,conservative_gain=margin)
        return result
