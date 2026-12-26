"""Inherited trainable modules, with first decisions emitting a composed Plan."""
from experiments.route11.inherited_policy import Models as LegacyModels
from .first_planner import first_forward


class Models(LegacyModels):
    uses_plan_emission=True
    def first_forward(self,env,q,draw):
        return first_forward(self,env,q,draw)
