"""Architecture flags for new conditional checkpoints, no training runtime."""

POLICY_FIELDS=('conditional_operation_conditioning','conditional_design','conditional_joint_policy','conditional_joint_actor',
               'conditional_joint_decisions','conditional_rd_mode','conditional_patch_max_regions','conditional_value_rate_fit')


def policy_switches(payload):
    saved=payload.get('args',{}) if isinstance(payload,dict) else {}
    if not isinstance(saved,dict):saved=vars(saved)
    if not saved.get('multi_condition_training'):return []
    saved=dict(saved)
    saved.setdefault('conditional_operation_conditioning',False)
    saved.setdefault('conditional_design','previous')
    saved.setdefault('conditional_joint_policy','legacy')
    saved.setdefault('conditional_value_rate_fit','components')
    result=[]
    for name in POLICY_FIELDS:
        if name in saved:result+=['--'+name,str(saved[name])]
    # Inference has no use for a training RD bank, replay or Q correction.
    return result+['--conditional_cv_alpha','0','--conditional_rd_curve_root','']
