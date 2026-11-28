"""Architecture flags for new conditional checkpoints, no training runtime."""

POLICY_FIELDS=('conditional_operation_conditioning','conditional_design','conditional_joint_policy','conditional_joint_actor',
               'conditional_joint_decisions','conditional_rd_mode','conditional_patch_max_regions','conditional_value_rate_fit')


def checkpoint_tensor_matches(name, saved, restored, conditional=False):
    """Exact equality, including the True-only inactive shadow NaN sentinel.

    Never accept NaN in an arbitrary parameter or replace the sentinel value.
    """
    import torch
    if torch.equal(saved, restored):return True
    return bool(conditional and name=='single_plan_shadow_balance_scale'
        and saved.shape==restored.shape and saved.numel()==1 and saved.dtype==restored.dtype
        and saved.dtype.is_floating_point and torch.isnan(saved).all() and torch.isnan(restored).all())


def policy_switches(payload):
    saved=payload.get('args',{}) if isinstance(payload,dict) else {}
    if not isinstance(saved,dict):saved=vars(saved)
    if saved.get('training_route')==3:
        from models.utils.testing.simple_inference import POLICY_FIELDS as SIMPLE_POLICY_FIELDS,LEGACY_POLICY_DEFAULTS
        result=['--test_route','3','--test_force_single_plan_student','false']
        for name in SIMPLE_POLICY_FIELDS:
            if name in saved or name in LEGACY_POLICY_DEFAULTS:
                value=saved.get(name,LEGACY_POLICY_DEFAULTS.get(name))
                result+=['--'+name]+([str(v) for v in value] if isinstance(value,(list,tuple)) else [str(value)])
        return result+['--conditional_cv_alpha','0','--conditional_rd_curve_root','']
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
