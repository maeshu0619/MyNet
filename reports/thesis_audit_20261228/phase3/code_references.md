# 今回限定確認したコードの行番号

現ソースのASTから取得。過去Runがこのソースと完全同一だったことの証明ではない。

## models/route9/policy.py

- [EditingPolicy](/home/maejima/MasterEx/myNet/models/route9/policy.py:7)
- [forward](/home/maejima/MasterEx/myNet/models/route9/policy.py:12)
- [initialize](/home/maejima/MasterEx/myNet/models/route9/policy.py:21)

## models/route6/model.py

- [configuration](/home/maejima/MasterEx/myNet/models/route6/model.py:13)
- [load_model](/home/maejima/MasterEx/myNet/models/route6/model.py:41)
- [configure_finetuning](/home/maejima/MasterEx/myNet/models/route6/model.py:64)
- [forward](/home/maejima/MasterEx/myNet/models/route6/model.py:77)

## experiments/route9_online/foundation.py

- [references](/home/maejima/MasterEx/myNet/experiments/route9_online/foundation.py:30)
- [protect](/home/maejima/MasterEx/myNet/experiments/route9_online/foundation.py:55)
- [Foundation](/home/maejima/MasterEx/myNet/experiments/route9_online/foundation.py:106)
- [Environment](/home/maejima/MasterEx/myNet/experiments/route9_online/foundation.py:155)
- [Environments](/home/maejima/MasterEx/myNet/experiments/route9_online/foundation.py:173)
- [setup](/home/maejima/MasterEx/myNet/experiments/route9_online/foundation.py:141)
- [encode](/home/maejima/MasterEx/myNet/experiments/route9_online/foundation.py:156)
- [get](/home/maejima/MasterEx/myNet/experiments/route9_online/foundation.py:179)
- [close](/home/maejima/MasterEx/myNet/experiments/route9_online/foundation.py:189)

## experiments/route9_refine/policy.py

- [SplitPolicy](/home/maejima/MasterEx/myNet/experiments/route9_refine/policy.py:8)
- [forward](/home/maejima/MasterEx/myNet/experiments/route9_refine/policy.py:31)

## experiments/route9_joint/value.py

- [ValuePolicy](/home/maejima/MasterEx/myNet/experiments/route9_joint/value.py:20)
- [initial_state](/home/maejima/MasterEx/myNet/experiments/route9_joint/value.py:37)
- [restore_counts](/home/maejima/MasterEx/myNet/experiments/route9_joint/value.py:47)
- [features](/home/maejima/MasterEx/myNet/experiments/route9_joint/value.py:106)
- [candidates](/home/maejima/MasterEx/myNet/experiments/route9_joint/value.py:135)
- [select_follow](/home/maejima/MasterEx/myNet/experiments/route9_joint/value.py:164)
- [forward](/home/maejima/MasterEx/myNet/experiments/route9_joint/value.py:29)
- [scores](/home/maejima/MasterEx/myNet/experiments/route9_joint/value.py:32)
- [priority](/home/maejima/MasterEx/myNet/experiments/route9_joint/value.py:63)

## experiments/route9_joint/run.py

- [observation](/home/maejima/MasterEx/myNet/experiments/route9_joint/run.py:19)
- [log_rate](/home/maejima/MasterEx/myNet/experiments/route9_joint/run.py:24)
- [Study](/home/maejima/MasterEx/myNet/experiments/route9_joint/run.py:31)
- [main](/home/maejima/MasterEx/myNet/experiments/route9_joint/run.py:359)
- [save](/home/maejima/MasterEx/myNet/experiments/route9_joint/run.py:98)
- [proposal](/home/maejima/MasterEx/myNet/experiments/route9_joint/run.py:115)
- [optimize](/home/maejima/MasterEx/myNet/experiments/route9_joint/run.py:120)
- [record](/home/maejima/MasterEx/myNet/experiments/route9_joint/run.py:137)
- [train](/home/maejima/MasterEx/myNet/experiments/route9_joint/run.py:145)
- [validate](/home/maejima/MasterEx/myNet/experiments/route9_joint/run.py:247)

## experiments/route9_precision/learner.py

- [Ranker](/home/maejima/MasterEx/myNet/experiments/route9_precision/learner.py:18)
- [supported](/home/maejima/MasterEx/myNet/experiments/route9_precision/learner.py:32)
- [dataset](/home/maejima/MasterEx/myNet/experiments/route9_precision/learner.py:40)
- [rank_loss](/home/maejima/MasterEx/myNet/experiments/route9_precision/learner.py:70)
- [policy_loss](/home/maejima/MasterEx/myNet/experiments/route9_precision/learner.py:81)
- [measure](/home/maejima/MasterEx/myNet/experiments/route9_precision/learner.py:88)
- [stage_support](/home/maejima/MasterEx/myNet/experiments/route9_precision/learner.py:137)
- [save](/home/maejima/MasterEx/myNet/experiments/route9_precision/learner.py:153)
- [train](/home/maejima/MasterEx/myNet/experiments/route9_precision/learner.py:159)
- [select](/home/maejima/MasterEx/myNet/experiments/route9_precision/learner.py:298)
- [forward](/home/maejima/MasterEx/myNet/experiments/route9_precision/learner.py:25)
- [utility](/home/maejima/MasterEx/myNet/experiments/route9_precision/learner.py:28)

## experiments/route9_toprefine/model.py

- [DeltaHead](/home/maejima/MasterEx/myNet/experiments/route9_toprefine/model.py:26)
- [load](/home/maejima/MasterEx/myNet/experiments/route9_toprefine/model.py:37)
- [groups](/home/maejima/MasterEx/myNet/experiments/route9_toprefine/model.py:47)
- [top_penalty](/home/maejima/MasterEx/myNet/experiments/route9_toprefine/model.py:70)
- [local_rank_loss](/home/maejima/MasterEx/myNet/experiments/route9_toprefine/model.py:81)
- [score](/home/maejima/MasterEx/myNet/experiments/route9_toprefine/model.py:96)
- [aggregate](/home/maejima/MasterEx/myNet/experiments/route9_toprefine/model.py:127)
- [calibrate](/home/maejima/MasterEx/myNet/experiments/route9_toprefine/model.py:152)
- [fit](/home/maejima/MasterEx/myNet/experiments/route9_toprefine/model.py:175)
- [run](/home/maejima/MasterEx/myNet/experiments/route9_toprefine/model.py:237)
- [choose](/home/maejima/MasterEx/myNet/experiments/route9_toprefine/model.py:310)
- [forward](/home/maejima/MasterEx/myNet/experiments/route9_toprefine/model.py:33)

## experiments/route9_selector/train.py

- [data](/home/maejima/MasterEx/myNet/experiments/route9_selector/train.py:36)
- [bank_signature](/home/maejima/MasterEx/myNet/experiments/route9_selector/train.py:56)
- [matched_prior](/home/maejima/MasterEx/myNet/experiments/route9_selector/train.py:60)
- [Head](/home/maejima/MasterEx/myNet/experiments/route9_selector/train.py:70)
- [loss](/home/maejima/MasterEx/myNet/experiments/route9_selector/train.py:102)
- [fit](/home/maejima/MasterEx/myNet/experiments/route9_selector/train.py:127)
- [predict](/home/maejima/MasterEx/myNet/experiments/route9_selector/train.py:167)
- [calibrate](/home/maejima/MasterEx/myNet/experiments/route9_selector/train.py:171)
- [audit](/home/maejima/MasterEx/myNet/experiments/route9_selector/train.py:182)
- [summary](/home/maejima/MasterEx/myNet/experiments/route9_selector/train.py:217)
- [sequence_name](/home/maejima/MasterEx/myNet/experiments/route9_selector/train.py:232)
- [out_of_group_predictions](/home/maejima/MasterEx/myNet/experiments/route9_selector/train.py:236)
- [cross_fit](/home/maejima/MasterEx/myNet/experiments/route9_selector/train.py:249)
- [study](/home/maejima/MasterEx/myNet/experiments/route9_selector/train.py:273)
- [train](/home/maejima/MasterEx/myNet/experiments/route9_selector/train.py:348)
- [main](/home/maejima/MasterEx/myNet/experiments/route9_selector/train.py:410)
- [forward](/home/maejima/MasterEx/myNet/experiments/route9_selector/train.py:93)

## experiments/route9_selector/collect.py

- [actor_from](/home/maejima/MasterEx/myNet/experiments/route9_selector/collect.py:45)
- [LockedBudget](/home/maejima/MasterEx/myNet/experiments/route9_selector/collect.py:54)
- [BankEnvironment](/home/maejima/MasterEx/myNet/experiments/route9_selector/collect.py:64)
- [collect](/home/maejima/MasterEx/myNet/experiments/route9_selector/collect.py:83)
- [charge](/home/maejima/MasterEx/myNet/experiments/route9_selector/collect.py:59)
- [encode](/home/maejima/MasterEx/myNet/experiments/route9_selector/collect.py:65)
- [measure](/home/maejima/MasterEx/myNet/experiments/route9_selector/collect.py:107)

## experiments/route9_stability/learning.py

- [restore](/home/maejima/MasterEx/myNet/experiments/route9_stability/learning.py:17)
- [advantage](/home/maejima/MasterEx/myNet/experiments/route9_stability/learning.py:22)
- [limitation](/home/maejima/MasterEx/myNet/experiments/route9_stability/learning.py:33)
- [Learner](/home/maejima/MasterEx/myNet/experiments/route9_stability/learning.py:44)
- [behavior](/home/maejima/MasterEx/myNet/experiments/route9_stability/learning.py:57)
- [initialize](/home/maejima/MasterEx/myNet/experiments/route9_stability/learning.py:65)
- [choose_start](/home/maejima/MasterEx/myNet/experiments/route9_stability/learning.py:79)
- [rank](/home/maejima/MasterEx/myNet/experiments/route9_stability/learning.py:94)
- [candidates](/home/maejima/MasterEx/myNet/experiments/route9_stability/learning.py:100)
- [select](/home/maejima/MasterEx/myNet/experiments/route9_stability/learning.py:128)
- [value_features](/home/maejima/MasterEx/myNet/experiments/route9_stability/learning.py:174)
- [update_actor](/home/maejima/MasterEx/myNet/experiments/route9_stability/learning.py:177)
- [step](/home/maejima/MasterEx/myNet/experiments/route9_stability/learning.py:221)
- [adapt](/home/maejima/MasterEx/myNet/experiments/route9_stability/learning.py:419)
- [payload](/home/maejima/MasterEx/myNet/experiments/route9_stability/learning.py:451)
- [load](/home/maejima/MasterEx/myNet/experiments/route9_stability/learning.py:461)

## experiments/route11/inherited_policy.py

- [Decisions](/home/maejima/MasterEx/myNet/experiments/route11/inherited_policy.py:24)
- [Dispersed](/home/maejima/MasterEx/myNet/experiments/route11/inherited_policy.py:48)
- [refinement](/home/maejima/MasterEx/myNet/experiments/route11/inherited_policy.py:62)
- [group_pool](/home/maejima/MasterEx/myNet/experiments/route11/inherited_policy.py:84)
- [top_decision](/home/maejima/MasterEx/myNet/experiments/route11/inherited_policy.py:97)
- [LocalProposals](/home/maejima/MasterEx/myNet/experiments/route11/inherited_policy.py:114)
- [select_first](/home/maejima/MasterEx/myNet/experiments/route11/inherited_policy.py:131)
- [Models](/home/maejima/MasterEx/myNet/experiments/route11/inherited_policy.py:147)
- [pick](/home/maejima/MasterEx/myNet/experiments/route11/inherited_policy.py:32)
- [scores](/home/maejima/MasterEx/myNet/experiments/route11/inherited_policy.py:54)
- [propose](/home/maejima/MasterEx/myNet/experiments/route11/inherited_policy.py:120)
- [first_forward](/home/maejima/MasterEx/myNet/experiments/route11/inherited_policy.py:173)
- [second_forward](/home/maejima/MasterEx/myNet/experiments/route11/inherited_policy.py:204)

## experiments/route11/inherited_training.py

- [rd_cost](/home/maejima/MasterEx/myNet/experiments/route11/inherited_training.py:22)
- [utility](/home/maejima/MasterEx/myNet/experiments/route11/inherited_training.py:39)
- [outcome](/home/maejima/MasterEx/myNet/experiments/route11/inherited_training.py:44)
- [update](/home/maejima/MasterEx/myNet/experiments/route11/inherited_training.py:51)

## experiments/route12/shared_training.py

- [update](/home/maejima/MasterEx/myNet/experiments/route12/shared_training.py:16)

## experiments/route12/shared_run.py

- [AnchorPreview](/home/maejima/MasterEx/myNet/experiments/route12/shared_run.py:56)
- [state_for](/home/maejima/MasterEx/myNet/experiments/route12/shared_run.py:65)
- [fingerprint](/home/maejima/MasterEx/myNet/experiments/route12/shared_run.py:71)
- [reference_path](/home/maejima/MasterEx/myNet/experiments/route12/shared_run.py:79)
- [result_row](/home/maejima/MasterEx/myNet/experiments/route12/shared_run.py:87)
- [evaluate](/home/maejima/MasterEx/myNet/experiments/route12/shared_run.py:160)
- [checkpoint](/home/maejima/MasterEx/myNet/experiments/route12/shared_run.py:188)
- [train](/home/maejima/MasterEx/myNet/experiments/route12/shared_run.py:196)
- [render](/home/maejima/MasterEx/myNet/experiments/route12/shared_run.py:299)
- [names_for](/home/maejima/MasterEx/myNet/experiments/route12/shared_run.py:304)
- [main](/home/maejima/MasterEx/myNet/experiments/route12/shared_run.py:317)
- [features](/home/maejima/MasterEx/myNet/experiments/route12/shared_run.py:57)
- [probe](/home/maejima/MasterEx/myNet/experiments/route12/shared_run.py:209)
- [end_episode](/home/maejima/MasterEx/myNet/experiments/route12/shared_run.py:226)

## experiments/route12/shared_policy.py

- [proposals](/home/maejima/MasterEx/myNet/experiments/route12/shared_policy.py:9)
- [select](/home/maejima/MasterEx/myNet/experiments/route12/shared_policy.py:29)
- [completed_plan](/home/maejima/MasterEx/myNet/experiments/route12/shared_policy.py:44)
- [Models](/home/maejima/MasterEx/myNet/experiments/route12/shared_policy.py:50)
- [second_forward](/home/maejima/MasterEx/myNet/experiments/route12/shared_policy.py:52)

## experiments/route12/counterfactual.py

- [Intervention](/home/maejima/MasterEx/myNet/experiments/route12/counterfactual.py:17)
- [conditional_risk](/home/maejima/MasterEx/myNet/experiments/route12/counterfactual.py:36)
- [teacher_trace](/home/maejima/MasterEx/myNet/experiments/route12/counterfactual.py:50)
- [behavior_policy_loss](/home/maejima/MasterEx/myNet/experiments/route12/counterfactual.py:64)
- [update](/home/maejima/MasterEx/myNet/experiments/route12/counterfactual.py:88)
- [pick](/home/maejima/MasterEx/myNet/experiments/route12/counterfactual.py:22)

## experiments/route12/first_planner.py

- [count_plan](/home/maejima/MasterEx/myNet/experiments/route12/first_planner.py:21)
- [first_forward](/home/maejima/MasterEx/myNet/experiments/route12/first_planner.py:29)
