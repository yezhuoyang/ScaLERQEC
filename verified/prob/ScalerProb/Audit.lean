import ScalerProb.Elimination
import ScalerCore.Audit
import ScalerProb.Example
import ScalerProb.Families

/-!
# What the main theorems rest on

`#audit` (`ScalerCore/Audit.lean`) prints the axioms of theorems, and is an error if one of them uses more than the three
standard axioms of Lean. In particular no proof contains `sorry` or `native_decide`.
-/

namespace ScalerProb

-- T4, alias tables: exact counts of random words, and the laws that follow
#audit card_event card_pick Alias.law_apply Alias.map_event
-- T3, parities of Poisson events
#audit events_split events_parity events_noise events_noise_chunk events_by_shot events_map
-- Channels, exclusive groups, coins, and the law of a fault table
#audit char_injective channel_rates channel_rates_unique channel_symptoms flipProb_of_rate depolarize1 depolarize2 noise_merge
#audit exclusive_rates xorList_keepFirst events_table FaultTable.groupLaw_congr coins_span
-- From quantum mechanics to the fault table: random faults, one channel, all channels, and all together
#audit noisy_law product_channel exclusive_channel coin_channel channels_law circuit_law
-- T6, estimators
#audit failureRate_eq_tsum failureRate_eq_strata stratified_mean stratified_variance
#audit importance_general importance_mean importance_estimator importance_mixture importance_laws
#audit failAt_le_of_tv failAt_le_of_ratio le_failAt_of_ratio
-- T7, the ladder
#audit reversed_one reversed_many Reversed.seed ladder ladder_weight_mean ladder_weights sequence_toList
#audit Fair.start sweep_pass Fair.between Fair.mean_ratio
-- What total variation distance means, and random words
#audit prob_le_add_tv exists_prob_eq_add_tv two_mul_tv uniformWords_eq uniformWords_run
-- The law of the kernel `scatter`, of the other stages, of a whole chunk, and of a whole run
#audit scatter_law EventTable.table_law Coins.law_flips Background.law_flips Close.tv_le close_events chunk_law run_law
-- The noise model of the sampler is the one of the fault table
#audit Sampler.noise_eq
-- One call of the printed kernel `scatter`: code, bits and probabilities together
#audit scatter_code_law
-- The printed code of `Sampler`
#audit Block.implements Grouped.implements Coins.implements Background.implements Sampler.implements chunk_code run_code
#audit run_code_law
-- The same for long shots, which are drawn in a sliding window
#audit LongSampler.chunk_code LongSampler.run_code_law LongSampler.noise_eq
-- `EventSampler`: the law of what it returns, and its printed code
#audit EventSampler.law_render EventSampler.law_sample EventSampler.failureRate_eq EventSampler.failAt_table
#audit EventSampler.render_code EventSampler.sample_code
-- The main theorems: from quantum mechanics to the printed code
#audit FaultTable.shot_at Describes.exists_law EventSampler.noise_eq
#audit Sampler.quantum_to_code LongSampler.quantum_to_code EventSampler.quantum_to_strata
-- Code families: the checks of lifted products commute, and what the ancillas of a schedule measure
#audit Families.hx_mul_hz Families.x_check Families.z_check Families.first_or_first
-- Exact logical error rates after post-selection
#audit Elimination.table_law Elimination.law_faults Elimination.Plan.postselected Elimination.quantum_to_postselected

end ScalerProb
