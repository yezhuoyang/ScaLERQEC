import LogicalQ.Block
import LogicalQ.Branch
import LogicalQ.Complete
import LogicalQ.Certificate
import LogicalQ.Example
import LogicalQ.Hoare
import LogicalQ.Loop
import LogicalQ.Many
import LogicalQ.Matrices
import LogicalQ.Memory
import LogicalQ.Steps
import LogicalQ.NoiseEquations
import LogicalQ.NoiseExample
import LogicalQ.NoiseFast
import LogicalQ.NoiseLoops
import LogicalQ.NoiseOutputs
import LogicalQ.NoiseSmall
import LogicalQ.NoiseTable
import LogicalQ.Repeat
import LogicalQ.Rounds
import LogicalQ.TableProof
import LogicalQ.SameCircuit
import LogicalQ.EachQubit
import LogicalQ.SameNoise
import LogicalQ.KeptShots
import LogicalQ.KeptDecoded
import LogicalQ.InjectedExample
import LogicalQ.SetsExample
import LogicalQ.RangeExample
import LogicalQ.WeighsFast
import LogicalQ.StepsColors
import LogicalQ.Seen
import LogicalQ.library.Concatenated
import LogicalQ.library.Hypergraph
import LogicalQ.library.Iceberg
import LogicalQ.library.ParityY
import LogicalQ.library.Planar
import LogicalQ.library.Surface
import LogicalQ.library.Toric
import LogicalQ.Source
import LogicalQ.StepsRounds
import LogicalQ.StepsSets
import LogicalQ.StepsStretch
import LogicalQ.StepsSame
import LogicalQ.StretchExample
import LogicalQ.StepsWays
import LogicalQ.StepsGiven
import LogicalQ.StepsHalves
import LogicalQ.StepsSum
import LogicalQ.NearLines
import LogicalQ.StepsGroups
import LogicalQ.AverageExample
import LogicalQ.CounterText
import LogicalQ.ForSmallest
import LogicalQ.StepsFlips
import LogicalQ.ForFewest
import LogicalQ.ColorLines
import LogicalQ.KeptExactly
import LogicalQ.Distillation
import LogicalQ.ToricText
import LogicalQ.Digits
import LogicalQ.KeptShare
import LogicalQ.SpectrumRun
import LogicalQ.Curve
import LogicalQ.FewErrors
import LogicalQ.CurveFew
import LogicalQ.CurveTables
import LogicalQ.RangeWeights
import LogicalQ.RangeCurve
import LogicalQ.RangeLines
import LogicalQ.PerRound
import LogicalQ.CurveRate
import LogicalQ.CurveUnits
import LogicalQ.SpectrumEvents
import LogicalQ.SpectrumWide
import LogicalQ.KeptRange
import LogicalQ.FewTimes
import LogicalQ.FewAnswers
import LogicalQ.KeptFew
import LogicalQ.RangeKinds
import LerProof.SameQuick
import LogicalQ.KeptCurve
import LogicalQ.library.SurfaceWords
import LogicalQ.RangedLines
import LogicalQ.BridgeQuick
import LogicalQ.BridgeEdges
import LogicalQ.BridgeNear
import LogicalQ.BridgeTime
import LogicalQ.BridgePacked
import LogicalQ.BridgeCounts
import LogicalQ.BridgeNearCounts
import ScalerCore.Audit
import LogicalQ.CondSums
import LogicalQ.AverageCallsExample
import LogicalQ.RateCalls
import LogicalQ.EveryRate
import LogicalQ.QuickTable
import LogicalQ.CurveCrossing
import LogicalQ.CurveRoundsExample
import LogicalQ.WeighsShort
import LogicalQ.WeighsOnce
import LogicalQ.RangedOnce
import LogicalQ.SameTable
import LogicalQ.CourseOnce
import LogicalQ.Least
import LerProof.Regions
import LogicalQ.RepeatLines
import LogicalQ.RepeatInLine
import LogicalQ.AdaptiveTables
/-!
# The axioms behind LogicalQ

`#audit` is an error if a theorem uses more than the three standard axioms of Lean.
-/
namespace LogicalQ
#audit check_sound teleport_right tries_right
#audit Circuit.pull_right Derivation.meets Example.teleport_X Example.branches_right
#audit Circuit.H_is Circuit.S_is Circuit.CX_is Circuit.CZ_is Circuit.X_is Circuit.Y_is Circuit.Z_is Circuit.S_DAG_is Circuit.CY_is Circuit.SWAP_is
#audit Circuit.SQRT_X_is Circuit.SQRT_X_DAG_is Circuit.SQRT_Y_is Circuit.SQRT_Y_DAG_is Circuit.C_XYZ_is Circuit.C_ZYX_is
#audit Circuit.fix_is Circuit.prepare_is
#audit H_rec Example.loop_right
#audit Derivation.triple Triple.init Triple.meas Triple.pauli Triple.gate Triple.abort Triple.skip Triple.seq Triple.ite Triple.weaken
#audit Triple.cases Triple.never Triple.again Triple.repeat Program.Meets.repeat Many.repeat Memory.meets
  Memory.steps_right
#audit Derived.right complete Program.complete Source.complete
#audit Iceberg.valid Iceberg.css Surface.valid Surface.weight Surface.css Surface.xzzx_valid Surface.xzzx_weight
#audit Surface.rectangle_valid Surface.rectangle_weight Surface.rectangle_css
#audit Sheet.C_rows Code.C_product Table.C_word Table.C_turned
#audit product_distance Solved.Lists.count Solved.Lists.logical Solved.Lists.lower
#audit Toric.valid Toric.weight Toric.css Toric.rectangle_valid Toric.rectangle_weight Toric.rectangle_css
#audit Planar.valid Planar.weight Planar.css Planar.rectangle_valid Planar.rectangle_weight Planar.rectangle_css
#audit Circuit.seen Circuit.discarded Circuit.detector Circuit.flips_mul Circuit.flips_all Meets.seen Program.Meets.seen
#audit Concatenated.sound Concatenated.lower Concatenated.upper Concatenated.weight Concatenated.css
#audit Sheet.C_inside Code.AtLeast.inside Code.AtMost.inside
#audit Qubits.valid Qubits.short Qubits.weight Qubits.css ParityY.valid Surface.short Iceberg.short
#audit Sheet.C_commute Sheet.C_count Sheet.C_logical Sheet.C_distance Sheet.C_search Sheet.C_halves Sheet.C_copies Sheet.C_operator
#audit Sheet.C_weight Sheet.C_degree Sheet.C_css Sheet.C_branch Branch.Tight.parts Branch.Tight.move
#audit Sheet.C_values Table.C_one Table.C_shift Table.C_transposed Table.C_plus Table.C_beside Table.C_above Table.C_kron Table.C_times Table.C_none Table.C_power
#audit Sheet.commute_iff Sheet.count_iff Sheet.logical_iff Sheet.lower_iff Sheet.upper_iff Sheet.not_lower
#audit Sheet.weight_iff Sheet.degree_iff Sheet.css_iff
#audit Many.meets Many.program
#audit Term.word_right Term.plain_right Program.meets Meets.every On.all H_lines H_short H_cases H_never
#audit Noise.Model.promised Noise.Model.table_right Noise.Model.short_right Noise.Model.wrong_right Noise.Model.small
#audit Noise.placed_sites Noise.Model.fits_right Noise.Model.fitsAll_right Noise.Model.outputs_right Noise.Model.table_outputs Noise.uniform_spread Noise.Model.IsNoiseOf.sees Noise.isTable_right
#audit Noise.unreported_iff Noise.Does.loud_right
#audit Noise.Model.equal_right Noise.Model.unequal_right Noise.Model.loose_right
#audit Noise.Derives.sound Noise.Derives.complete Experiment.holds
#audit H_flow H_decoder H_more H_just H_promise H_opposite H_twins H_groups H_twins_groups H_lighter H_weaken_opposite H_weaken_lighter H_weaken_others Fact.Holds.decided Fact.Holds.decided_on H_promise_happens H_promise_decided Fact.Holds.same H_above H_below H_every H_both
#audit H_flow_fewest H_decoder_fewest H_search H_decoder_answers H_ties H_union_ties H_fewest H_many H_promise_rest H_union H_halves
#audit H_twins_alike H_groups_alike H_ties_outside H_union_others H_union_first
#audit H_for H_decoder_least H_decoder_some H_one H_rounds H_groups_search H_tie H_first H_two H_either H_many_places H_upper H_alone H_lower Found.checked_rounds
#audit Event.at_any Event.at_all EachQubit.same_start EachQubit.same_event EachQubit.too_long EachQubit.too_long' EachQubit.not_one EachQubit.not_all EachQubit.not_all'
#audit H_table Noise.sureIn_le H_conseq_smallest H_groups_least H_groups_few H_groups_most H_sum_many H_union_many
#audit Noise.Stretch.of Noise.Stretch.rounds Noise.Stretch.table Noise.Derives.ends_quiet Found.Right.of Found.Right.flow Found.Right.merged Found.Right.every Experiment.same_of
#audit StretchExample.right
#audit Noise.Derives.every Ways.alone Ways.end_right Ways.Derives.ways H_merged H_independent H_families H_parts
#audit Noise.Model.ends_certified Noise.Back.back_right Noise.Asked.known_right Noise.Back.knowsAll_right Found.known_of every_function rounded_right Weighs.fitted Experiment.holds_shared Experiment.holds_every Experiment.holds_sum Experiment.holds_near Experiment.holds_rated Experiment.holds_colored
#audit group_ends rate_split H_sum_least H_sum_most H_weaken_least H_weaken_most
#audit Weighs.Close.whole H_flow_known H_class H_decoder_near H_sum_every H_sum_some H_sum_any H_weaken_every H_weaken_some H_weaken_any Experiment.holds_lines H_flipped H_sum_often H_sum_given Experiment.holds_shots
#audit Experiment.Lightest.unseen H_kept_class H_kept_often H_kept_every H_kept_some H_kept_weaken_every H_kept_weaken_some Experiment.holds_kept_lines KeptDecoded.kept_decoded KeptDecoded.not_so_many
#audit InjectedExample.meets InjectedExample.not_known InjectedExample.not_there
#audit Noise.every_of Noise.Model.ends_if Experiment.told Experiment.holds_kept Experiment.holds_lower KeptShots.kept_shots KeptShots.kept_lines SetsExample.flips12 SetsExample.flips21 SetsExample.not_mixed SetsExample.not_missing SetsExample.not_twice Average.holds Noise.H_split Noise.H_mean Noise.Repeat.pair_rounds KeptShots.minus_same KeptShots.minus_one KeptShots.no_answer Weighs.fits_of Weighs.sharp_of
#audit Noise.BySyndrome.counts_sound Noise.BySyndrome.split_counts Noise.BySyndrome.Derives.split H_conseq_shares H_counted H_shares_least H_shares_few H_shares_many H_shares_union ClassCounts.split ClassCounts.share
#audit Noise.sum_happen Noise.sum_just Noise.same_numbers Noise.Model.kindAt_right Noise.Model.share_of_rates Noise.risk_ofCount Noise.risk_ofCount_just weights_sets smallests_iff Experiment.inRange_iff Experiment.holds_given
#audit Experiment.allowed_right RangeExample.not_beyond RangeExample.nothing
#audit Noise.BySyndrome.Smallest.tie Noise.in_halves Noise.Derives.halves_least Noise.Derives.halves_most Experiment.holds_first
#audit Counted.of_plain Counted.between
#audit SameNoise.whole SameNoise.not_ideal SameNoise.on_two SameNoise.not_one SameNoise.nothing SameNoise.not_a_noisy_result SameNoise.two_rounds SameNoise.not_one_round SameNoise.in_rounds SameNoise.not_once SameNoise.not_two_qubits SameNoise.not_late SameNoise.not_before SameNoise.not_after
#audit Noise.Example.right_promised Noise.Example.wrong_broken Noise.Example.circuit_right Noise.Example.lossy_promised Noise.Example.lossy_broken Noise.Example.right_equal Noise.Example.wrong_equal
#audit Colored.smallest_iff Experiment.HoldsForColors.smallest
#audit Noise.Cycles.of_search Noise.Derives.cycles_least Noise.Derives.cycles_most H_search_cycles H_search_apart H_fewest_cycles H_ties_cycles H_union_cycles H_cycles_few H_cycles_many H_cycles_union H_twins_cycles H_cycles_least Experiment.holds_cycles
#audit Found.seen_rate Found.flips_sources H_noise Found.One.last H_flow_flips
#audit Derives.by_count Experiment.holds_for_fewest Experiment.holds_for_cycles Experiment.holds_for_counts
#audit H_class_smallest H_decoder_smallest H_sum_answers_every H_sum_answers_some H_weaken_answers_every H_weaken_answers_some Experiment.holds_color_lines
#audit Noise.Characters.prob_zero Noise.Characters.prob_tallied H_values H_words H_sum_words H_minus_kept Found.tells Experiment.holds_exactly KeptExactly.kept_exactly KeptExactly.not_two KeptExactly.not_there
#audit Distillation.Protocol.error_eq Distillation.zErrors_like Distillation.pauliErrors_like Distillation.one_error Distillation.not_prepares
#audit H_class_smallest H_decoder_smallest H_sum_answers_every H_sum_answers_some H_weaken_answers_every H_weaken_answers_some Experiment.holds_color_lines
#audit measured_ops Rows.checking_meets good_words places_word seen_iff Noise.OneLayer.noise_right Noise.OneLayer.ends Noise.OneLayer.exists_smallest
#audit Layers.Far.turns_le Layers.Far.rings_least Layers.Far.loop Layers.Far.half_loop Layers.Far.half_le Layers.Far.loops_most Torus.far Torus.lost_every Torus.lost_smallest
#audit Torus.rows_code Torus.program_meets Torus.layers Torus.every_decoder Torus.smallest_set Torus.goes_to_zero Torus.to_zero Torus.F_is Torus.lower_lines Torus.upper_lines Torus.toric_every Torus.toric_smallest
#audit Checked.H_lines Checked.H_short AverageCalls.H_way AverageCalls.H_way_plan AverageCalls.H_calls AverageCalls.H_mean AverageCalls.H_mean_plan AverageCalls.holds
#audit RateCalls.H_way RateCalls.H_decoder RateCalls.H_ways RateCalls.H_ways_lines RateCalls.agrees_right RateCalls.holds
#audit LerProof.sameLaw_scaled Noise.Asked.sameAs_every
#audit Digits.digit Digits.curve Digits.curve_lower Digits.curve_upper Digits.weight_curve Digits.polyOf_eval Digits.polyOf_under Digits.Under.mul
#audit measured_ops Rows.checking_meets good_words places_word seen_iff Noise.OneLayer.noise_right Noise.OneLayer.ends Noise.OneLayer.exists_smallest
#audit Layers.Far.turns_le Layers.Far.rings_least Layers.Far.loop Layers.Far.half_loop Layers.Far.half_le Layers.Far.loops_most Torus.far Torus.lost_every Torus.lost_smallest
#audit Torus.rows_code Torus.program_meets Torus.layers Torus.every_decoder Torus.smallest_set Torus.goes_to_zero Torus.to_zero Torus.F_is Torus.lower_lines Torus.upper_lines Torus.toric_every Torus.toric_smallest
#audit Noise.Characters.prob_zero Noise.Characters.prob_tallied H_values H_words H_sum_words H_minus_kept Found.tells Experiment.holds_exactly KeptExactly.kept_exactly KeptExactly.not_two KeptExactly.not_there
#audit Distillation.Protocol.error_eq Distillation.zErrors_like Distillation.pauliErrors_like Distillation.one_error Distillation.not_prepares
#audit H_class_smallest H_decoder_smallest H_sum_answers_every H_sum_answers_some H_weaken_answers_every H_weaken_answers_some Experiment.holds_color_lines
#audit H_sum_zeros Experiment.holds_share KeptShare.holds
#audit Noise.Spectrum.mean_none Noise.Spectrum.total_exact Noise.Spectrum.Holds.all Noise.Spectrum.zeros_ends Noise.Spectrum.Example.sum Noise.Spectrum.Example.not_larger Noise.Spectrum.Example.not_two Noise.Spectrum.Example.not_dealt
#audit Digits.digit Digits.curve Digits.curve_lower Digits.curve_upper Digits.weight_curve Digits.polyOf_eval Digits.polyOf_under Digits.Under.mul
#audit Noise.Curves.Curve.lower Noise.Curves.Curve.upper Noise.Curves.Curve.of_places Noise.Curves.Curve.of_errors Noise.Curves.Curve.of_poly Noise.Curves.likely_eq Noise.Curves.likely_series Noise.Curves.counts_le Noise.Curves.counts_of_mod Noise.Curves.Example.curve
#audit Few.lightest_sound Few.judge_sound Few.odds_fair Few.pairs_sound Few.few_sound
#audit Noise.Shares.curve Noise.Shares.least Noise.Shares.dense Noise.Model.told_at Few.only Few.priced Few.judges_sound Few.two_errors
#audit Digits.means_seen Digits.means_perm Digits.means_groups Digits.weightOf_rows Digits.lanesOf_sound Digits.pick_sound
#audit Digits.sure Digits.sums_sound Weighs.ranged_right Digits.seen_curve Digits.curves_sound
#audit Digits.lowEnds_right Digits.highEnds_right Priced.counted H_range_class H_range_own H_range_every H_range_some H_range_weaken_every H_range_weaken_some
#audit Digits.seriesOf_right Digits.chance_curve Priced.counted_kinds Experiment.HoldsForRange.point_kinds
#audit Experiment.holds_range Experiment.HoldsForRange.at Experiment.HoldsForRange.point perRound_between perRound_one
#audit Noise.Spectrum.shareP_right Noise.Spectrum.likely_steps Noise.Spectrum.Has.all Noise.Spectrum.zeros_at Noise.Spectrum.zeros_numbers Noise.Spectrum.zeros_series Noise.Spectrum.zeros_ends_for Noise.Spectrum.Example.curve Noise.Spectrum.Example.not_two_there Noise.Spectrum.Example.not_less
#audit Experiment.told_errors H_digits H_top H_curve Experiment.holds_curve Experiment.holds_at Experiment.holds_point KeptCurve.holds KeptCurve.holds_0_05
#audit Noise.Spectrum.likely_cut Noise.Spectrum.counts_split Noise.Spectrum.counts_unique Noise.Spectrum.event_series Noise.Curves.Curve.part
#audit H_decided H_numbers H_most H_rates H_often_low H_often_high H_given_low H_given_high Experiment.holds_rates Experiment.holds_rate_at
#audit H_numbers_changed Noise.Spectrum.counts_changed LerProof.sameQuick_right
#audit Noise.Spectrum.picked_mean Noise.Spectrum.shareFrom_right Noise.Spectrum.picked_steps Noise.Spectrum.picked_run Noise.Spectrum.picked_numbers Noise.Spectrum.EventExample.numbers Noise.Spectrum.EventExample.not_others Noise.Spectrum.EventExample.not_all
#audit Digits.settled_right H_kept_range_known H_kept_range_class H_kept_range_own H_kept_numbers H_kept_top Curved.rates_right H_kept_often_low H_kept_often_high H_kept_given_low H_kept_given_high
#audit Found.likely_mono H_kept_range_weaken_low H_kept_range_weaken_high Experiment.holds_kept_range Experiment.HoldsForKeptRange.point
#audit Surface.tile_word Surface.words_code Surface.code_of_words
#audit Weighs.between Weighs.some_near Few.prices_sound Few.Settled.answers Experiment.HoldsForNear.at
#audit TwoErrors.Checked.ends H_class_curve H_pairs_every H_pairs_some H_weaken_curve_every H_weaken_curve_some Experiment.holds_ranged
#audit Noise.Below.expect Noise.Asked.shares Noise.Asked.circuit_expect Noise.Asked.bridge Noise.Follows.expect
#audit Noise.Laps.steps_right Noise.Laps.table Noise.Laps.noise Noise.Laps.knows Noise.Laps.asOps Noise.Same.checked Noise.Matches.expect
#audit Memory.steps_parts Memory.opsOf_steps Stored.course_eq Stored.given_eq Stored.asked_eq Stored.same_eq
#audit Noise.Laps.knows_from Noise.Laps.knows_two Stored.quiet_eq Stored.law LerProof.memory_curve_lightest LerProof.memory_curve_both Stored.holds_lightest
#audit LerProof.memory_meets_lightest Stored.found_parts Noise.Same.of_meets Stored.law_ordered Every.holds Noise.Laps.quick_all all_next Noise.Same.next
#audit Flips.memory_flips Noise.Matches.follows Every.edges_are Every.holds_weights Every.edges_odd Experiment.Like.of_time Experiment.Like.of_lists Noise.Same.of_packed Noise.Same.of_round Noise.Same.of_last Every.Counts.of Every.CountsNear.of
#audit Noise.Signs.Coefficients.of_counts Noise.Signs.Coefficients.ends Noise.Signs.Coefficients.minus Noise.Signs.Coefficients.neither Noise.Signs.Coefficients.of_rounds Noise.Signs.Example.numbers
#audit Noise.Asked.quickAs_right RateCalls.H_way_curve RateCalls.H_ways_curve RateCalls.Holds.points RateCalls.Holds.crossing
#audit Noise.RoundMeans.over_rounds Noise.RoundMeans.allZero_runs Noise.RoundMeans.P_table RepeatCalls.chance_rounds Runs.value_same
#audit RepeatCalls.H_words RepeatCalls.H_digits_run RepeatCalls.H_top_run RepeatCalls.H_curve_run RepeatCalls.H_large_run RepeatCalls.large_both RepeatCalls.H_least RepeatCalls.H_most RepeatCalls.Once.holds RepeatCalls.Once.says RepeatCalls.Once.limit
#audit Noise.Model.after_signed RepeatCalls.chance_block RepeatCalls.chance_parts RepeatCalls.chance_from RepeatCalls.mean_blocks Until.singles_right OnePlace.under likely_under H_run_large
#audit Runs.rate_at Runs.at_point RepeatCalls.point_right RepeatCalls.pointTop_right
#audit Weighs.sharp_once Weighs.fits_once LerProof.testBit_maskOf LerProof.maskOf_lt Noise.Spectrum.runW_eq Noise.Spectrum.LeadsB.of_wide Noise.Spectrum.Example.same
#audit FewTimes.two_right FewTimes.answers_right FewTimes.eventK_right H_few_known H_few_numbers H_few_often_low H_few_often_high H_few_given_low H_few_given_high
#audit FewTimes.entries_node FewTimes.answers_parts H_few_weaken_low H_few_weaken_high Weighs.ranged_once
#audit rounded_short Weighs.sharp_short LerProof.Circuit.near_table LerProof.Circuit.none_or_other_table LerProof.Circuit.every_regions LerProof.Circuit.regions_table
#audit AverageCalls.right_of keeps_each Noise.Spectrum.event_sum Noise.Spectrum.likely_event Noise.Signs.Coefficients.of_steps Noise.Spectrum.signs_joined
#audit Circuit.counted_plain Adaptive.way_right Adaptive.H_way Adaptive.H_ways Adaptive.holds Adaptive.Holds.part Adaptive.Holds.crossing
#audit Experiment.Holds.at Experiment.InRange.point Experiment.inRange_of oneRound_least Noise.Stretch.next H_flow_circuit Experiment.course_once Experiment.asked_once Experiment.same_once
end LogicalQ
