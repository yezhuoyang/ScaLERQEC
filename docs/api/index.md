# API reference

These names come with `import scalerqec`. The modules below have everything else.

## Logical error rates

```{eval-rst}
.. autosummary::

   scalerqec.auto.logical_error_rate
   scalerqec.auto.Answer
   scalerqec.claims.theorem
   scalerqec.claims.Test
   scalerqec.certify.rates.error_rate
   scalerqec.curves.sweep
   scalerqec.thresholds.threshold
   scalerqec.rare.cross_check
```

## Why it fails

```{eval-rst}
.. autosummary::

   scalerqec.diagnosis.diagnose
   scalerqec.comparison.compare
   scalerqec.equivalence.protects
   scalerqec.equivalence.same_experiment
```

## Codes, noise and circuits

```{eval-rst}
.. autosummary::

   scalerqec.codes
   scalerqec.QEC.noisemodel
   scalerqec.logical.Program
   scalerqec.feedback.program.dynamic
   scalerqec.feedback.program.Machine
   scalerqec.factories.distill
   scalerqec.schemes
   scalerqec.postselection
```

## Samples and decoders

```{eval-rst}
.. autosummary::

   scalerqec.sampling.CompiledDetectorSampler
   scalerqec.sampling.FaultModel
   scalerqec.bp_osd.BpOsd
   scalerqec.decoding
   scalerqec.decoders

   scalerqec.decoder_language
   scalerqec.decoder_python
```

## All modules

```{toctree}
:maxdepth: 3

scalerqec
```
