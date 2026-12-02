# Experiment plan

## Primary comparison

Use the same patient-disjoint splits, CNN architecture, batch size, stopping
protocol, weight decay convention, and initialization seed for:

1. mini-batch SGD;
2. SGD with momentum (`momentum=0.9`);
3. Adam.

The initial comparison uses an unweighted binary cross-entropy loss. Class
weighting is a separate extension so it does not confound the primary result.

## Required controls

- Split by patient ID before creating image rows.
- Select learning rates using validation data only.
- Repeat the final configuration across multiple seeds.
- Record epoch loss, optimizer steps, wall-clock time, and validation metrics.
- Select the classification threshold on validation data, then evaluate once on
  the held-out test set.

## Initial deliverables

- split summary and class counts;
- baseline training run;
- optimizer comparison table;
- loss/convergence and metric plots;
- limitations covering label noise, imbalance, and clinical generalizability.
