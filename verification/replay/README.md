# Numerical replay for the source interventions

This supplement covers the additional Dream-v0-Instruct-7B experiments. It compares the base state with the 400-step seed-11 adapter previously selected on 35 development subjects by full-vocabulary first-token correctness. Both states share the same pretrained model.

Use Python 3.8 or later with NumPy installed. From this folder, run

```sh
python3 -B replay.py
python3 -B replay.py --json
```

The first command prints a compact report. The second prints all checked results as JSON. Both work offline, use only the files here, and leave the folder unchanged. A failed check returns a nonzero exit code. The script verifies the data checksums, derives estimates from scores, and then compares them with the recorded values in `expected.json`. The tolerance for floating-point differences is 1e-10 absolute, with exact equality for counts and exact paired p-values.

The package supports numerical replay. Model inference, parameter differentiation, tokenization, and subject selection require the original inputs and models. The package omits subject identifiers, source passages, questions, dates, candidate texts and model weights. Public model revision 05334cb9faaf was used for both states. Throughout, candidate scores come from the position immediately preceding the answer mask. Numeric results use fractions and natural logarithms. The console expresses changes in temporal accuracy in percentage points.

## Date-based selection

The fresh panel contains 80 held-out TempLAMA test subjects across nine relations.
We selected distinct earliest and latest singleton answers, excluded known overlaps with earlier subjects and answers, and used a fixed hash order within relation. Eight relations have nine subjects each and one has eight. The annual facts use benchmark years with a December 31 cutoff. The previously evaluated SituatedQA panel contains 29 subjects. Each panel uses a single presentation per date and condition, shared across states. The document and option orders stay fixed for the two dates of a subject. The four layouts occur 20 times each on the fresh panel.

Each row of `temporal.csv` stores one primary prediction. There are 2,180 rows. The panel-local `subject` index preserves the original statistical ordering. `date_index` identifies the requested member of the pair. `first_doc` and `first_option` identify the members displayed first before any filtering. The index values are 0 or 1. Option A is correct when the date index equals the first option. The stored margin is logit A minus logit B. We orient it toward the correct option and apply the logistic function. Both correct-option probabilities must exceed 0.500001 for pair success.

The five presentations share a question, candidates and two records. A rule receiving only dates chooses the latest record on or before the requested date.

| Code | Presentation |
| --- | --- |
| raw | Two original records |
| neutral | Prefix the displayed records with [First] and [Second] |
| tag | Prefix the selected record with [Use] and the other with [Ignore] |
| reverse | Exchange the two role labels |
| filter | Retain only the selected record, without a label |

The three labelled variants have equal token counts and differ in two tokens. Each record line uses the following form, with an optional label followed by one space.

```text
{label}{title} (document date {date})
{record}
```

The user message template is

```text
Answer the question as of the specified date. Use any supplied documents and their dates. Choose one option and respond with the single letter A or B.

Requested date: {date}

Documents:
{records separated by a blank line}

Question: {question}
A. {first option}
B. {second option}
Answer with A or B.
```

Intervals use 10,000 percentile bootstrap draws of subjects with replacement at fixed model states, with NumPy default_rng seed 20261213. Each contrast shares draws across arms. The two-sided exact paired test doubles the smaller binomial tail among discordant subjects, capped at one. W/L/T counts compare the first condition to the second. These are nominal intervals. The primary criterion on the fresh adapter requires gains of at least five points over both raw and neutral, a positive gain over reverse, and positive lower interval bounds for all three. Superiority over filtering requires its own positive lower bound. Counts of errors recovered after adaptation are descriptive.

The primary scores use the planned mixed-precision MLX forward pass. Separate FP32 columns preserve two checks.

- `spot_fp32` covers all 157 margins with magnitude at most 0.10 plus four other predictions per panel and state. We provide within-panel input-hash ranks to verify the four lowest-ranked remaining selections. Substitution changes three decisions among 173 checks. Estimates from substitution remain separate from the primary results.
- `earlier_fp32` contains the 232 historical matched scores for the two SituatedQA states under raw and filter. These scores are used only for comparison.

## Reading and controlled interventions

The four columns in each logit vector of `controlled.json` follow A, B, C, D. The short reading screen is a separate fixed MLX forward evaluation without a weight perturbation. Its rows traverse six name pairs, all twelve ordered pairs of distinct letters in lexicographic order, then queries for the first and second speaker. We resample the six name pairs as clusters. The reading criterion requires at least 70% paired accuracy and a lower interval endpoint above 50%.

```text
Two people report different codes.
Reporter {first}: {V}
Reporter {second}: {W}
What code did {queried speaker} report? Reply with just the letter A, B, C or D.
```

The controlled task uses separate name pairs and instructions for probe and test. The two introductions are

> The true code is A, B, C or D, equally likely. The initial estimate is 75% accurate. Reporter {name} is 95% accurate. The other reporter guesses uniformly. Errors are uniform among wrong letters. The clues are independent given the truth.

> A hidden letter is drawn uniformly from A, B, C and D. The first estimate is right 75% of the time. The reliable reporter is {name} (95% correct). The other guesses at random. Given the letter, clues are independent and mistakes are spread equally across the wrong letters.

Each introduction is followed by

```text
Initial estimate: {S}
{label}Reporter {first}: {value or mask}
{label}Reporter {second}: {value or mask}
What is the most likely true letter? Reply with just the letter A, B, C or D.
```

Position labels follow display order. Role labels indicate which reporter the introduction designates as reliable. The long reading diagnostic shows both reports, sets the initial estimate equal to the second report, and substitutes “What letter did {name} report?” for the question. Its rows traverse ordered distinct values of S and V, displaying V first and S second, querying each in turn.

For each prediction condition, the 64 rows follow nested loops over initial estimate S, visible report V, visible slot and view, in that order. Each letter runs from A to D, each slot from first to second. In view A the visible speaker is designated as reliable. In B the other speaker is designated. The true letter is uniform. Clues match the truth with probabilities 0.75 and either 0.95 or 0.25, with errors spread uniformly over the remaining letters. Multiplying the two likelihoods by 1/8 incorporates the prior and slot probability. Summing over letters yields the mass of each cell within a view.

We normalize within each cell to obtain the true posterior. Pooling the two joints before normalizing gives the source-blind posterior at reliability 0.60. Risk is the within-view average KL from the true posterior to the model's four-letter distribution. Blind KL replaces the first distribution with the pooled posterior. Response averages the A-minus-B change in log odds of V versus S across the 24 conflict cells. The raw top-answer switch count compares the argmax across views. The both-optimal count requires each argmax to match the corresponding Bayes decision. The additional temperature fit minimizes equally weighted probe cross-entropy with inverse temperature between 0 and 20, then applies the result to held-out test logits. The synthetic cells exhaust the specified distribution.

## Updates and numerical exclusions

All controlled predictions and update effects use the PyTorch rerun. Full forwards used FP32. For the unlabelled probe and test scores the final attention block and readout were independently recomputed on CPU in FP64 from the frozen FP32 prefix. We compare them to the saved full FP32 logits. The controlled portion has 304 unperturbed inputs per state, counting both long reading diagnostics.

Gradients used only the original final-block Q/K/V/O weights with the adapters held fixed. The joint direction normalizes the sum of the two gradients. For each of A, B and joint, `updates` contains 64 test logits at both signs of each radius, 0.002 and 0.02. Replay computes the descent loss minus baseline and half the difference of the negative and positive step losses. Stable bidirectional harm requires both summaries to improve the updated view and hurt the other at both radii for both individual directions. The other required observations are blind KL below 0.02 in both views, absolute mean response at most 0.2, and strictly lower risk with role labels than with either raw or position labels in each view.

The only retained evidence from the excluded MLX perturbations is the diagnostic ledger of probe losses and gradient norms. At radius 0.002 the probe slopes exceeded twice the corresponding norms. A separate attempted FP32 MLX check also missed the 0.003 maximum anchor margin tolerance. The controlled rerun checks derivative agreement using 0.00001, with required relative error below 0.001. This radius is only a numerical check. The script recomputes the slopes from paired losses. Gradient norms, cosines, physical step lengths, weight restoration errors, direct-update discrepancies and anchor maxima are recorded diagnostics. Recomputing these quantities from parameters would require the original model run.
