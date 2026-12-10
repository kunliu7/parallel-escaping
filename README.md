# Parallel escape of cultivated magic states into quantum LDPC codes

Circuits, simulation code and numerical data accompanying the manuscript by Kun Liu, Shifan Xu and Yongshan Ding. The [December 10 artifact snapshot](https://github.com/kunliu7/parallel-escaping/tree/artifacts-2026-12-10) matches the current manuscript. The [December 6 snapshot](https://github.com/kunliu7/parallel-escaping/tree/paper-v1) reproduces the earlier manuscript, including its full-hard Half-Gross endpoint.

## Reproduce the paper

The analysis was tested with Python 3.12. Receiver sampling also requires a C++20 compiler with 128-bit integer support (Clang or GCC). Run the commands from the repository root.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce/paper.py --output build/paper
python verification/circuits.py
python verification/calibration.py
python verification/appendices.py
```

The paper script rebuilds the three numerical figures, Tables III–IV, both eight-state benchmarks and the source-precheck comparisons from the archived cohorts. The verification scripts check the signed transfers, fault-distance certificates, BB stabilizer overlaps and frozen release policies. To export the regenerated low-order recovery tables for the precheck comparisons, run `python verification/appendices.py --recovery-output build/precheck-recovery`. Verify the deposited files with `shasum -a 256 -c MANIFEST.sha256`.

Build the two circuit drawings with a TeX installation containing TikZ, standalone and Source Sans Pro.

```sh
mkdir -p build/drawings
pdflatex -halt-on-error -output-directory=build/drawings figures/figure1_protocol.tex
pdflatex -halt-on-error -output-directory=build/drawings figures/figureA1_hcnot_circuit.tex
```

| Paper result | Deposited material |
| --- | --- |
| Fig. 1 and Table I, BB constructions | [Protocol drawing](figures/figure1_protocol.pdf), [TikZ](figures/figure1_protocol.tex), [host parameters](data/tables/table_I.csv), [five fixed BB receivers and synchronous factory circuits](circuits/bb) |
| Fig. 2 and Table III, open-boundary yield, quality and cost | [Figure 2](figures/figure2_tradeoff.pdf), [93 operating points](figures/figure2_points.csv), [58 Half-Gross word ranks](figures/halfgross_word_ranking.csv), [Table III](data/tables/table_III.csv) |
| Fig. 3 and Appendix A, hCNOT stage layout and source prechecks | [Circuit drawing](figures/figureA1_hcnot_circuit.pdf), [TikZ](figures/figureA1_hcnot_circuit.tex), [precheck circuits and cohorts](data/prechecks), [comparison](data/tables/prechecks.csv) |
| Fig. 4, Table II and Appendix B, information available at release | [Physical-record controllers](src/pesc), [paired Half-Gross comparison](data/half_gross/boundary_comparison), [figure](figures/figureB1_boundary.pdf), [points](figures/figureB1_points.csv) |
| Appendix C, eight-state BB56 hCNOT | [Physical circuit and distance certificate](circuits/bb56_hcnot), [12 receiver cohorts](data/bb56_hcnot/cohorts), [benchmark with intervals](data/tables/bb56_hcnot.csv) |
| Fig. 5 and Appendix D, twelve-state Gross hCNOT | [Circuit and release table](circuits/gross12), [Table IV](data/tables/table_IV.csv), [noise-sweep figure](figures/figureD1_gross12.pdf), [points](figures/figureD1_points.csv) |
| Appendix D, eight-state in-place Gross | [Bare receiver, helper sets and distance-one witness](circuits/gross8/bare), [protected circuit and frame](circuits/gross8), [16 receiver cohorts](data/gross8/cohorts), [estimated operating point](data/tables/gross8.csv) |

## Read the circuits and estimates

* **BB in-place switches.** The five directories use the frozen gate orders for the 42-, 56-, 70-, 98- and 66-qubit hosts. The 66-qubit case switches through the 42-qubit intermediate code. Each directory contains the physical factory, receiver, Choi preparation, row operators, fault instrument and hard recovery. The soft policies are fixed lookup tables on physical parities. The ordinary and noiseless-transfer control arms share the same source cohort. The source calibration fixes the post-idle zero-syndrome reference to 8.982790954 × 10⁻⁷.
* **Half-Gross hCNOT.** Four sources occupy logical addresses 0–3. The [receiver](circuits/half_gross) includes the gate layers, physical checks and terminal scoring observables. The paper hard rule requires the zero post-hCNOT host Z word and the source, interface and host X vetoes to pass. The zero word is first in the frozen ranking. The next 57 words are ordered by calibrated risk. Figure 2 displays 8 of the 58 nested thresholds. The BB panels display points with mean marginal infidelity at most 10 ppm. Cohorts 0–7 set the risk ranking and matched boundary rules. Cohorts 8–15 and 17–24 supply the held-out estimates. Circuit timing and source checkpoints give 3,468.52 expected active qubit-ticks per synchronous start.
* **Gross hCNOT.** All twelve addresses are used. The tagged receiver and its original physical record are supplied together. The fixed rule accepts 145 words. Fifteen independent cohorts are evaluated at each of four physical noise rates. The 511-location source uses early contact, compared with 518 locations for Half-Gross. The source integration includes fault orders 0–10 and the loss intervals account for the omitted tail.
* **Eight-state in-place Gross.** Both circuits place eight Steane blocks on 56 data qubits of the 144-qubit host. The bare switch prepares the 88 remaining data qubits as 44 plus and 44 zero helpers. A single wrong preparation at site 11 evades detection and produces logical Z on lanes 1 and 6. The two recorded placements share 25 of the 56 source data-qubit indices. The protected circuit prepares 40 plus and 48 zero helpers, verifies each source locally and performs two rounds of Gross check measurements. Its hard-release estimate at physical noise 0.001 is **5.53 ppm** mean accepted marginal infidelity (95% interval 5.33–5.74 ppm), with conditional acceptance 0.0408% and end-to-end acceptance 3.28 × 10⁻⁵. The verification script checks both partitions directly against the gates.

* **BB56 hCNOT.** Eight Steane sources teleport into a prepared BB56 host via 392 CNOTs in seven layers. The matched in-place hard and hCNOT hard estimates are 0.897 and 1.166 ppm mean marginal infidelity, 3.116% and 1.106% end-to-end acceptance, and 13,584 and 41,015 active qubit-ticks per delivered state, respectively. The estimate combines the same 12 Clifft source cohorts with $2^{26}$ receiver proposals per cohort. The [independent whole-factory yield check](data/bb56_hcnot/direct_yield.json) accepted 11,527 of 1,048,576 starts.
* **Source prechecks.** Appendix A compares the two verified Steane prechecks with their omission on Half-Gross4 and Gross12. All four configurations of each host have ideal-cultivation escape distance 3 under the full-record hard rule. On Half-Gross, removing both raises the total marginal infidelity from 1.922 to 3.209 ppm over 24 cohorts (paired increase 1.287 ppm, 95% interval 1.214–1.359 ppm). Table III uses the word-0 rule and 16 evaluation cohorts, giving 2.003 ppm. On Gross12, the deposited comparison reports excess marginal infidelity above each configuration’s matched clean-receiver baseline. Both checks give 0.482 ppm excess (15 cohorts), and their omission gives 1.384 ppm excess (8-cohort pilot). [Cohort estimates](data/tables/prechecks.csv) · [Paired Half-Gross contrasts](data/prechecks/half_gross/paired.json)

**C** means every source in the batch was heralded. **A** means the batch was delivered. Open release reads only physical measurement records. Ideal terminal syndromes determine diagnostic recovery, and ideal logical observables score the accepted states. The closed Half-Gross comparison explicitly uses terminal information. Table III gives dimensionless infidelities, pointwise 95% intervals and active qubit-ticks per delivered state. The Table IV CSV stores `mean_T_ppm` and `joint_ppm` in ppm. Multiply by 10⁻⁶ for the dimensionless manuscript values. Figure 5(a) plots the conditional discard 1 − P(A | C), and the table also gives end-to-end acceptance P(A). The cost model uses native scheduled gates, immediate feedback and synchronous starts.

## Run new samples

```sh
# Direct physical source and whole-factory checks with actual T gates
python reproduce/source_cohort.py gross12 --cohort 0 --max-shots 128 --output build/source.json
python reproduce/direct.py half_gross --shots 8192

# Small receiver sample and full published cohort
python reproduce/simulate.py bb56 --cohort 0 --shots 4096 --output build/bb-small.txt
python reproduce/simulate.py half-soft --cohort 0 --output build/half-soft-00.txt
cmp build/half-soft-00.txt data/half_gross/p1000/00.out
```

To rebuild a synchronous hCNOT factory from its receiver and the original source, run `python reproduce/hcnot_factory.py gross12 --output build/gross12.stim`. The BB equivalent is `python reproduce/bb_factory.py poly4302_1_5602341720576143 --output build/bb56.stim`. Each command also writes the measurement-record map.

The receiver entry point accepts `bb42`, `bb56`, `bb70`, `bb98`, `bb66`, `bb56-hcnot`, `half-soft`, `half-hard`, `half-full-hard`, `half-boundary`, `gross12` and `gross8`. Omitting `--shots` and `--seed` selects the production cohort size and stream. Gross12 also takes `--rate-ppm 100|200|500|1000`. Source and receiver commands run one cohort at a time. Different standard libraries and floating-point reductions can affect bitwise comparisons.

The following commands reproduce the revised hard endpoint and the new BB56 comparison.

```sh
python reproduce/direct.py half_gross --hard --shots 8192
python reproduce/simulate.py half-hard --cohort 0 --output build/half-hard-00.out
python reproduce/bb56_hcnot_factory.py --output build/bb56-hcnot
python reproduce/simulate.py bb56-hcnot --cohort 0 --output build/bb56-hcnot-0.txt
cmp build/bb56-hcnot-0.txt data/bb56_hcnot/cohorts/0.txt
python reproduce/direct.py bb56-hcnot --shots 1048576 --seed 7120800
```

`half-hard` returns the header and word-0 row (lines 1 and 3 of the matching `data/half_gross/p1000` cohort). For the earlier full-record veto use `half-full-hard` in the receiver sampler or `--full-hard` in the direct sampler. The BB56 hCNOT builder reconstructs both the ideal receiver and the noisy synchronous factory with its absolute measurement-record frame from the frozen cross-block layers, the native BB56 check schedule and the physical cultivation source.

Clifft runs the non-Clifford source and direct whole-factory checks. Stim evaluates the Clifford receiver circuits. The direct entry point reports batch yield. The precision infidelity estimates combine the source-state histograms with the receiver response. For BB and Gross, the direct Clifft assay serializes independent source work to reduce simulator width. The physical gate schedules and timing files define the costs. The full-order receiver sampler and source composition live in [src/pesc](src/pesc).

## Data formats

* `data/bb` holds 12 matched cohorts per host. The receiver matrices store weighted release mass, joint loss, raw marginal loss and one loss per logical lane. Rows 0 and 7 are the hard noisy and control arms. Rows 16–21 and 22–27 carry the six disjoint additions to those arms. The two-axis Clifft source histograms resolve 64 Steane syndromes and two logical outcomes.
* `data/half_gross` and `data/gross12` hold stratified source histograms and receiver sufficient statistics. A receiver text file starts with proposal count, single-source herald probability, clear-sector reference loss, two sampler factors, and fallback count. Subsequent rows contain weighted accepted mass, joint loss and lane-wise excess losses. The analysis applies the stored prefactor and multiplies by the probability that all sources herald.
* `data/gross8` holds the source histograms, verifier maps and one sparse receiver response per cohort. Each numeric NPZ has a key array and 33 response columns for the release mass and four Pauli alternatives on each of eight lanes. The estimator contracts these responses with the source laws, then combines the sixteen cohorts for the point and interval.

* `data/bb56_hcnot` includes the sampling plan and the two receiver-response rows per cohort (noisy and noiseless transfer). Each row contains accepted mass, joint loss, uncalibrated mean loss and the eight calibrated lane losses. The estimator applies the eight-source herald probability and uses a delete-one-cohort interval.
* In `data/prechecks`, each host has four configurations. The two Boolean switches refer to the verified source X and Z checks. Each directory includes a signed Clifford receiver, its record map, the low-order distance certificate and reference statistics. The Half-Gross both-checks control reads the existing `data/half_gross/first_z_zero` samples. The remaining Half-Gross cohorts use the last output row and its source-normalization header. Gross12 JSON cohorts carry the accepted mass, clean baseline and twelve per-lane excess losses. Run `python reproduce/prechecks.py --output build/prechecks.csv` for the complete comparison.

## License

The [MIT License](LICENSE) covers original PESC software and its accompanying software documentation, including the versions distributed at the manuscript tag [paper-v1](https://github.com/kunliu7/parallel-escaping/tree/paper-v1).

The cultivation circuit distributed with Clifft and the portions embedded in the factory and assay circuits carry the Apache License 2.0. See [third-party sources and notices](THIRD_PARTY.md).
