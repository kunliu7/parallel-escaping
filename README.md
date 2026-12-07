# Parallel escape of cultivated magic states into quantum LDPC codes

Circuits, simulation code and numerical data accompanying the manuscript by Kun Liu, Shifan Xu and Yongshan Ding. The `paper-v1` tag identifies the circuits and datasets used for the paper.

## Reproduce the paper

The analysis was tested with Python 3.12. Receiver sampling also requires a C++20 compiler with 128-bit integer support (Clang or GCC). Run the commands from the repository root.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce/paper.py --output build/paper
python verification/circuits.py
python verification/calibration.py
```

The first command after installation regenerates the three numerical figures, the plot data, the 58-word calibration ranking and the numerical results for Tables III–IV and the eight-state Gross benchmark. It compares cohort estimates and intervals with the frozen reference data. The two verification programs check the circuit transfers, low-order fault recovery and the five BB release policies. To build the four-panel protocol drawing, run `latexmk -pdf -outdir=build/figure1 figures/figure1_protocol.tex` with a TeX installation including TikZ and standalone. Verify the deposited files with `shasum -a 256 -c MANIFEST.sha256`.

| Paper result | Deposited material |
| --- | --- |
| Fig. 1 and Table I, BB constructions | [Protocol drawing](figures/figure1_protocol.pdf), [TikZ](figures/figure1_protocol.tex), [host parameters](data/tables/table_I.csv), [five fixed BB receivers and synchronous factory circuits](circuits/bb) |
| Fig. 2 and Table III, open-boundary yield, quality and cost | [Figure 2](figures/figure2_tradeoff.pdf), [93 operating points](figures/figure2_points.csv), [58 Half-Gross word ranks](figures/halfgross_word_ranking.csv), [Table III](data/tables/table_III.csv) |
| Table II and Appendix B, information available at release | [Physical-record controllers](src/pesc), [paired Half-Gross comparison](data/half_gross/boundary_comparison), [figure](figures/figureB1_boundary.pdf), [points](figures/figureB1_points.csv) |
| Appendix D, twelve-state Gross hCNOT | [Circuit and release table](circuits/gross12), [Table IV](data/tables/table_IV.csv), [noise-sweep figure](figures/figureD1_gross12.pdf), [points](figures/figureD1_points.csv) |
| Appendix D, eight-state in-place Gross | [Bare receiver, helper sets and distance-one witness](circuits/gross8/bare), [protected circuit and frame](circuits/gross8), [16 receiver cohorts](data/gross8/cohorts), [estimated operating point](data/tables/gross8.csv) |

## Read the circuits and estimates

* **BB in-place switches.** The five directories use the frozen gate orders for the 42-, 56-, 70-, 98- and 66-qubit hosts. The 66-qubit case switches through the 42-qubit intermediate code. Each directory contains the physical factory, receiver, Choi preparation, row operators, fault instrument and hard recovery. The soft policies are fixed lookup tables on physical parities. The ordinary and noiseless-transfer control arms share the same source cohort. The source calibration fixes the post-idle zero-syndrome reference to 8.982790954 × 10⁻⁷.
* **Half-Gross hCNOT.** Four sources occupy logical addresses 0–3. The [receiver](circuits/half_gross) includes the gate layers, physical checks and terminal scoring observables. The frozen soft rule admits 58 certified words. Cohorts 0–7 set the risk ranking and matched boundary rules. Cohorts 8–15 and 17–24 supply the held-out estimates. Circuit timing and source checkpoints give 3,468.52 expected active qubit-ticks per synchronous start.
* **Gross hCNOT.** All twelve addresses are used. The tagged receiver and its original physical record are supplied together. The fixed rule accepts 145 words. Fifteen independent cohorts are evaluated at each of four physical noise rates. The 511-location source uses early contact, compared with 518 locations for Half-Gross. The source integration includes fault orders 0–10 and the loss intervals account for the omitted tail.
* **Eight-state in-place Gross.** Both circuits place eight Steane blocks on 56 data qubits of the 144-qubit host. The bare switch prepares the 88 remaining data qubits as 44 plus and 44 zero helpers. A single wrong preparation at site 11 evades detection and produces logical Z on lanes 1 and 6. The two recorded placements share 25 of the 56 source data-qubit indices. The protected circuit prepares 40 plus and 48 zero helpers, verifies each source locally and performs two rounds of Gross check measurements. Its hard-release estimate at physical noise 0.001 is **5.53 ppm** mean accepted marginal infidelity (95% interval 5.33–5.74 ppm), with conditional acceptance 0.0408% and end-to-end acceptance 3.28 × 10⁻⁵. The verification script checks both partitions directly against the gates.

**C** means every source in the batch was heralded. **A** means the batch was delivered. Open release reads only physical measurement records. Ideal terminal syndromes determine diagnostic recovery, and ideal logical observables score the accepted states. The closed Half-Gross comparison explicitly uses terminal information. Table III gives dimensionless infidelities, pointwise 95% intervals and active qubit-ticks per delivered state. Table IV labels infidelities in ppm. The cost model uses native scheduled gates, immediate feedback and synchronous starts.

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

The receiver entry point accepts `bb42`, `bb56`, `bb70`, `bb98`, `bb66`, `half-soft`, `half-hard`, `half-boundary`, `gross12` and `gross8`. Omitting `--shots` and `--seed` selects the production cohort size and stream. Gross12 also takes `--rate-ppm 100|200|500|1000`. Source and receiver commands run one cohort at a time. Different standard libraries and floating-point reductions can affect bitwise comparisons.

Clifft runs the non-Clifford source and direct whole-factory checks. Stim evaluates the Clifford receiver circuits. The direct entry point reports batch yield. The precision infidelity estimates combine the source-state histograms with the receiver response. For BB and Gross, the direct Clifft assay serializes independent source work to reduce simulator width. The physical gate schedules and timing files define the costs. The full-order receiver sampler and source composition live in [src/pesc](src/pesc).

## Data formats

* `data/bb` holds 12 matched cohorts per host. The receiver matrices store weighted release mass, joint loss, raw marginal loss and one loss per logical lane. Rows 0 and 7 are the hard noisy and control arms. Rows 16–21 and 22–27 carry the six disjoint additions to those arms. The two-axis Clifft source histograms resolve 64 Steane syndromes and two logical outcomes.
* `data/half_gross` and `data/gross12` hold stratified source histograms and receiver sufficient statistics. A receiver text file starts with proposal count, single-source herald probability, clear-sector reference loss, two sampler factors, and fallback count. Subsequent rows contain weighted accepted mass, joint loss and lane-wise excess losses. The analysis applies the stored prefactor and multiplies by the probability that all sources herald.
* `data/gross8` holds the source histograms, verifier maps and one sparse receiver response per cohort. Each numeric NPZ has a key array and 33 response columns for the release mass and four Pauli alternatives on each of eight lanes. The estimator contracts these responses with the source laws, then combines the sixteen cohorts for the point and interval.

## License

The [MIT License](LICENSE) covers original PESC software and its accompanying software documentation, including the versions distributed at the manuscript tag [paper-v1](https://github.com/kunliu7/parallel-escaping/tree/paper-v1).

The cultivation circuit distributed with Clifft and the portions embedded in the factory and assay circuits carry the Apache License 2.0. See [third-party sources and notices](THIRD_PARTY.md).
