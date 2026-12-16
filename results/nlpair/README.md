# Matched Newton recordings and verification

[Report](../../docs/nonlinearity.md) · [Protocol and addendum](../../docs/nonlinearity-protocol.md) · [Analysis code](../../research/nlpair/) · [Source and release checksums](provenance.json)

The experiment used 24 fresh backgrounds. Each background shared one 12-press schedule across 16 distinct material fields and one repeated field. The archive contains all 4,896 measured contacts. Each record stores the camera displacement over the hold window and four samples of the probe and force. Complete mesh trajectories were not recorded for this experiment.

## Reproduce the analysis on CPU

Run from the repository root with NumPy and SciPy installed. Use the default Python interpreter settings so assertions remain enabled. The first command loads archived readouts and checks the model, all paired statistics and the repeat analysis. The second also regenerates every readout from the raw files and compares the results with an independent calculation. Both commands leave the archive unchanged.

```sh
python -m research.nlpair
python -m research.nlpair --pixels
python -m unittest discover -s research/checks -t . -p "test_nlpair*.py"
```

On machines with many cores it helps to set `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to a small number such as 3 before starting Python. To regenerate the figure, install Matplotlib and run `python -m research.nlpair.plot matched.png` with a new output filename.

To collect **new** data, follow the [Newton installation guide](../../docs/newton-install.md). The optional command below simulates 204 contacts on the first background. Select another group from 0 to 23 for each additional panel. This adapter uses the public Newton backend with hard resets, the same recorded material fields, nominal actions and camera. No posterior updates or policy changes are involved. Repeated physical simulations may yield different readings even for identical inputs. The CPU verification commands always read the distributed recordings.

```sh
python -m newton_lab.matched --group 0 --out runs/matched
```

## Reading the data

The first axis of each [raw group](raw/) indexes 17 material slots. The second indexes the 12 contacts in chronological order. Slots 7 and 16 are the same physical material in separate executions.

| Slots | Material |
| --- | --- |
| 0 | Smooth background alone |
| 1–5 | A at 2×, A at 6×, A at 18×, B at 6×, both at 6×. Top depth 0 mm. |
| 6–10 | Same order, top depth 10 mm |
| 11–15 | Same order, top depth 20 mm |
| 16 | Repeat of slot 7, A at 6× and 10 mm |

For each contact, `displacement` is the two-coordinate mean shift in pixels at 720 surface markers in two views. `visible` stores validity for each marker and view. Use only mutually valid nominal tracks for comparisons. `force_n` and `probe_m` hold four three-component readings each. `time_s` gives the corresponding physical timestamps. The remaining fields identify the material and action, loading geometry and settled state. All NPZ files can be read with `allow_pickle=False`.

| File | Contents |
| --- | --- |
| [Design](design.json) and [study](study.json) | Background IDs, volume, direction, historical exclusion counts, material fingerprints, random streams and condition names |
| [Contact table](contacts.csv) | One row per execution. The settled contact distance is relative to the undeformed material mask. |
| [Readouts](signals.npz) | Fields `x` of shape (24, 17, 216) in log(E / 10,000 Pa), schedules `actions` of shape (24, 12), common-mask and individual coefficients `coeff` and `own`, camera covariances `R`, full-pixel inner products `gram`, mask retention `keep` and numerical audit discrepancies |
| [Effects](effects.csv) and [statistics](result.json) | 954 statistics after six contacts and 984 after twelve, with confidence intervals. `AB10` in the spatial section compares A against B at a 10 mm top depth. Saturated two-choice accuracies assume fixed templates and camera noise. |
| [Per-background vectors](vectors.npz) | Keys join the contact count, section, comparison and metric with underscores. Each vector contains 24 paired values. |
| [Repeat analysis](repeat_check.json) and [replicate checks](identical_fields.json) | Exploratory repeat analysis, including signed excess energies. It does not change registered decisions. |
| [Numerical audit](audit.json) and [runtime](runtime.json) | Direct-solve checks, elapsed and cumulative compute seconds, and counts. Worker identifiers are omitted. |

The source digests identify the original sealed records before line-ending normalisation, translation or repacking. The published checksums apply to the files in this directory. The raw groups preserve all original array values and types. Each source contact was checked against its acquisition receipt before repacking. The release excludes job manifests, machine names and private workspace paths.
