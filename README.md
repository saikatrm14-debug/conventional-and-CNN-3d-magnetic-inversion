# Comparative Assessment of Conventional and Deep Learning Approaches for 3D Magnetic Susceptibility Inversion

**Saikat Mahato, Kuldeep Sarkar, and Anand Singh**  
Department of Earth Sciences, Indian Institute of Technology Bombay, India

This repository accompanies a study comparing conventional and deep learning methods for three-dimensional magnetic susceptibility inversion. An Xception-based convolutional neural network (CNN) predicts a susceptibility volume from a surface total-field magnetic anomaly map. The conventional workflow estimates susceptibility by iteratively fitting the anomaly using limited-memory Broyden–Fletcher–Goldfarb–Shanno (L-BFGS) optimisation and regularisation.

The synthetic experiments use dyke and irregular-body (RW) models with known susceptibility distributions. In the examples reported in the manuscript, the CNN recovered the prescribed source geometry more closely, while L-BFGS fitted the magnetic anomalies more closely. The study also uses SmoothGrad to examine depth-dependent input attribution and Monte Carlo (MC) Dropout to quantify variability across stochastic predictions.

## Repository scope

This folder contains ten notebooks covering synthetic generation, CNN training, an RW inversion example, attribution, dropout diagnostics, sensitivity-matrix timing, and both CNN training stages for the Bharatpur-Dholpur field application. Running the reported configurations requires the corresponding data arrays, split indices, checkpoints, and settings. The Zenodo file manifest should identify those inputs and match them to each notebook.

## Notebook guide

| Notebook | Purpose | Main inputs and outputs |
| --- | --- | --- |
| [`dykegen-sep-oct.ipynb`](dykegen-sep-oct.ipynb) | Generate synthetic dyke geometries and total-field anomalies. | Generates susceptibility models, anomaly arrays, and a sensitivity matrix. The notebook contains configurations for single- and two-dyke cases. |
| [`rw-genn-r2.ipynb`](rw-genn-r2.ipynb) | Generate irregular susceptibility bodies by stochastic cellular growth and calculate their anomalies. | Generates RW susceptibility and anomaly arrays and a sensitivity matrix. The included configuration generates 24,000 models. |
| [`dyke-2stage-no-decomposer.ipynb`](dyke-2stage-no-decomposer.ipynb) | Train and evaluate the deterministic dyke CNN. | Reads `Dyke1_oct_single.npz` and `Dyke2_oct_double.npz`. The forward-response cells also require `Gv2.npz`. Writes checkpoints, training logs, and evaluation metrics. |
| [`rw-2stage-v2-48000.ipynb`](rw-2stage-v2-48000.ipynb) | Train and evaluate the deterministic RW CNN. | Reads `RW_oct2_par1.npz` and `RW_oct2_part2.npz`. Forward-response evaluation also requires `Gv2.npz`. Writes checkpoints, training logs, and evaluation metrics. |
| [`rw-oct-v2-inversion (1).ipynb`](rw-oct-v2-inversion%20%281%29.ipynb) | Compare conventional L-BFGS and CNN reconstructions for an RW example. | Uses an RW model, its magnetic anomaly, a sensitivity matrix, and a trained CNN checkpoint. Produces susceptibility reconstructions, predicted anomalies, and comparison metrics. |
| [`salinity-map-dyke (2).ipynb`](salinity-map-dyke%20%282%29.ipynb) | Examine internal feature maps and compute depth-dependent SmoothGrad attribution. | Uses synthetic dyke anomalies and the matching dyke CNN checkpoint. Produces activation maps, attribution maps, and plots. |
| [`rw-october-with-dropout (7).ipynb`](rw-october-with-dropout%20%287%29.ipynb) | Train a dropout-enabled RW CNN and evaluate stochastic predictions. | Reads `RW_oct2_part2.npz`; forward-response checks also require a sensitivity matrix. Produces mean susceptibility predictions, voxel-wise standard deviations, and diagnostics for reconstruction, threshold sensitivity, and empirical coverage. |
| [`forward-runtime-comparision.ipynb`](forward-runtime-comparision.ipynb) | Benchmark sensitivity-matrix construction. | Uses the notebook's mesh and device settings. Records timing results that depend on the hardware and software environment. |
| [`1stage-no-decomposer.ipynb`](1stage-no-decomposer.ipynb) | Train the Stage 1 field CNN on synthetic susceptibility and anomaly pairs using Huber loss, then run field inference. | Loads `Field_TLV1.npz` and `Field_TLV2.npz` and saves `field_S1_weights` model artifacts. Field inference and forward-response cells also use `field_anomaly.npz` and `G_field.npz`. |
| [`standalone-residual-adapter-transfer.ipynb`](standalone-residual-adapter-transfer.ipynb) | Adapt the Stage 1 network using field-informed synthetic examples and compare the resulting field predictions. | Loads `Field_TrS2V1.npz`, `Field_TrS2V2.npz`, a Stage 1 checkpoint, `field_anomaly.npz`, `G_field.npz`, and `Anomaly_MapV1.npz`. Writes field-model and anomaly comparisons, including `field_comparison.npz`. |

## Running the notebooks

1. **Prepare a Python environment.** Use Jupyter with NumPy, SciPy, pandas, Matplotlib, scikit-learn, scikit-image, and psutil as required by the selected notebook. TensorFlow/Keras is used for CNN training and inference. Selected forward and inversion cells use CuPy, and the RW inversion notebook also uses PyTorch. Match the CUDA-enabled packages to the installed NVIDIA driver and runtime. The manuscript's deterministic CNN training used two NVIDIA Tesla T4 GPUs. A pinned environment for the manuscript runs is pending.
2. **Set the input and output paths.** Open the notebook in Jupyter and replace the original Kaggle and local filesystem paths with paths to the required archives, checkpoints, and a writable output directory. For example, configure the two dyke archives before running the dyke training notebook. Use the sensitivity matrix built for the same mesh and observation grid when evaluating predicted anomalies.
3. **Run one workflow from a fresh kernel.** Start with the imports and configuration, then execute the cells for the selected experiment in order. Generate or obtain the synthetic arrays, train or load the corresponding checkpoint, and then run evaluation. Use the dropout-trained RW checkpoint for the MC Dropout analysis. If both RW training partitions are required, obtain the exact pair used in the reported run. The supplied generator exports `RW_oct_part2.npz`, while deterministic training expects `RW_oct2_par1.npz` and `RW_oct2_part2.npz`.
4. **Check array conventions before comparing results.** The synthetic CNN uses a `56 × 64` anomaly map and predicts a `56 × 64 × 15` susceptibility volume. Magnetic anomalies are reported in nT and susceptibility in SI units. Preserve the mesh coordinates, axis and depth ordering, and the forward matrix's voxel ordering when using archived arrays or checkpoints.

## Field CNN workflow

1. Run the Stage 1 notebook with the archived broad-domain synthetic inputs or load the Stage 1 checkpoint listed in the deposit manifest. Record the selected checkpoint and its training split.
2. Set the Stage 2 input paths and specify that checkpoint explicitly. The adaptation notebook searches for generic `field_weights` filenames, whereas the Stage 1 notebook saves models under the `field_S1_weights` prefix. The Stage 2 code includes a frozen-base residual-adapter run and an additional exit-flow fine-tuning branch. Record which branch and checkpoint produced each reported result.
3. Evaluate field predictions against the same observed anomaly grid. The adaptation notebook uses `field_anomaly.npz` as the CNN input, `G_field.npz` for forward modelling, and `Anomaly_MapV1.npz` as the comparison grid. Preserve gridding, coordinate system, mesh ordering, and inducing-field scaling when supplying these inputs.

## Manuscript reproduction status

| Result | What still needs to be supplied or verified |
| --- | --- |
| **Dyke model 9 and RW model 18 comparisons** | Include the exact dyke L-BFGS run and the figure and metric scripts for both examples. The included RW inversion notebook selects `model_idx = 21`; supply the configuration, input data, checkpoint, and reference outputs for model 18. |
| **Depth-dependent SmoothGrad figure** | Reconcile the double-dyke index in the figure and saved output (4118) with the values in the notebook source (9139 and 19139). Archive the exact selection and checkpoint used for the final panel. |
| **Training, MC Dropout, and runtime results** | Archive the final checkpoints, split indices, training logs, and output CSVs. Record the versions, hardware, and run configuration used for the timing results. |
| **Bharatpur-Dholpur field application** | Both CNN stages and field prediction are included. Verify the exact training inputs, Stage 1 and final adapted checkpoints, and saved metrics against the manuscript. The survey preprocessing and gridding workflow, both stages' synthetic model generators, and the exact field L-BFGS and SimPEG workflows are still needed to reproduce the full field comparison. |

## Data and software archive

For the Zenodo release, list the archive filenames, contents, SHA-256 checksums, and the corresponding notebook or manuscript result in a manifest. Include the dataset split indices, the exact trained checkpoints, and the reference metrics for each reported run. For field inputs under redistribution restrictions, identify the data source and document the steps or request procedure needed to obtain the inputs. Add the version-specific Zenodo DOI to the repository and cite it in the manuscript's Data and Code Availability section once it is assigned.

## Citation

Saikat Mahato, Kuldeep Sarkar, and Anand Singh. *Comparative Assessment of Conventional and Deep Learning Approaches for 3D Magnetic Susceptibility Inversion.*

Add the article DOI and code licence when available. Cite the Zenodo record for the specific data and software version used.
