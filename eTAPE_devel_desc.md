# eTAPE Model Development Summary

This document summarizes the iterative development process of the **eTAPE (endometrial Tissue-AdaPtive autoEncoder)** model, detailing the architectural changes, rationale, and key decisions made during our conversation.

## 1. Introduction and Project Goals

The primary goal of the `eTAPE` project is to create a specialized deep learning model for analyzing bulk RNA-seq data from endometrial tissue. The model is designed to perform two main tasks simultaneously:

1.  **Deconvolution:** To accurately estimate the proportions of different cell types within a bulk tissue sample.
2.  **Temporal Prediction:** To predict a continuous variable associated with each sample—specifically, the day of the menstrual cycle.

### How eTAPE Differs from the Original TAPE Model

`eTAPE` is an extension of the original TAPE (Tissue-AdaPtive autoEncoder) model. While TAPE focuses solely on deconvolution, `eTAPE` incorporates a multi-task learning architecture. It adds a secondary "head" to the autoencoder, enabling it to learn and predict the temporal state of the tissue alongside the cell-type fractions. This makes `eTAPE` a more powerful tool for studying dynamic biological processes like the endometrial cycle.

## 2. Chronological Summary of Changes

The development of the `eTAPE` model progressed through several key stages:

### Initial Setup and Architectural Fix
- **Repository Creation:** The project began by structuring the provided scripts into a Python package named `eTAPE`.
- **Architectural Correction:** The initial model had a flawed regression head. The first major change was to correct its architecture to take the encoder's latent representation (`z`) as input, resolving the dimensional mismatch and enabling the model to make per-sample predictions.

### Workflow Automation and Refinement
- **Pipeline Scripting:** To streamline the workflow, a shell script (`run_etape_pipeline.sh`) was created to automate the entire process (preprocessing, training, and analysis) for execution on a GPU node using a specified container environment.
- **Conversion to Quarto:** The Python scripts for preprocessing and training were converted into Quarto documents (`.qmd`). This allows for the capture of outputs, such as data distribution and training loss plots, directly within the rendered documents, enhancing reproducibility and reporting.

### Task and Architecture Exploration
- **Classification Task:** The model was temporarily adapted to perform a classification task (predicting one of six discrete cycle phases) instead of regression. This involved adding a classification head and modifying the training process accordingly.
- **Reversion to Regression:** Based on the project's primary goal, the model was reverted back to the regression architecture.
- **Architectural Discussion (Integrated Latent Space):** We explored an alternative architecture where the time variable was integrated directly into the latent space. We concluded that the separate regression head was more appropriate, as it explicitly models the biological dependency of cycle phase on cell composition.
- **Architectural Discussion (Signature Matrix Input):** We discussed using the `sigmatrix` as input for the regression head. It was determined that this was not directly feasible due to the sample-independent nature of the `sigmatrix`. A solution involving a `sig_processor` to create a combined feature vector was proposed and implemented.

### Core Logic and Data Integrity Improvements
- **Correcting the Target Vector:** A critical flaw in the `c_vector` (regression target) generation was identified and corrected. The logic was updated to ensure that for each sample, the target vector contains the same cycle day value across all cell types, providing a consistent signal for the regression head.
- **Model Initialization:** The `initialize_weight` function, using Xavier uniform initialization, was incorporated into the `eTAPE` model to promote more stable and efficient training.
- **Donor-Aware Pseudobulking:** The most significant conceptual improvement was made to the `simulation.py` script. The pseudobulking process was modified to be **stratified by donor**. This ensures that each artificial bulk sample is generated from cells of a single biological origin, preserving the integrity of the temporal signal (cycle phase) and providing a correct ground truth for the regression task.

### Codebase Simplification
- **Streamlining the Model:** The codebase was simplified by removing the generic `AutoEncoder`, `MLP`, and `scaden` implementations, leaving only the core `eTAPE` model.
- **Focusing the Data Pipeline:** The data processing workflow was streamlined to exclusively handle `counts` data, with `DESeq2` normalization applied by default to the bulk data.
- **Defaulting to High-Resolution:** The inference process was updated to default to the `high-resolution` adaptive mode, simplifying the API.

## 3. Final Architecture and Rationale

The final `eTAPE` model uses a multi-task architecture with a shared encoder and two distinct heads: a decoder for reconstruction and a regression head for temporal prediction.

**Key Design Decisions:**

- **Separate Regression Head:** This design (hard parameter sharing) was chosen because it explicitly models the biological hypothesis that the tissue's temporal state is a function of its cellular composition.
- **Exclusion of Bias in Decoder:** Bias terms are excluded from the decoder's linear layers to maintain a purely multiplicative relationship between cell fractions and the signature matrix, ensuring the model's interpretability.
- **No Dropout in Decoder:** Dropout is omitted from the decoder as its primary role is reconstruction, not feature learning. The reconstruction loss provides sufficient regularization for this part of the network.
- **Donor-Stratified Simulation:** Pseudobulk samples are generated on a per-donor basis to ensure that the temporal information used for training the regression head is biologically consistent and not confounded by mixing cells from different cycle phases.
