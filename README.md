#  Reproduction of Text Classification with Gzip

*Jason EL KHOURY and Tho Huy HOANG*

*Zhiying Jiang, Matthew Y. R. Yang, Mikhail Tsirlin, Raphael Tang, Yiqin Dai, and Jimmy Lin. (2023). “Low-Resource” Text Classification: A Parameter-Free Classification Method with Compressors. Findings of the Association for Computational Linguistics: ACL 2023, pp. 6810–6828.*
*https://aclanthology.org/2023.findings-acl.426.pdf*

*Source code: github.com/bazingagin/npc_gzip*

## Introduction

This project aims to reproduce the results of a paper that studies the efficiency of text classification using the Gzip compressor combined with a k-nearest neighbors (k-NN) classifier. The paper shows that this method can outperform BERT, a much heavier neural network model with 1.4M parameters that requires a training phase, as well as other models that were not included in our study.

We therefore tried to reproduce the results obtained in the paper with both Gzip + k-NN and BERT. Overall, our reproduction was successful. Our approach was to use the original code provided by the authors for Gzip + k-NN and the official code of the used version of BERT in the paper. And reproduce the results on the exact datasets in the paper. 

## What the study is about

*Steps 1 and 2 of the instructions: AI-free, short answers, in your own words.*

### Research question and results

- **Main research question or hypothesis, and why it is significant:** The main question is whether a  compression based method, using Gzip and k-NN, can achieve results comparable to a more complex model such as BERT.

- **Gap addressed and prior work it builds upon or differs from:** The paper studies whether text classification can be performed effectively without neural networks, but using a compression algorithm instead.

- **Primary objectives, and secondary or exploratory questions (if any):** Our main objective was to reproduce the results obtained with Gzip + k-NN and compare them with the BERT results. We also aimed to identify the impact of choices that were not clearly specified in the paper, such as some BERT parameters.

- **Key results:** The results presented in the paper show that the method combining Gzip and k-NN (with k = 2 in the original source code) can outperform BERT. The results are very close on in-distribution datasets, while Gzip + k-NN achieves better results on out-of-distribution datasets.
At first, this result seems quite impressive, since Gzip is a compression algorithm that processes text as raw strings of bytes and looks for repeated patterns, without having any knowledge of the language itself.

### What reproducing requires


- **Data, source code, software and inputs:** For our reproduction, we used the original source code provided by the authors for the Gzip + k-NN method. Some of the datasets used in the paper are loaded directly through libraries such as `torchtext` and `scikit-learn`, so we used the corresponding original library loaders. Other datasets are loaded locally by the original source code. And since the paper does not specify the datasets sources, we therefore had to identify and retrieve them from external sources, notably Hugging Face and the TextGCN repository. Noting that we checked the datasets names, training and testing set sizes, and number of classes to make sure they matched the descriptions in the paper. 

  Below the sources of every dataset used. 

    | Dataset | Source |
    |---|---|
    | AG_NEWS | [TorchText](https://pypi.org/project/torchtext/0.14.1/) | 
    | 20News | [Scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_20newsgroups.html) | 
    | Ohsumed | [TextGCN repository](https://github.com/yao8839836/text_gcn) | 
    | R8 | [TextGCN repository](https://github.com/yao8839836/text_gcn) | 
    | R52 | [TextGCN repository](https://github.com/yao8839836/text_gcn) | 
    | Kinnews | [Hugging Face/kinnews_kirnews](https://huggingface.co/datasets/andreniyongabo/kinnews_kirnews) | 
    | Kirnews | [Hugging Face/kinnews_kirnews](https://huggingface.co/datasets/andreniyongabo/kinnews_kirnews) | 
    | Swahili | [Hugging Face/swahili_news](https://huggingface.co/datasets/swahili_news) | 
    | Filipino | [Hugging Face/dengue_filipino](https://huggingface.co/datasets/jcblaise/dengue_filipino) | 
    | DBpedia |  [Hugging Face/DBpedia](https://huggingface.co/datasets/fancyzhx/dbpedia_14) | 
    | SogouNews |  [Hugging Face/SogouNews](https://huggingface.co/datasets/community-datasets/sogou_news) | 
    | YahooAnswers |  [Hugging Face/YahooAnswers](https://huggingface.co/datasets/community-datasets/yahoo_answers_topics) | 

- **Methods and algorithms:** We used the Gzip + k-NN implementation provided by the authors. For BERT, we used the original implementation of the version used in the paper [BERT_base_uncased](https://huggingface.co/google-bert/bert-base-uncased)

- **Material resources:** Each of us had access to a computer with a 14-core processor. This allowed us to speed up the Gzip experiments by using 12 processes instead of the 6 used in the original source code.

  For the BERT experiments, we used Kaggle Notebooks to perform the computations. Regarding storage, the Gzip experiments required XX GB of space for the results, and YY GB for BERT. 

  ### Ambiguities and variability factors
 - Missing datasets sources mentioned up here. 

 - The few-shot experiments rely on randomly selected training examples. As a result, different trials can produce different results depending on which examples are selected.

 - While the paper specifies for BERT a learning rate and batch size for in-distribution datasets, as well as a learning rate, batch size, and number of epochs for OOD datasets, it leaves other important parameters unspecified for both full and few-shot runs,such as : maximum sequence length, batch size in few-shot setups, epoch counts outside OOD settings, and seed choices. 
 Here is how we approached this: we ran a hyperparameter search using Optuna to find a suitable learning rate for the few-shot experiments and picked practical values for the number of epochs and other training settings across our runs.

 - According to [Ken Schutte (2023), Bad numbers in the "gzip beats BERT" paper?](https://kenschutte.com/gzip-knn-paper/), the original code uses k = 2. However, the accuracy calculation has an unexpected behaviour when the two nearest neighbours have different labels: a prediction can be counted as correct if either of the two labels matches the true label.

 - The same author also points out in [part 2](https://kenschutte.com/gzip-knn-paper2/) of his blog post that some datasets contain duplicate examples or examples shared between the training and test sets. This can provoke an increase in the accuracy.

## Reproducibility

### How to reproduce the results obtained with the Gzip+k-NN approach

1. **Requirements**

Our project uses the following environment:

- Docker
- Python 3.9 (inside the Docker container).
- PyTorch 1.13.1.
- TorchText 0.14.1.
- TorchData 0.5.1.
- PyArrow 14.0.1.
- fsspec 2023.6.0.
- Other Python dependencies specified in the original repository's `requirements.txt` file.


2. **Setting up the environment**
   First, we build the Docker image. During this step, the original source code is cloned into the image, the technical adaptations described above are applied, and the two additional scripts (prepare_datasets.py and run_repro.sh) are copied into the container.

    The following command is sufficient to build the image:

    ```bash
    docker build -t npc-gzip-repro .
    ```
    Next, we create two Docker volumes to store the datasets and the experimental results. The first volume stores the datasets, while the second stores the generated results, including the distance matrices and the score.log files.

    ```bash
    docker volume create npc-gzip-data
    docker volume create npc-gzip-results
    ```
    Some datasets are loaded directly from external sources by the original code, while others need to be downloaded and prepared locally. For that, we use the sources we identified and validate the datasets before running the experiments. In particular, we check their sizes to make sure that they match the expected values and have not changed since the experiments reported in the paper were made.
    We can perform this preparation and validation step by running:

    ```bash
    docker run --rm \
      -e MODE=prepare \
      -v npc-gzip-data:/workspace/data \
      -v npc-gzip-results:/workspace/results \
      npc-gzip-repro

    ```


3. **Reproducing the results**
   - *How to run the automated scripts that produce the data, and the scripts or notebooks
     that analyze it:*
     Once the environment and datasets are ready, we can start reproducing the experiments reported in the paper. We first reproduce the few-shot experiments. These experiments can be launched with the following command:
    ```bash
    docker run --rm \
      -e MODE=fewshot \
      -e NUM_WORKERS=12 \
      -v npc-gzip-data:/workspace/data \
      -v npc-gzip-results:/workspace/results \
      npc-gzip-repro
    ```
    For the experiments using the full training and testing sets, we preferred to run each dataset separately, since these experiments can require a significant amount of computation time and storage space.
    For example, to reproduce the full experiment on R8, we use: 
    ```bash
    docker run --rm \
      -e MODE=R8 \
      -e NUM_WORKERS=12 \
      -v npc-gzip-data:/workspace/data \
      -v npc-gzip-results:/workspace/results \
      npc-gzip-repro
    ```

    For the three large datasets (`DBpedia`, `SogouNews`, and `YahooAnswers`), evaluations were run partially across multiple chunked commands using `TEST_OFFSET` and `TEST_CHUNK_SIZE` so progress could be persisted incrementally across sessions. For example, on `DBpedia`:
    ```bash
    docker run --rm \
      -e MODE=DBpedia \
      -e NUM_WORKERS=12 \
      -e DBPEDIA_TEST_SAMPLES=500 \
      -e TEST_CHUNK_SIZE=500 \
      -e TEST_OFFSET=0 \
      -v npc-gzip-data:/workspace/data \
      -v npc-gzip-results:/workspace/results \
      npc-gzip-repro
    ```
    ```bash
    docker run --rm \
      -e MODE=DBpedia \
      -e NUM_WORKERS=12 \
      -e DBPEDIA_TEST_SAMPLES=1000 \
      -e TEST_CHUNK_SIZE=500 \
      -e TEST_OFFSET=500 \
      -v npc-gzip-data:/workspace/data \
      -v npc-gzip-results:/workspace/results \
      npc-gzip-repro
    ```

    Finally, we also kept the possibility of running the full experiments on all datasets in a single execution. This can be useful when more powerful computing resources are available:
    ```bash
    docker run --rm \
      -e MODE=full \
      -e NUM_WORKERS=12 \
      -v npc-gzip-data:/workspace/data \
      -v npc-gzip-results:/workspace/results \
      npc-gzip-repro
    ```
    4. **Retrieving and analysing the results**
    After the experiments have finished, the results can be copied from the Docker volume to the local machine for further analysis and archiving.

    For example, to retrieve the few-shot results:
    ```bash
      mkdir -p results_few_shots                                                                                      

     docker run --rm \
        -v npc-gzip-results:/source:ro \
        -v "$PWD/results_few_shots:/destination" \
        --entrypoint bash \
        npc-gzip-repro \
        -c 'cp -a /source/fewshot/. /destination/fewshot/ 2>/dev/null || true; cp -a /source/fewshot_ood/. /destination/fewshot_ood/ 2>/dev/null || true'

      python3 calculate_fewshot_means.py  # Exports the results in a CSV file
    ```
    To retrieve the full experiment results for R8:
    ```bash
    mkdir -p results/full

    docker run --rm \
      -v npc-gzip-results:/source:ro \
      -v "$PWD/results:/destination" \
      --entrypoint bash \
      npc-gzip-repro \
      -lc 'cp -a /source/full/R8 /destination/full/'
    ```
    Finally, we can update a CSV file to keep track of the results obtained for each dataset. For example, after retrieving the R8 results, we use:
    ```bash
    sudo chown -R "$USER":"$(id -gn)" results/ # In order to change the ownership of the copied files so that they can be accessed and modified by the current user
    python3 add_full_result.py R8  # Extracts the accuracy from the R8 score.log file and adds or updates the corresponding entry in the summary CSV file.
    ```
    
    - Reproducing all the results presented below with the Gzip+k-NN approach takes approximately 8 hours using 12 cores. The distances matrices and the execution logs were published on Zenodo, [right here](https://zenodo.org/records/25203478).

   ### How to reproduce the results obtained with BERT 

   To reproduce the BERT experiments on Kaggle:
   - Import the BERT notebook into Kaggle.
   - Enable a GPU accelerator (such as dual Tesla T4 GPUs) and turn on **Internet** in the notebook settings so public datasets can be downloaded.
   - Click **Save Version**, select **Save & Run All**, and let the notebook execute all cells and log accuracies into `/kaggle/working/results.csv`.

   Running the full suite of BERT experiments across all datasets and few-shot configurations takes roughly 20 hours on Kaggle's dual Tesla T4 setup.


### Reproduced results

The following sections compare our reproduced results with those reported in the paper.

#### Full experiments

The following table compares the accuracy obtained in our reproduction with the results reported in the original paper.

| Dataset | Gzip+k-NN | Gzip+k-NN (Reproduction) |  BERT | BERT (Reproduction) | 
|---|---:|---:|---:|---:|
| 20News | 0.685 | **0.685** | 0.868 | **0.739** | 
| AGNews | 0.937 | **0.937** | 0.944 | **0.947** | 
| R52 | 0.896 | **0.889** | 0.960 | **0.813** | 
| R8 | 0.954 | **0.952** |  0.982 | **0.975** | 
| Ohsumed | 0.521 | **0.483** | 0.741 | **0.299** | 
| filipino | 0.998 | **0.945** | 0.979 | **0.997** | 
| kinnews | 0.891 | **0.891**  | 0.838 | **0.818** | 
| kirnews | 0.905 | **0.906**  | 0.879 | **0.752** | 
| swahili | 0.927 | **0.927**  | 0.897 | **0.902** | 

**For Gzip+k-NN** : Overall, the results are close to those reported in the paper for most datasets. In particular, the results for 20News, R8, Kinnews, Kirundi and Swahili are very close to the original results. R52 and Ohsumed show somewhat larger differences. However, Filipino presents a much larger difference: our reproduction achieved an accuracy of 0.945, compared with 0.998 in the paper.

**For BERT** : Overall, our reproduced results closely match the paper on AGNews, R8, Filipino, and Swahili, while noticeable drops appear on 20News, R52, Ohsumed, and Kirnews, largely due to unspecified training parameters preseneted above. 


For the large datasets, we evaluated partial test subsets due to their large size and compute cost. The table below compares our reproduced accuracies on these partial evaluations with the full test results reported in the paper.  

However, with BERT, we managed to fine-tune the model on the full training sets and evaluate it on the complete test sets for DBpedia and SogouNews. For YahooAnswers, as it contains 1.4 million training samples, we could not complete full fine-tuning within our compute and time constraints.

| Dataset | Gzip+k-NN | Gzip+k-NN (Reproduction) | Evaluated test samples | BERT | BERT (FULL Reproduction) | 
|---|---|---|---|---|---|
| DBpedia | 0.970 | **0.929** | 1,500 |0.992|**0.993**|
| SogouNews | 0.975 | **0.967**| 1,000 |0.952|**0.961**|
| YahooAnswers | 0.638 | **0.594**| 1,000 |0.768||


The paper does not provide confidence intervals or standard deviations for these full experiments. Therefore, we cannot assess the statistical significance of the differences. Nevertheless, the close results obtained on most datasets provide evidence that the original method can be reproduced to a good extent. It is also worth noting that the paper does not specify whether the results on the full training sets were averaged over multiple trials. Due to time constraints, we ran only a single trial for each dataset.

#### Few-shot experiments

The few-shot experiments were performed using five trials for each configuration. According to the paper, AG News, DBpedia and SogouNews were tested with 5, 10, 50 and 100 training examples per class.

The following tables presents the results obtained on in-distribution datasets. The reproduction values correspond to the average accuracy across the five trials.

**AG News**
| # Shots | Gzip+k-NN | Gzip+k-NN (Reproduction) |  BERT | BERT (Reproduction) |
|---|---:|---:|---:|---:|
| 5 | 0.587 +/- 0.048  | **0.569** | 0.803 +/- 0.026| **0.556** |
| 10 | 0.610 +/- 0.034 | **0.591** | 0.819 +/- 0.019| **0.683**| 
| 50 | 0.699 +/- 0.017 | **0.708** | 0.869 +/- 0.005 | **0.865**| 
| 100 | 0.741 +/- 0.007 | **0.748** | 0.875 +/- 0.005 | **0.876**| 

**DBpedia**

| # Shots | Gzip+k-NN | Gzip+k-NN (Reproduction) |  BERT | BERT (Reproduction) |
|---|---:|---:|---:|---:|
| 5 | 0.622 +/- 0.022  | **0.605** | 0.964 +/- 0.041  | **0.563** |
| 10 | 0.701 +/- 0.021 | **0.695** | 0.979 +/- 0.007  | **0.811** |
| 50 | 0.825 +/- 0.003 | **0.818** | 0.986 +/- 0.002  | **0.986** |
| 100 | 0.857 +/- 0.004 | **0.860** | 0.987 +/- 0.001  | **0.988** |

**SogouNews**

| # Shots | Gzip+k-NN | Gzip+k-NN (Reproduction) |  BERT | BERT (Reproduction) |
|---|---:|---:|---:|---:|
| 5 | 0.649 +/- 0.061  | **0.640** | 0.221 +/- 0.041  | **0.279** |
| 10 | 0.741 +/- 0.017 | **0.679** | 0.226 +/- 0.060 | **0.328** |
| 50 | 0.833 +/- 0.007 | **0.809** | 0.392 +/- 0.276 | **0.501** |
| 100 | 0.867 +/- 0.016 | **0.849** | 0.679 +/- 0.016 | **0.653** |

**For Gzip+k-NN** the results on AG News and DBpedia are particularly close to the original numbers, whereas SogouNews shows a slight drop across shot counts, most visibly at 10 shots.

**For BERT** : Our reproduced results align closely with the paper as the number of shots increases on AG News and DBpedia, whereas larger gaps appear at very low shot counts (5 and 10 shots) and SogouNews remains more variable overall. This pattern reflects few-shot sensitivity to random sample selection across trials.

**OOD datasets (5-shot)**

The paper also evaluates the method on out-of-distribution (OOD) datasets using only 5 training examples per class. These experiments were also repeated five times.

| Dataset | Gzip+k-NN | Gzip+k-NN (Reproduction) |  BERT | BERT (Reproduction) |
|---|---:|---:|---:|---:|
| filipino | 0.652 +/- 0.048 | **0.616** |0.409 +/- 0.058 | **0.456** |
| kinnews | 0.458 +/- 0.065| **0.470** |0.240 +/- 0.060 | **0.237** |
| kirnews | 0.541 +/- 0.056 | **0.513** |0.386 +/- 0.099 | **0.291** |
| swahili | 0.627 +/- 0.072| **0.630** |0.396 +/- 0.096 | **0.417** |

**For Gzip+k-NN** : The reproduced average accuracies are within the variability ranges reported in the paper for all four datasets. Although some differences can be observed, the results remain relatively close to the original ones. We therefore consider that the few-shot OOD experiments on Gzip+k-NN were successfully reproduced.

**For BERT** : Despite the differences caused by random sample selection and the lack of explicit few-shot training settings in the paper, the results remain within the reported variability ranges.


### Deviations and challenges

 - **Dataset sources**: As mentioned earlier, some datasets were loaded locally by the original source code, without providing any external download links. We therefore had to identify the corresponding datasets online and verify them ourselves, using their names, training and testing set sizes, and number of classes as references.

 - **Python and library compatibility**: The original source code does not explicitly specify the Python version to use. We selected Python 3.9 based on the compatibility requirements of the older dependencies, particularly PyTorch 1.13.1 and TorchText 0.14.1. We also encountered an issue with the AG News loader, which returns IterDataPipe objects that do not support direct indexing. We solved this by converting them into Python lists before passing them to the original code.

 - **Number of trials for full experiments**: The paper does not specify how many trials were performed for the full experiments. We therefore considered repeating these experiments to investigate the possible variability in the results. [Specify here whether the reported values are from one run or the average of three runs.]

 - **BERT parameters**: As noted earlier, several training settings were not specified in the paper, requiring practical choices and hyperparameter tuning for few-shot setups.

 - **Large datasets and computational limitations**: We did not perform the complete experiments on YahooAnswers, DBpedia and SogouNews, as the computational time and storage requirements were too high for our available resources. Instead, we conducted pilot experiments to measure the execution time and storage requirements, and used these measurements to estimate the cost of the full experiments. For Gzip + k-NN, we therefore considered running the experiments with the complete training sets but only a random subset of the test examples rather than processing the entire test sets(1000 test samples for SogouNews and 1500 for DBpedia). For BERT, we also did not reproduce the result on the YahooAnswers dataset due to its long fine-tuning time.

 - **Checkpoint deletion on Kaggle**: We ran into an issue where Kaggle deleted the checkpoints of the fine-tuned BERT models once the evaluation phase finished, preventing us from presenting them alongside the repository.

### Is the original study reproducible?

*Do you confirm the original results, to what degree, and which factors explain the
differences? Support your answer with the evidence above.*

Although we were able to reproduce most of the reported results with relatively small differences, some aspects of the original study raise questions about the reliability of its results.

Ken Schutte, in his two blog posts ([Part 1](https://kenschutte.com/gzip-knn-paper/) and [Part 2](https://kenschutte.com/gzip-knn-paper2/)), points out two important issues with the original study.

First, the accuracy calculation in the original source code has an unexpected behaviour when the two nearest neighbours have different labels. A prediction can be counted as correct if either of the two labels matches the true label. This means that the reported accuracy may be higher than the accuracy obtained with a standard k-NN voting procedure.

Second, some datasets contain duplicate examples or examples shared between the training and test sets. This can artificially increase the accuracy, especially for a method such as k-NN, which relies directly on similarities between individual examples.

Apart from these issues, the paper would have benefited from providing more implementation details, particularly the exact parameters used for BERT and the other models included in the original study. This would have made the experiments easier to reproduce and the comparisons more reliable.


Overall, we consider the original study reproducible to a good extent, since most of our results are close to those reported in the paper. However, the issues identified in the original implementation and datasets mean that reproducing the reported numbers does not necessarily confirm the reliability of the paper results.

## Replication protocol

### Variability factors


| Variability factor | Possible values | Why it is worth considering |
|--------------------|-----------------|-----------------------------|
| **Training set size** | 5, 10, 50 or 100 examples per class (few-shot), or the complete training set. | The number of training examples can directly affect the classification accuracy. |
| **Test set size** | Complete test set, or a random sample of 1,000 or 2,000 test examples. | The complete test sets of large datasets can require too much computation time. We therefore consider using smaller test samples. |
| **Number of neighbours (k)** | k = 1, 2, 3 or 4 | The original source code uses k = 2. Changing this value allows us to evaluate how sensitive the results are to the number of neighbours considered. |
| **k-NN tie-breaking strategy** | Reduce k, or randomly select one of the tied classes| Ken Schutte suggests two possible ways to handle a tie when the nearest neighbours are evenly split between different classes: reduce k until a majority is obtained, or randomly select one of the tied classes.|
| **Number of trials** | 3, 5, or 10 trials |  Repeating experiments helps us measure the variability in results, especially in the few-shots experimentations |
| **Datasets types** | In-distribution or out of ditribution datasets | Training models such as BERT is usually more challenging on out-of-distribution datasets, whereas Gzip+k-NN performs better on them according to the paper.|
| **Compressor** | Other compressor than Gzip, such as bz2, lzma or zstd|According to the paper, gzip outperformed these other parameters on three datasets|


**Constraints across factors:** 
- If k = 1, the tie-breaking strategy is not applicable, since there cannot be a tie between multiple neighbours.

 - If k = 2 or k = 4, a tie-breaking strategy must be selected.

### Feature model of the replication

<img src="./feature-diagram.svg" alt="Feature model of the replication" width="1700">

[Corresponding UVL](./Replication.uvl)

Number of valid configurations : `2880`

### Hypotheses and expected results

*One hypothesis per variation: what you expect, and the limit of deviation that would
indicate some fragility of the original findings.*

| Variation | Hypothesis | Expected result | Deviation indicating fragility |
|-----------|------------|-----------------|--------------------------------|
| Training set size               | More training examples should generally improve accuracy.                               | Accuracy increases as the number of examples per class increases.                             | Accuracy decreases significantly when more examples are used.                                   |
| Test set size                   | A random test sample should provide an accuracy close to that of the complete test set. | Results from 1,000 and 2,000 examples should remain relatively close to the full-test result. | Big differences                                                   |
| Number of neighbours (k)        | Classification accuracy may depend on the number of neighbours.                         | Results for k = 2, 3 and 4 should remain broadly comparable.                                  | Big differences                                                  |
| k-NN tie-breaking strategy      | Different tie-breaking strategies may affect classification accuracy.                   | The two strategies should produce relatively close results.                                   | Big differences |
| Number of trials          |   Running more trials should give a more reliable estimation of accuracies, especially for few-shots experimentations       |   Mean accuracy should stabilize between 3, 5, and 10 trials  | Mean accuracy shifts noticeably when increasing the number of trials
|   Dataset types       |   Gzip+k-NN should remain strong on out-of-distribution datasets comparatively to BERT    |   Higher accuracy for Gzip+k-NN on out-of-distribution datasets compared with BERT  | Gzip+k-NN  loses its advantage on out-of-distribution over BERT|
  Compressor     |    Switching to alternative compressors may alter classification accuracy   | Results across alternative compressors remain close to the paper's findings    | Gzip+k-NN  loses its advantage  |


## Conclusion


Overall, we were able to reproduce most of the results reported in the original paper, particularly for Gzip+k-NN, where our results were generally close to the published values. BERT results were also successfully reproduced on several datasets, although larger differences appeared in some experiments, partly due to unspecified training parameters.

The original paper reports that Gzip+k-NN performs better than BERT on out-of-distribution datasets, while BERT has an advantage on in-distribution datasets. Our reproduction confirms these findings. However, the issues highlighted by Ken Schutte raise important questions about the validity of this conclusion.

First, several datasets, especially out of distrubution one's, contain duplicate examples shared between the training and test sets. This particularly benefits similarity based methods such as Gzip+k-NN, which can directly retrieve examples already seen during training.

Second, the unusual accuracy calculation when the two nearest neighbours have different labels, leads to higher reported accuracy than standard k-NN classifications, according to [ ken Schutte results](https://github.com/kts/gzip-knn/blob/main/results.txt).

To investigate these issues further, we would have liked to perform additional experiments. In particular, we could remove overlapping examples between training and test sets and evaluate Gzip+k-NN again using conventional classification and tie-breaking strategies. This would help determine how much the original results depend on these implementation and dataset issues, and whether the results of Ken Schutte can be reproducible or not. 

## AI usage statement

*Steps 1 and 2 are AI-free. From Step 3 on, declare each usage.*

| Tool and model | Used for | What you checked |
|----------------|----------|------------------|
| *GPT*          | *Debugging*    | *The issue with the data types returned by the AG_NEWS loader, as well as other technical bugs.* |
| *GPT* | *Refactoring*|*Refactoring run_repro.sh, prepare_datasets.py, and add_full_result.py to improve code readability.* |
                                                       



