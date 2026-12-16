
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

- **Methods and algorithms:** We used the Gzip + k-NN implementation provided by the authors. For BERT, we used the original implementation of the version used in the paper : [BERT_base_uncased](https://huggingface.co/google-bert/bert-base-uncased)

- **Material resources:** Each of us had access to a computer with a 14-core processor. This allowed us to speed up the Gzip experiments by using 12 processes instead of the 6 used in the original source code.

  For the BERT experiments, we used Kaggle Notebooks to perform the computations. Regarding storage, the Gzip experiments required XX GB of space for the results, and YY GB for BERT. 

  ### Ambiguities and variability factors
 - Missing datasets sources mentioned up here. 

 - The few-shot experiments rely on randomly selected training examples. As a result, different trials can produce different results depending on which examples are selected.

 - Some BERT parameters are not specified in the paper. It is stated that they are determined by using grid search We therefore had to make reasonable choices to determine values for these parameters. 
    Here is how we approached this: 
    + First, we have to identify and categorize the parameters : 
    a .  Parameters of BERT listed in this site:  [BERT_base_uncased](https://huggingface.co/google-bert/bert-base-uncased)
    b . Preprocessing paramter : max padding length
    c . Training parameters : learning rate, number of epochs, batch size, optimizer
    
    + Next, we have to identify which parameters are specified in the paper and which are not :
    a . Parameters of BERT:  These parameters are not specified at all
    b . Preprocessing parameter : This was also not specified in the paper
    c . Training parameters : Some of the parameters are identified but we don't know these parameters were used for full-shot experiments or few-shot experiments :
        - For English datasets and SogouNews: batch size = 128, learning rate = 2e−5 
        - For the rest (Kinnews, Kirnews, Swahili and DengueFilipino) : batch size = 16, learning rate = 2e−5, number of epochs  = 5
       
    + Then, for the parameters that are, we have to make choices :
    a. Parameters of BERT : We assume that default parameters of [BERT_base_uncased](https://huggingface.co/google-bert/bert-base-uncased) are used in the paper
    b. Preprocessing parameter : For full-shot experiments we put max padding length = 128 and for few-shots experiments we increase it to 256. Initally we wanted to put max padding length = 512 but the GPU was out of memory when we did that so we had to decrease the paramter. (execptions for this rule : for full-shot DBpedia and few-shot AG_News we were able to put max padding length = 512).
    c. Training parameters : 
	    - For full-shot experiments we use the ones indicated in the paper. However, for English datasets and SogouNews, we uses number of epochs = 3 (AG_News) or 5
	    - For few-shot experiments first we used the same ones as full-shot experiments. However, the results that we got was much worse than the results on the paper. Because of that, we have tried to perform a grid search on Kirnews with 5-shot in order to find the opimal parameters. Although that the grid search was interupted due to the exhaustive time needed, we found out that by increasing number of epochs and reducing the batch size, we can improve the acccuracies. In the end, we have chosen for Kinnews, Kirnews, Swahili and DengueFilipino : batch size = 8, learning rate = 1.9e-05, number of epochs  = 20, for AG_News : batch size = 128 learning rate = 2e-05, number of epochs  = 10 and for DBpedia and SogouNews : batch size = 16 learning rate = 2e-05, number of epochs  = 7
    

 - According to [Ken Schutte (2023), Bad numbers in the "gzip beats BERT" paper?](https://kenschutte.com/gzip-knn-paper/), the original code uses k = 2. However, the accuracy calculation has an unexpected behaviour when the two nearest neighbours have different labels: a prediction can be counted as correct if either of the two labels matches the true label.

 - The same author also points out in [part 2](https://kenschutte.com/gzip-knn-paper2/) of his blog post that some datasets contain duplicate examples or examples shared between the training and test sets. This can provoke an increase in the accuracy.

## Reproducibility

### How to reproduce the results

#### **Gzip**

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
    
   - *Expected running time, and where the outputs are written.*

4. **Automation (bonus)**
   - *The GitHub Action that produces and/or analyzes the data automatically.*

#### **BERT**
1. **Requirements**


Because BERT architecture consist of Tranformer blocks, it its best to train BERT models on GPUs. Therefore, we did our experiments on Kaggle Notebook which allowed us to allocate their GPU power. The requirements of the environment is noted inside the Notebook

Before running the notebook, make sure that the notebook is connected to the Internet by clicking Settings -> Turn on Internet and also that it is using GPU by cliking Settings -> Accelerator -> GPU T4 x2.

Note that the environment we use for our execution is as followed : 
```
==================================================
ENVIRONMENT INFORMATION
==================================================
Python version : 3.13.16 (main, Oct  1 2026, 15:40:24) [GCC 13.3.0]
Platform       : Linux-6.18.55+-x86_64-with-glibc2.39

==================================================
DEPENDENCY VERSIONS
==================================================
numpy               : 2.1.3
pandas              : 2.3.3
pyarrow             : 23.0.1
torch               : 2.11.0+cu130
scikit-learn        : 1.6.1
datasets            : 4.8.5
transformers        : 5.20.2

==================================================
PYTORCH / CUDA INFORMATION
==================================================
PyTorch version : 2.11.0+cu130
CUDA available  : True
CUDA version    : 13.0
GPU             : Tesla T4
GPU count       : 2
```

2. **Running the noteboook**

First, execute all the blocks inside the "Prémiminaire" part. Then, execute the blocks inside the "Choisir l'un des datasets" to be able to load different dataset. Inside the "Entrainer et évaluer les datasets" section, first run the block contains the function load_dataset_and_labels_full_training(name_dataset) and then run the block with training_evaluate_and_logging_answers()

Once completed all the task above, we can perform different experiments on datasets inside 2 sub-sections "Full-shot" and "Few-shot" inside the "Entrainer et évaluer les datasets" section



### Reproduced results

The following sections compare our reproduced results with those reported in the paper.

#### Full experiments

The following table compares the accuracy obtained in our reproduction with the results reported in the original paper.
**Ajout de 2 colonnes pour BERT**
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

**For BERT** : The results of our reproduction was somewhat close to the original paper. However there are some datasets that show differences like 20News, Ohsumd, R52, Kirnews, Swahili (often our results are lower). In our opinion, the reasons for these differences is that the parameters necessary for BERT experiments are not fully indicated and that the researchers have used grid search to find optimal parameters


For the large datasets, we evaluated partial test subsets due to their large size and compute cost. The table below compares our reproduced accuracies on these partial evaluations with the full test results reported in the paper.  


| Dataset | Gzip+k-NN | Gzip+k-NN (Reproduction) | Evaluated test samples | BERT | BERT (FULL Reproduction) | 
|---|---|---|---|---|---|
| DBpedia | 0.970 | **0.929** | 1,500 |0.992|**0.993**|
| SogouNews | 0.975 | **0.967**| 1,000 |0.952||
| YahooAnswers | 0.638 | **0.594**| 1,000 |0.768||



The paper does not provide confidence intervals or standard deviations for these full experiments. Therefore, we cannot assess the statistical significance of the differences. Nevertheless, the close results obtained on most datasets provide evidence that the original method can be reproduced to a good extent. It is also worth noting that the paper does not specify whether the results on the full training sets were averaged over multiple trials. Due to time constraints, we ran only a single trial for each dataset.

#### Few-shot experiments

The few-shot experiments were performed using five trials for each configuration. According to the paper, AG News, DBpedia and SogouNews were tested with 5, 10, 50 and 100 training examples per class.

The following tables presents the results obtained on in-distribution datasets. The reproduction values correspond to the average accuracy across the five trials.

**AG News**
| # Shots | Gzip+k-NN | Gzip+k-NN (Reproduction) |  BERT | BERT (Reproduction) |
|---|---:|---:|---:|---:|
| 5 | 0.587 +/- 0.048  | **0.569** | 0.803±0.026| **0.442763** ||
| 10 | 0.610 +/- 0.034 | **0.591** |0.819±0.019 | **0.458684**|| 
| 50 | 0.699 +/- 0.017 | **0.708** | 0.869±0.005| **0.575526**|| 
| 100 | 0.741 +/- 0.007 | **0.748** | 0.875±0.005| **0.748158**| |

**DBpedia**

| # Shots | Gzip+k-NN | Gzip+k-NN (Reproduction) |  BERT | BERT (Reproduction) |
|---|---:|---:|---:|---:|
| 5 | 0.622 +/- 0.022  | **0.605** | 0.964 +/- 0.041  | **0.288** |
| 10 | 0.701 +/- 0.021 | **0.695** | 0.979 +/- 0.007  | **0.608** |
| 50 | 0.825 +/- 0.003 | **0.818** | 0.986 +/- 0.002  | **0.987** |
| 100 | 0.857 +/- 0.004 | **0.860** | 0.987 +/- 0.001  | **0.989** |

**SogouNews**

| # Shots | Gzip+k-NN | Gzip+k-NN (Reproduction) |  BERT | BERT (Reproduction) |
|---|---:|---:|---:|---:|
| 5 | 0.649 +/- 0.061  | **0.640** | 0.221 +/- 0.041  | **0.279** |
| 10 | 0.741 +/- 0.017 | **0.679** | 0.226 +/- 0.060 | **0.328** |
| 50 | 0.833 +/- 0.007 | **0.809** | 0.392 +/- 0.276 | **0.501** |
| 100 | 0.867 +/- 0.016 | **0.849** | 0.679 +/- 0.016 | **0.653** |

**For Gzip+k-NN** the results on AG News and DBpedia are particularly close to the original numbers, whereas SogouNews shows a slight drop across shot counts, most visibly at 10 shots.

**POUR BERT ??**

**OOD datasets (5-shot)**

The paper also evaluates the method on out-of-distribution (OOD) datasets using only 5 training examples per class. These experiments were also repeated five times.

| Dataset | Gzip+k-NN | Gzip+k-NN (Reproduction) |  BERT | BERT (Reproduction) |
|---|---:|---:|---:|---:|
| filipino | 0.652 +/- 0.048 | **0.616** |0.409 +/- 0.058 |0.456 ± 0.219|
| kinnews | 0.458 +/- 0.065| **0.470** |0.240 +/- 0.060 | 0.237 ± 0.086 |
| kirnews | 0.541 +/- 0.056 | **0.513** |0.386 +/- 0.099 | 0.291 ± 0.057|
| swahili | 0.627 +/- 0.072| **0.630** |0.396 +/- 0.096 | 0.417 ± 0.109|

**For Gzip+k-NN** : The reproduced average accuracies are within the variability ranges reported in the paper for all four datasets. Although some differences can be observed, the results remain relatively close to the original ones. We therefore consider that the few-shot OOD experiments on Gzip+k-NN were successfully reproduced.

**POUR BERT** :  Because we used a higher number of epochs and a lower batch size for this experiment, we have achieved results close to the paper. We therefore consider that the few-shot OOD experiments on BERT were successfully reproduced.


### Deviations and challenges

 - **Dataset sources**: As mentioned earlier, some datasets were loaded locally by the original source code, without providing any external download links. We therefore had to identify the corresponding datasets online and verify them ourselves, using their names, training and testing set sizes, and number of classes as references.

 - **Python and library compatibility**: The original source code does not explicitly specify the Python version to use. We selected Python 3.9 based on the compatibility requirements of the older dependencies, particularly PyTorch 1.13.1 and TorchText 0.14.1. We also encountered an issue with the AG News loader, which returns IterDataPipe objects that do not support direct indexing. We solved this by converting them into Python lists before passing them to the original code.

 - **Number of trials for full experiments**: The paper does not specify how many trials were performed for the full experiments. We therefore considered repeating these experiments to investigate the possible variability in the results. [Specify here whether the reported values are from one run or the average of three runs.]

 - **BERT parameters**: ***

 - **Large datasets and computational limitations**: We did not perform the complete experiments on YahooAnswers, DBpedia and SogouNews, as the computational time and storage requirements were too high for our available resources. Instead, we conducted pilot experiments to measure the execution time and storage requirements, and used these measurements to estimate the cost of the full experiments. For Gzip + k-NN, we therefore considered running the experiments with the complete training sets but only a random subset of the test examples rather than processing the entire test sets(1000 test samples for SogouNews and 1500 for DBpedia). For BERT, we also did not reproduce the complete experiments on all three datasets. [ Which BERT experiments were actually completed ????]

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

Gzip+kNN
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

BERT
| Variability factor | Possible values | Why it is worth considering |
|--------------------|-----------------|-----------------------------|
| **Training set size** | 5, 10, 50 or 100 examples per class (few-shot), or the complete training set. | The number of training examples can directly affect the classification accuracy. |
| **Test set size** | Complete test set, or a random sample of 1,000 or 2,000 test examples. | The complete test sets of large datasets can require too much computation time. We therefore consider using smaller test samples. |
| **Optimizer** | Adam,  AdamW, SGD| Optimizer can directly affect the accuracy |
| **Batch size** |8,16,32,64,128| Small batch size helps us have high tesing accuracy but it could lead to overfitting and long training time. meanwhile large batch size reduce training time and generalize training but could cause underfitting |
| **Number of epochs** | 5, 10 ,15 ,20| Large number of epochs could lead to higher accuracy but time-consuming|
| **Learning rate** | 1e-6 - 2e-5|  Large learning rate means faster training but the model could miss the optimal point. Meanwhile|
| **Datasets types** | In-distribution or out of ditribution datasets | Training models such as BERT is usually more challenging on out-of-distribution datasets, whereas Gzip+k-NN performs better on them according to the paper.|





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


### Replication executed (optional)

*If you ran a small replication: instructions to execute it, presentation and analysis of
the results, and whether it confirms the results and conclusions of the original study.*

## Conclusion

- *Recap your findings on reproducibility and on the replication protocol.*
- *Discuss the limitations of your work, and what should be done next.*

## AI usage statement

*Steps 1 and 2 are AI-free. From Step 3 on, declare each usage.*

| Tool and model | Used for | What you checked |
|----------------|----------|------------------|
| *...*          | *...*    | *...*            |



