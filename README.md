\documentclass[10pt,twocolumn]{article}
\usepackage[margin=0.7in, top=0.65in, bottom=0.65in]{geometry}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{amsmath}
\usepackage{float}
\usepackage{caption}
\usepackage{times}
\usepackage{titlesec}
\usepackage{parskip}
\usepackage{pdfpages}
\usepackage{url}


\titlespacing{\section}{0pt}{5pt}{2pt}
\titlespacing{\subsection}{0pt}{3pt}{1pt}
\setlength{\parskip}{2pt}
\setlength{\abovecaptionskip}{3pt}
\setlength{\belowcaptionskip}{1pt}
\captionsetup{font=small}

\title{\textbf{TPC\textsubscript{RP} on CIFAR-10: Active Learning 
on a Budget}}
\author{Kanaan Al-Shaif \quad K24055604 \quad }
\date{\small \textbf{GitHub:} 
\url{https://github.com/KanaanMS/ML-CW2}}


\begin{document}

\maketitle
\thispagestyle{empty}

\section{Introduction}

Labeling data is one of the most expensive parts of building machine learning systems in practice. In many real world domains like medical imaging or satellite analysis, annotation requires significant expert knowledge and time, making it impossible to label everything. Active learning addresses this directly by asking: given a fixed budget of labels, which specific examples should be annotated to achieve high accuracy from the model.

\textit{For context : the low budget regime 
typically refers to having around 1 to 10 labeled examples per 
class, which in CIFAR-10 means somewhere between 10 and 100 
total labels out of 50,000 images. The high budget regime on 
the other hand assumes hundreds or thousands of labeled examples 
where the model has seen enough data to produce meaningful 
uncertainty estimates and decision boundaries.}

The classical answer to this question has been uncertainty sampling, in which you prioritize examples on which the model is most uncertain. The reasoning is that these examples sit near decision boundaries and carry the most information. Hacohen et al. (2022) challenge this assumption in a meaningful way. They show that uncertainty sampling only works when the budget is already large enough for the model to produce reliable predictions. In the low budget regime, where you can only afford a very small number of labels, uncertainty estimates are essentially noise because the model has not learned anything useful yet. In this setting, uncertainty sampling performs no better than picking randomly.

What actually works in the low budget regime, the authors argue, is selecting typical and representative examples, those that sit in the densest regions of the feature space and best cover the overall data distribution. The intuition is straightforward: if you can only label 50 images out of 50,000, each label should represent as much of the data as possible rather than covering rare edge cases. This insight is supported by a formal mixture model analysis showing that the transition between typicality-based and uncertainty-based selection is provably optimal depending on the budget size. To put this into practice, the authors propose TypiClust, and specifically TPC\textsubscript{RP}, which uses self supervised representation learning combined with clustering and typicality scoring to select labeled examples without any access to ground truth labels during selection.

\section{Methodology}

TPC\textsubscript{RP} operates in three steps and none of them require class labels until the very final supervised training stage.

\textbf{Step 1: Representation Learning via SimCLR.}
Raw pixel values are a poor basis for clustering since two photos of the same object from slightly different angles look completely different at the pixel level. SimCLR solves this by training a ResNet18 backbone on all 50,000 unlabeled CIFAR-10 images using a contrastive objective. For each image, two randomly augmented views are created using random cropping, color jittering, horizontal flipping and grayscaling. The NT-Xent loss then pulls embeddings of the same image together while pushing different images apart, forcing the network to encode semantic content rather than surface level appearance. The backbone is modified for CIFAR-10's 32x32 resolution by replacing the 7x7 stride-2 first convolution with a 3x3 stride-1 convolution and removing max pooling to avoid collapsing spatial resolution too early. After training, 512 dimensional L2-normalized embeddings are extracted from the penultimate layer as the feature representation for each image.

\textbf{Step 2: K-Means Clustering for Diversity.}
K-Means is applied to the embeddings to partition all training images into $B$ clusters where $B$ is the labeling budget. This step is necessary because typical examples in a dataset naturally cluster together in the feature space. Without enforcing diversity, the selection would keep picking very similar images from the same dense region. By selecting one example per cluster, the method ensures the final labeled set spans meaningfully different parts of the data distribution.

\textbf{Step 3: Typicality Based Selection.}
Within each cluster, a typicality score is computed for every point using Equation 4 from the paper:

\begin{equation}
\text{Typicality}(x) = \left( \frac{1}{K} \sum_{x_i \in \text{K-NN}(x)} \|x - x_i\|_2 \right)^{-1}
\end{equation}

where $K{=}20$ nearest neighbors are used. A high typicality score means the point sits in a dense, crowded region with many close neighbors, making it a central and representative example of that part of the distribution. The most typical point from each cluster is selected, producing a final labeled set of size $B$ that is both diverse across the data and representative within each region.

\section{Results}

The implementation was evaluated on CIFAR-10 with a labeling budget of $B{=}50$ examples, roughly 5 per class, placing it firmly in the low budget regime. SimCLR was trained for 400 epochs using SGD with momentum 0.9, a cosine learning rate schedule starting at 0.2, and batch size 256. After selection, a fresh ResNet18 classifier was trained for 300 epochs on the 50 selected examples and compared against a random selection baseline of the same size.

\begin{table}[H]
\centering
\caption{Test accuracy on CIFAR-10, Budget = 50}
\label{tab:results}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lccc}
\toprule
\textbf{Method} & \textbf{Final Acc. (\%)} & \textbf{Mean Acc. (\%)} & \textbf{Std (\%)} \\
\midrule
Random          & 22.55 & 21.73 & 1.63 \\
TPC\textsubscript{RP} & 27.73 & 25.98 & 0.94 \\
\midrule
\textit{Improvement} & \textit{+5.18} & \textit{+4.25} & \\
\bottomrule
\end{tabular}}
\end{table}

TPC\textsubscript{RP} achieves 27.73\% test accuracy compared to 22.55\% for random selection, an improvement of 5.18 percentage points. This is consistent with the paper's findings for the fully supervised low budget framework on CIFAR-10. The absolute accuracy values are somewhat lower than the paper's reported numbers, which is expected since our SimCLR training was limited to 400 epochs with a batch size of 256 due to 6GB of GPU memory, compared with the 500 epochs used in the paper.

\section{Plots}

\begin{figure}[H]
    \centering
    \includegraphics[width=\linewidth]{simclr_loss.png}
    \caption{SimCLR NT-Xent training loss over 400 epochs. The sharp drop followed by a steady, gradual decline confirms that the backbone converged properly and learned meaningful semantic representations.}
    \label{fig:loss}
\end{figure}

\begin{figure}[H]
    \centering
    \includegraphics[width=\linewidth]{tpcrp_results.png}
    \caption{Left: Test accuracy over 300 supervised training epochs. TPC\textsubscript{RP} pulls ahead of random from around epoch 40 and maintains a consistent lead throughout training. Right: Final accuracy comparison showing a clear 5.18 percentage point gain over random selection.}
    \label{fig:results}
\end{figure}

\begin{figure}[H]
    \centering
    \includegraphics[width=\linewidth]{class_distribution.png}
    \caption{Class distribution of the 50 examples selected by TPC\textsubscript{RP}.}
    \label{fig:dist}
\end{figure}

\textit{It is worth noting that the per class counts range from 
3 to 7 rather than exactly 5 because K-Means clusters based 
purely on geometric proximity in the feature space with no 
knowledge of class boundaries, so some classes 
naturally spread in the  embedding space.}

\section{Statistical Analysis}

To go beyond just the final checkpoint, statistics were computed over the stabilized training window from epoch 160 to epoch 300, reported alongside final accuracies in Table \ref{tab:results}. TPC\textsubscript{RP} maintains a mean accuracy of 25.98\% versus 21.73\% for random selection across this window, a consistent 4.25 point gap that rules out the final result being a one off lucky snapshot.

The difference in standard deviation is also worth noting. TPC\textsubscript{RP} achieves a standard deviation of only 0.94\% compared to 1.63\% for random selection, indicating significantly more stable training throughout. In a low-budget setting with only 50 examples, random selection risks including redundant or unrepresentative examples from the same region of the distribution, which leads to noisier training. TPC\textsubscript{RP}'s structured selection reduces this risk by ensuring each example comes from a different cluster and is the most central point within it, making the training set as informationally diverse and stable as possible.

\section{Conclusion}

This work implemented and evaluated TPC\textsubscript{RP} on CIFAR-10 in the low budget active learning setting. The results clearly support the paper's central claim: with only 50 labeled examples out of 50,000, choosing which examples to label matters a great deal, and typicality based selection is a meaningfully better strategy than random selection. TPC\textsubscript{RP} achieved 27.73\% test accuracy versus 22.55\% for random, a gain of 5.18 percentage points with more stable training throughout.

One of the more interesting findings is visible in the class distribution plot. The selection process has no knowledge of class labels at any point, yet it naturally produces an approximately balanced set across all 10 classes. This happens because SimCLR organizes the feature space by semantic content, so the clusters K-Means finds roughly correspond to the underlying class structure even without any supervision. The broader takeaway is that choosing which data to label deserves as much attention as choosing the model architecture itself.

Future work could explore running the same experiment at even 
smaller budgets of 10 or 20 labeled examples to see how far 
TPC\textsubscript{RP}'s advantage holds before the embeddings 
become too noisy to cluster meaningfully. It would also be 
interesting to test whether training SimCLR for the full 500 
epochs as done in the paper further widens the gap over random 
selection, or whether alternative self supervised methods like 
BYOL or MoCo produce better organized feature spaces that lead 
to cleaner clusters and stronger typicality estimates.


\newpage
\section{Algorithm Modification}

\subsection{Proposed Modification and Justification}

The original TPC\textsubscript{RP} requires $B$ to be hardcoded 
manually with no principled way to choose the right value for a 
given dataset. Setting it too low starves the classifier of 
examples while setting it too high risks moving out of the low 
budget regime where TPC\textsubscript{RP}'s advantage is 
strongest. We propose replacing it with automatic budget selection 
using the silhouette score of K-Means clustering, which measures 
how genuinely distinct the clusters are in the embedding space. 
The $B$ that maximizes silhouette represents the natural number of 
distinct regions in the data without any manual tuning. A floor 
constraint ensures the budget never falls below the minimum needed 
for the classifier to learn meaningfully:

\begin{equation}
B^* = \arg\max_{B \in [B_{\min}, B_{\max}]} \text{Silhouette}(B)
\end{equation}

where $B_{\min} = n\_classes \times 5 = 50$, guaranteeing at 
least 5 examples per class regardless of what the silhouette 
suggests. This is more principled than the elbow method which only 
looks at inertia and is inherently biased toward smaller values. 
The modification removes the only truly arbitrary parameter in the 
original pipeline and replaces it with a data driven decision 
grounded in the geometry of the embedding space itself.

Two other modifications were explored before arriving at this. 
Cosine distance was tested in the typicality scoring step since L2 
normalized embeddings sit on a unit hypersphere where angular 
distance is geometrically more appropriate than Euclidean. This 
gave 27.65\%, essentially no change from the original 27.73\%, 
suggesting the normalized embeddings are already indifferent to 
the choice of metric. Test time augmentation was also tried by 
averaging embeddings across 5 augmented views per image for more 
stable representations. This gave 25.08\%, actually worse than the 
original. With only 400 SimCLR epochs the backbone is not fully 
converged, so averaging multiple augmented views of an unstable 
model introduces more noise than it removes. Both results pointed 
toward budget size being the real bottleneck rather than the 
selection mechanism itself, which directly motivated the silhouette 
based approach.

\subsection{Evaluation}

\begin{table}[H]
\centering
\caption{Original vs Modified TPC\textsubscript{RP} on CIFAR-10}
\label{tab:mod_results}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lccc}
\toprule
\textbf{Method} & \textbf{Budget} & 
\textbf{TPC\textsubscript{RP} (\%)} & \textbf{Random (\%)} \\
\midrule
Original        & 50 & 27.73 & 22.55 \\
Modified (Ours) & 80 & 31.07 & 27.18 \\
\midrule
\textit{Improvement} & & \textit{+3.34} & \\
\bottomrule
\end{tabular}}
\end{table}

The silhouette method selected $B^*{=}80$, corresponding to 8 
labeled examples per class, which remains firmly within the low 
budget regime as defined by the paper. Accuracy improved to 
31.07\%, a gain of 3.34 percentage points over the original. 
Random selection also improved with the larger budget, which is 
exactly what the paper predicts: the advantage of typicality based 
selection narrows as budget grows since random naturally achieves 
better data coverage with more examples. The narrowing gap is 
therefore not a weakness of the modification but a direct 
confirmation of the paper's own theoretical predictions about how 
active learning behaves across different budget sizes.

\begin{figure}[H]
    \centering
    \includegraphics[width=\linewidth]{optimal_budget.png}
    \caption{Silhouette score vs budget $B$. The peak at $B{=}80$ 
    shows where K-Means clusters are most genuinely distinct in 
    the embedding space, making it the automatically selected 
    optimal budget for TPC\textsubscript{RP} on CIFAR-10.}
    \label{fig:silhouette}
\end{figure}

\subsection{Tradeoffs and Reflection}

The main cost of this modification is computational since finding 
optimal $B$ requires fitting K-Means multiple times across the 
search range, adding several minutes to the pipeline. It also 
introduces $B_{\min}$ and $B_{\max}$ as new parameters, though 
both are more interpretable than a raw budget number since they 
map directly to minimum class coverage and a maximum ceiling 
respectively. A deeper limitation is that silhouette optimizes 
cluster separability in the embedding space rather than downstream 
classification accuracy directly, and the two do not always align 
perfectly, particularly when SimCLR has not fully converged. With 
the full 500 epochs as used in the paper, the embedding space 
would be better organized and the silhouette score would likely be 
a more reliable proxy for classification performance.

Overall the modification achieves its intended goal. Removing the 
arbitrary hardcoded $B$ and letting the embedding geometry guide 
the choice produced improvement 
in accuracy while keeping the experiment in the low budget regime. 

Future work could explore using a small validation set to pick $B$ 
based on actual classification performance rather than silhouette 
as a proxy, which would make the budget selection even more 
directly aligned with the downstream task.


\newpage
\section*{Modified Algorithm Implementation}

The modification introduced to TPC\textsubscript{RP} replaces the 
hardcoded budget parameter $B$ with an automatic selection 
mechanism using the silhouette score. The \texttt{find\_optimal\_budget} 
function searches over budget values from $B_{\min}{=}50$ to 
$B_{\max}{=}150$, fits K-Means for each value, and selects the $B$ 
that produces the most genuinely distinct clusters. The single line 
\texttt{BUDGET = 50} in the original is replaced with 
\texttt{BUDGET = find\_optimal\_budget(embeddings)}, and the rest 
of the pipeline runs identically.

\begin{verbatim}
def find_optimal_budget(embeddings, n_classes=10, 
                        min_per_class=5, max_b=150, step=10):
    from sklearn.metrics import silhouette_score

    min_b       = n_classes * min_per_class  # floor = 50
    budgets     = list(range(min_b, max_b + 1, step))
    scores      = []
    sample_size = min(5000, len(embeddings))
    sample_idx  = np.random.choice(len(embeddings), 
                                   sample_size, replace=False)
    sample_embs = embeddings[sample_idx]

    for b in budgets:
        km = MiniBatchKMeans(n_clusters=b, random_state=SEED,
                             batch_size=2048, n_init=5)
        km.fit(embeddings)
        sample_labels = km.predict(sample_embs)
        score = silhouette_score(sample_embs, sample_labels,
                                 metric='euclidean',
                                 sample_size=2000)
        scores.append(score)

    best_idx  = np.argmax(scores)
    optimal_b = budgets[best_idx]
    print(f"Optimal budget selected: B = {optimal_b}")
    return optimal_b

# Original line (replaced):
# BUDGET = 50

# Modified line:
BUDGET = find_optimal_budget(embeddings, n_classes=10,
                              min_per_class=5,
                              max_b=150, step=10)
\end{verbatim}

\section*{Original Algorithm Implementation}
The original TPC\textsubscript{RP} implementation with hardcoded 
$B{=}50$ is included below.


\section*{Modified Algorithm Implementation (Full Notebook)}
The complete modified notebook with automatic budget selection 
is included below.

\newpage
\section*{Appendix A: Original Implementation}
\includepdf[pages=-]{TPC_RP_CIFAR10.ipynb - Colab.pdf}


\newpage
\section*{Appendix B: Modified Implementation}
\includepdf[pages=-]{TPC_RP_CIFAR10 (Modified).ipynb - Colab.pdf}
\end{document}
