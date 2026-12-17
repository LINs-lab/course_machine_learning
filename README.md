# Machine Learning — Fall 2026

Lecture slides, labs, and projects for the Machine Learning course at Westlake University.

## Course information

- **Instructor:** [Tao Lin](https://lins-lab.github.io/)
- **Lectures:** Tuesday, 13:30–14:15, 14:20–15:05, and 15:10–15:55
- **Exercise sessions:** Thursday, 08:00–09:35
- **Location:** YunGu campus, E13-103
- **Canvas:** [Course page](https://canvas.westlake.edu.cn/courses/2063)
- **Course policies and assessment:** [Course information sheet](lectures/course_info_sheet.pdf)

## Materials

- [Lecture schedule and slides](#lectures)
- [Exercise schedule and labs](#exercises)
- [Lecture review notes](reviews/)
- [Project 1: description](projects/project1/project1_description.pdf), [starter files and data](projects/project1/), [public tests](projects/project1/grading_tests/README.md)
- [Project 2 — Auto-Research Challenge: description](projects/project2/project2_description.pdf), [code and setup guide](projects/project2/code/README.md)
- [Combined lecture notes (Lectures 02–08 and 10–12)](reviews/lecture-notes.pdf)
- Fall 2026 sample exam — [Questions](sample_exam/exam.pdf) · [Worked solutions](sample_exam/exam_solutions.pdf)
- [Fall 2025 exam](sample_exam/exam_2025_fall.pdf)
- [Lab report template](labs/report_template/)
- [Python setup guide](labs/lab02/python_setup_tutorial.md) and [NumPy primer](labs/lab02/npprimer.ipynb)
- [Lecture 2 interactive exercises](lectures/week02/interactive/README.md)

## Assessment

| Component | Weight | Deadline |
| --- | --- | --- |
| Graded assignments | 20% | See the exercise schedule below |
| Project 1 (individual) | 10% | Oct. 22, 23:59 |
| Project 2 — Auto-Research Challenge (individual) | 30% | Dec. 24, 23:59 |
| Final exam | 40% | See Canvas for exam arrangements |

Project deadlines are in Beijing time (UTC+8). See the [course information sheet](lectures/course_info_sheet.pdf) and project descriptions for assessment and submission requirements.

## Lectures

Links point to published materials. Future topics are tentative. Reading copies, where available, show complete slides without incremental reveals.

| Date | Lecture | Topics | Materials |
| --- | --- | --- | --- |
| Sep. 01 | 0 & 1 · Foundations of Data Science | Course logistics; introduction to ML; linear algebra and probability review | [Lecture 0](lectures/week01/lecture00.pdf) · [Lecture 1](lectures/week01/lecture01.pdf) |
| Sep. 08 | 2 · Linear Models for Regression | Linear models, residuals and losses, gradient descent, least squares, and numerical stability | [Slides](lectures/week02/lecture02.pdf) · [Interactive exercises](lectures/week02/interactive/README.md) |
| Sep. 15 | 3 · Linear Models for Regression | Least squares; maximum likelihood; overfitting and underfitting; ridge regression and Lasso | [Slides](lectures/week03/lecture03.pdf) |
| Sep. 22 | 4 · Generalization and Model Selection | Generalization; bias–variance decomposition; double descent; model selection and validation | [Slides](lectures/week04/lecture04.pdf) |
| Sep. 29 | 5 · Linear Models for Classification | From bias–variance to classification; logistic regression and its optimization | [Slides](lectures/week05/lecture05.pdf) |
| Oct. 13 | 6 · Generalized Linear Models | Exponential family and generalized linear models | [Slides](lectures/week06/lecture06.pdf) |
| Oct. 20 | 7 · Generative Learning Algorithms | Discriminative and generative models; GDA, LDA, Naïve Bayes, and logistic regression | [Slides](lectures/week07/lecture07.pdf) |
| Oct. 27 | 8 · Unsupervised Learning and Mixture Models | GDA and Naïve Bayes recap; K-means; Gaussian mixtures; EM | [Full slides](lectures/week08/lecture8a.pdf) · [EM-focused version](lectures/week08/lecture8b.pdf) |
| Nov. 03 | 9 · Nonparametric Prediction | K-nearest neighbors; decision trees; bagging and random forests | [Slides](lectures/week09/lecture9.pdf) |
| Nov. 10 | 10 · Kernel Methods and SVMs | Maximum-margin classification; soft-margin SVM; duality; KKT conditions; kernels | [Slides](lectures/week10/lecture10.pdf) |
| Nov. 17 | 11 · Neural Networks: Structure and Representation | Learned features; forward computation; XOR; ReLU constructions; function approximation and depth | [Slides](lectures/week11/lecture11.pdf) · [Reading copy](lectures/week11/lecture11-handout.pdf) |
| Nov. 24 | 12 · Learning Neural Networks | Backpropagation; activations; CNNs; recurrent networks and gated memory; attention and Transformers | [Slides](lectures/week12/lecture12.pdf) · [Reading copy](lectures/week12/lecture12-handout.pdf) |
| Dec. 01 | 13 · Optimization for Deep Learning | Stochastic and mini-batch gradient descent; momentum; adaptive optimizers; AdamW; Lookahead; SAM; Muon | [Slides](lectures/week13/lecture13.pdf) |
| Dec. 08 | 14 · Beyond Supervised Learning | Zero-shot and few-shot learning (planned) | To be published |
| Dec. 15 | 15 · Self-Supervised Learning and LLMs | Self-supervised learning; large language models (planned) | To be published |
| Dec. 22 | Recitation | Course review | To be published |

Lecture 8's EM-focused version repeats the EM section of the full slides; start with the full slides.

## Exercises

Lab links open folders containing the available handouts, notebooks, and supporting files. Lab numbers follow the material folders and are not consecutive in teaching order. Future sessions are tentative.

| Date | Session | Releases and deadlines |
| --- | --- | --- |
| Sep. 03 | [Lab 1: Mathematical foundations](labs/lab01/) **(graded)** | |
| Sep. 10 | [Lab 2: Python, NumPy, and PyTorch](labs/lab02/) | Lab 1 due; Project 1 released |
| Sep. 17 | [Lab 3: Linear regression](labs/lab03/) | |
| Sep. 24 | [Lab 4: Generalization and model selection](labs/lab04/) **(graded)** | |
| Oct. 08 | [Lab 5: Classification](labs/lab05/) | Lab 4 due |
| Oct. 15 | Project 1 Q&A | |
| Oct. 22 | Project 1 Q&A | **Project 1 due**; Project 2 released |
| Oct. 29 | [Lab 8: Mixture models and EM](labs/lab08/) | |
| Nov. 05 | [Lab 7: Nonparametric methods](labs/lab07/) | |
| Nov. 12 | [Lab 6: Support vector machines](labs/lab06/) **(graded)** | |
| Nov. 19 | [Lab 9: Neural networks](labs/lab09/) | Lab 6 due |
| Nov. 26 | [Lab 10: Neural network training and CNNs](labs/lab10/) **(graded)** | |
| Dec. 03 | Lab 11 **(graded; to be published)** | Lab 10 due |
| Dec. 10 | Lab 11 follow-up | Lab 11 due |
| Dec. 17 | Lab 12 (to be published); Project 2 Q&A | |
| Dec. 24 | Project 2 Q&A | **Project 2 due** |
