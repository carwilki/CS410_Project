# Tutorial video script: CFPB Complaint Search (Zero-Shot HyDE + BM25 Hybrid Retrieval)

Deck: `presentation/CFPB_HyDE_Search.pptx` (13 slides; this narration is also in each slide's speaker notes). Target length: about 9 min 45 s. Docker timings are measured (docs/DEPLOY.md, DECISIONS DP7–DP9).

| # | Slide | Target |
|---|---|---|
| 1 | Title | 0:20 |
| 2 | Same problem, very different words | 0:40 |
| 3 | Data | 0:35 |
| 4 | Pipeline | 0:50 |
| 5 | HyDE | 0:50 |
| 6 | Hybrid fusion and α | 0:45 |
| 7 | Running it: Docker services | 0:40 |
| 8 | Demo (live) | 3:00 |
| 9 | Evaluation setup | 0:40 |
| 10 | Results | 0:50 |
| 11 | Caveats | 0:40 |
| 12 | Takeaways and future work | 0:25 |
| 13 | References | 0:10 |
| | **Total** | **9:45** |

---

## 1. Title (0:20)

Hi, this is my CS410 project, CFPB Complaint Search: zero-shot HyDE plus BM25 hybrid retrieval over 3.85 million consumer complaint narratives from the CFPB. You describe your situation in plain language, and the system finds real complaints that describe the same situation. I'll show how to run and use it, then how it works and how well it works.

## 2. Same problem, very different words (0:40)

Here is a typical query: "my bank closed my account without notice and kept my deposit." Someone else with the same problem might write "my funds were withheld," which shares almost no keywords with it. That vocabulary mismatch is the first problem. The second is that we have no relevance labels for this domain, so we can't train a retriever; the search has to be zero-shot. The third is scale: millions of narratives, searched in seconds. The users are consumers checking whether others hit the same problem, and analysts or advocates who want to group complaints by situation rather than by keyword.

## 3. Data (0:35)

The data is the public [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/). The export has 17.5 million rows, and 3,851,415 of them have a consumer narrative. Those narratives are the corpus. They're short: the median is 155 tokens. We keep metadata such as product, issue, company and the company's response for display. About 13 thousand narratives are longer than the embedder's 2,048-token window and get truncated. Building the full index takes four to five hours, so the Docker demo ships a prebuilt sample index of 200 thousand documents.

## 4. Pipeline (0:50)

There are two retrievers. On top is the dense path, based on HyDE ([Gao et al. 2023](https://arxiv.org/abs/2212.10496)). A small LLM, Gemma 4 ([Gemma Team 2026](https://arxiv.org/abs/2607.02770)) served by Ollama (the E2B model in the Docker demo), writes five hypothetical complaints for the query. We embed them together with the query using nomic-embed-text v1.5 ([Nussbaum et al. 2025](https://arxiv.org/abs/2402.01613)), average the vectors, and search a Faiss index ([Johnson et al. 2021](https://arxiv.org/abs/1702.08734)). On the bottom is classic BM25 on a Lucene index through Pyserini ([Lin et al. 2021](https://arxiv.org/abs/2102.10073)). Each side returns its top 1,000, and we fuse them into one ranking. In the Docker demo on CPU, BM25 is instant and a HyDE search takes about 12 seconds, almost all of it spent generating text. (For the evaluation numbers we ran the larger E4B model on a GPU over the full index, where HyDE took 5 to 13 seconds.)

## 5. HyDE (0:50)

The idea behind HyDE is to search with a fake document instead of the query. For "credit bureau showing a loan I never applied for," Gemma writes something like: "I recently checked my credit report and noticed a loan listed that I absolutely did not apply for." That reads like a real complaint, so it lands in the right neighborhood of embedding space. Its facts don't need to be correct, because the real corpus supplies the results. We follow Equation 3 of the paper: we average the query vector and the five document vectors, six in total. Generation uses temperature 0.7 with reasoning turned off, and the five requests run concurrently. The Faiss index is an exact inner-product search over all vectors. Every generation is logged, so you can audit exactly what the model wrote.

## 6. Hybrid fusion and α (0:45)

Fusion follows Pyserini's hybrid searcher ([Ma et al. 2021](https://arxiv.org/abs/2104.05740)). We min–max normalize each list, then score each document as α times BM25 plus the dense score. With α at zero you get pure HyDE, and large α means BM25 dominates. The chart shows nDCG@10 across α: it is flat up to 0.7 and falls once BM25 dominates. Five-fold cross-validation picked values between 0 and 0.7, with a median of 0.5, so the default is now 0.5. That is equivalent to a convex combination with lexical weight one third ([Bruch et al. 2024](https://arxiv.org/abs/2210.11934)). To be clear, fusion doesn't measurably beat HyDE alone here. It is a safety net for exact terms like company names.

## 7. Running it: Docker services (0:40)

To run it you need Docker and nothing else. Compose starts four services in order. ollama ([Ollama](https://ollama.com/)) is the model server. models is a one-shot job that pulls the Gemma and nomic weights into ollama. assets is another one-shot job that downloads the prebuilt 200k-document index from a GitHub Release. app is the Textual TUI ([Textual](https://textual.textualize.io/)), served in the browser by textual-serve ([textual-serve](https://github.com/Textualize/textual-serve)) on port 8000. Everything runs on CPU. As an evaluator you run git clone, then docker compose up ([Docker Compose](https://docs.docker.com/compose/)), then open localhost:8000. With everything cached it is up in under two minutes; a real first run builds a 3.3 GB image and downloads about 5 GB of models and index, so allow 10 to 30 minutes.

## 8. Demo (3:00): live segment

Switch from the slide to a terminal and browser. Suggested timing for each step is in brackets.

1. **[0:15] Start.** In the repo folder, run:
   ```bash
   git clone https://github.com/carwilki/CS410_Project && cd CS410_Project
   docker compose up
   ```
   Say: "Compose starts ollama, pulls the models, downloads the sample index, and then starts the app." If the containers are already warm, point at the log lines for each service. First-start time: 107 s with a warm build cache and fast connection; 10–30 min on a true first run.
2. **[0:10] Open** http://localhost:8000 in the browser. Say: "This is the same terminal UI you'd get locally, served over the web. The indexes load in the background, so the UI comes up right away."
3. **[0:20] Search.** Type `my bank closed my account without notice and kept my deposit` and press Enter. Say: "The default mode is hybrid."
4. **[0:20] Status bar.** Point at the status bar above the input. Say: "It shows each stage live, for example 'Generating hypothetical documents (3/5 done)', with elapsed time. On CPU this takes about 12 seconds, about 23 for the very first query; BM25 alone is about a hundredth of a second." When results appear, read one row aloud: rank, score, complaint ID, date, product, issue, company, company response and a snippet.
5. **[0:35] Read and grade.** Type `:open 1` (or click the first result's header). Say: "Here's the full narrative, with my query at the top." Read a sentence of it. Press `3` ("same situation"); the grade is saved as a human grade and the viewer moves to the next result. Grade one or two more with `0`–`3`, then use Left/Right to step back and forth. Press Esc to close. Say: "The scale: 3 is the same situation, 2 a similar situation, 1 related but a different situation, 0 not relevant."
6. **[0:20] `:hyde`.** Type `:hyde`. Say: "These are the five hypothetical complaints Gemma wrote for my query. They're invented, but they use the words real complainants use, and that's why the dense search works."
7. **[0:25] `:mode bm25` vs hybrid.** Type `:mode bm25` and re-run the same query (press Up to recall it, then Enter). Say: "BM25 alone comes back almost instantly. Notice which results match on words rather than on the situation." Then type `:mode hybrid` and re-run to show the difference.
8. **[0:20] `:judge`.** Type `:judge`. Say: "This is an admin feature. An LLM judge with the UMBRELA prompt ([Upadhyay et al. 2024](https://arxiv.org/abs/2406.06519)), grades every result 0 to 3 and shows the grade next to it. The status bar counts progress, for example 'Judging 10 results (4/10 done)'." Say: "In the evaluation the judge was Gemma 4 26B; in this Docker stack it defaults to the small gemma4:e2b on CPU, and the 26B judge is the opt-in judge26b profile."
9. **[0:15] `:review`.** Type `:review`. Say: "Every search is saved with its settings, results and both kinds of ratings, in a SQLite file, so you can compare human and LLM grades later." (`:rate N G` does the same as the viewer keys from the command line, e.g. `:rate 2 1`.)
10. **[0:20] Ctrl+S settings.** Press Ctrl+S. Say: "Settings for this session: mode, top-n, the fusion α and normalization. You can drag α toward BM25 and watch the ranking change." Close it. Mention `:k 20` for more results, `:help` for the command list, and Ctrl+Q to quit.

Back to the slides.

## 9. Evaluation setup (0:40)

To evaluate, I wrote 30 queries of varying length and ran all three modes. I pooled each mode's top 20, TREC-style ([Voorhees 2000](https://doi.org/10.1016/S0306-4573(00)00010-8)), which gives 1,225 query-document pairs. Interestingly, BM25 and HyDE shared only 0.37 documents per query in their top 20, so they find very different things. An LLM judge, Gemma 4 26B with the UMBRELA prompt reworded to "describes the same situation" (the v8 prompt), graded every pair from 0 to 3. The runs used the old hybrid α of 0.1. To check the judge, I graded 100 randomly sampled pairs myself without seeing the mode or the judge's grade. The metrics are nDCG@10 ([Järvelin & Kekäläinen 2002](https://doi.org/10.1145/582415.582418)) and P@10, with bootstrap confidence intervals ([Efron & Tibshirani 1993](https://doi.org/10.1007/978-1-4899-4541-9)) and paired tests ([Smucker et al. 2007](https://doi.org/10.1145/1321440.1321528)).

## 10. Results (0:50)

With the LLM judge, HyDE scores 0.943 nDCG@10 and BM25 0.871. That gain of 0.072 is significant, p equals 0.001. Hybrid at the old α of 0.1 is essentially identical to HyDE, and the tuned α of 0.5 reaches 0.946. The stronger evidence is on the right, because it doesn't depend on the judge. My blind human grades give an unbiased estimate of precision at 20. For BM25 it is 0.51: about half the results describe a similar situation. For HyDE and hybrid it is 0.89, and two thirds of results are judged the *same* situation, versus 18 percent for BM25. The confidence intervals don't overlap.

## 11. Caveats (0:40)

Some caveats. The judge agrees with me only fairly: weighted kappa 0.34 ([Cohen 1960](https://doi.org/10.1177/001316446002000104)). It is lenient, marking 94 percent of pairs relevant against my 71. LLM judges need this kind of check ([Faggioli et al. 2023](https://doi.org/10.1145/3578337.3605136)). A stricter structured judge even flips the sign of HyDE minus BM25 to −0.026, although that difference isn't significant. So I trust the human P@20 more than the judge-based nDCG. P@10 sits near the ceiling for every mode and can't separate them. Finally, there are only 30 queries, I am the only human grader, and α was tuned on the same queries, which is why I report the cross-validated number.

## 12. Takeaways and future work (0:25)

To sum up: zero-shot HyDE works on consumer complaints. It raises the share of relevant results from about half with BM25 to nearly nine in ten, needs no training data, and fusion keeps that quality while adding a lexical safety net. Next steps are more queries and graders, a judge calibrated on human grades, faster CPU search with an approximate index, and collapsing duplicate narratives.

## 13. References (0:10)

The full references are on this slide and in docs/REFERENCES.md in the repo. Thanks for watching.

---

## References

- Bruch, S., Gai, S., Ingber, A. 2024. An Analysis of Fusion Functions for Hybrid Retrieval. *ACM TOIS* 42(1). https://doi.org/10.1145/3596512 (arXiv: https://arxiv.org/abs/2210.11934)
- Cohen, J. 1960. A Coefficient of Agreement for Nominal Scales. *Educational and Psychological Measurement* 20(1). https://doi.org/10.1177/001316446002000104
- Consumer Financial Protection Bureau. Consumer Complaint Database. https://www.consumerfinance.gov/data-research/consumer-complaints/ (accessed 2026-12-06)
- Docker Inc. Docker Compose. https://docs.docker.com/compose/ (accessed 2026-12-06)
- Efron, B., Tibshirani, R. J. 1993. *An Introduction to the Bootstrap*. Springer. https://doi.org/10.1007/978-1-4899-4541-9
- Faggioli, G., et al. 2023. Perspectives on Large Language Models for Relevance Judgment. *ICTIR 2023*. https://doi.org/10.1145/3578337.3605136
- Gao, L., Ma, X., Lin, J., Callan, J. 2023. Precise Zero-Shot Dense Retrieval without Relevance Labels. *ACL 2023*. https://aclanthology.org/2023.acl-long.99/ (arXiv: https://arxiv.org/abs/2212.10496)
- Gemma Team. 2026. Gemma 4 Technical Report. arXiv:2607.02770. https://arxiv.org/abs/2607.02770
- Järvelin, K., Kekäläinen, J. 2002. Cumulated Gain-Based Evaluation of IR Techniques. *ACM TOIS* 20(4). https://doi.org/10.1145/582415.582418
- Johnson, J., Douze, M., Jégou, H. 2021. Billion-Scale Similarity Search with GPUs. *IEEE Transactions on Big Data* 7(3). https://doi.org/10.1109/TBDATA.2019.2921572 (arXiv: https://arxiv.org/abs/1702.08734)
- Lin, J., Ma, X., Lin, S.-C., Yang, J.-H., Pradeep, R., Nogueira, R. 2021. Pyserini: A Python Toolkit for Reproducible Information Retrieval Research with Sparse and Dense Representations. *SIGIR 2021*. https://doi.org/10.1145/3404835.3463238 (arXiv: https://arxiv.org/abs/2102.10073)
- Ma, X., Sun, K., Pradeep, R., Lin, J. 2021. A Replication Study of Dense Passage Retriever. arXiv:2104.05740. https://arxiv.org/abs/2104.05740
- Nussbaum, Z., Morris, J. X., Mulyar, A., Duderstadt, B. 2025. Nomic Embed: Training a Reproducible Long Context Text Embedder. *TMLR*. https://openreview.net/forum?id=IPmzyQSiQE (arXiv: https://arxiv.org/abs/2402.01613)
- Ollama. https://ollama.com/ (accessed 2026-12-06)
- Smucker, M. D., Allan, J., Carterette, B. 2007. A Comparison of Statistical Significance Tests for Information Retrieval Evaluation. *CIKM 2007*. https://doi.org/10.1145/1321440.1321528
- Textualize. Textual. https://textual.textualize.io/ ; textual-serve. https://github.com/Textualize/textual-serve (accessed 2026-12-06)
- Upadhyay, S., Pradeep, R., Thakur, N., Craswell, N., Lin, J. 2024. UMBRELA: UMbrela is the (Open-Source Reproduction of the) Bing RELevance Assessor. arXiv:2406.06519. https://arxiv.org/abs/2406.06519
- Voorhees, E. M. 2000. Variations in Relevance Judgments and the Measurement of Retrieval Effectiveness. *Information Processing & Management* 36(5). https://doi.org/10.1016/S0306-4573(00)00010-8
