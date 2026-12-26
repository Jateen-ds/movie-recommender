# Movie Recommendation System

A personalized movie recommendation system using collaborative
filtering and Singular Value Decomposition (SVD) on the
Netflix Prize dataset.

Can latent factors improve both star predictions and the five movies a viewer sees? This Python capstone compares a global mean, a viewer–movie bias model and biased matrix factorization (Surprise SVD).

[Read the executed notebook](netflix_recommender.ipynb) · [Netflix Prize dataset on Kaggle](https://www.kaggle.com/datasets/netflix-inc/netflix-prize-data)

## Findings

SVD matched a later favourite for **54 of 500 viewers**, compared with **21** for the bias model. Its rating RMSE fell by 1.32% relative to the bias model. The ranking gain was 6.6 percentage points, but 446 viewers still had no recorded match in their top five.

| Model | RMSE ↓ | MAE ↓ | Hit rate@5 ↑ | Recall@5 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Global mean | 1.0576 | 0.8946 | — | — |
| Viewer + movie bias | 0.9728 | 0.7572 | 4.2% | 0.26% |
| SVD | 0.9599 | 0.7467 | 10.8% | 0.69% |

Rating errors use all warm test ratings. Ranking metrics average over 500 randomly selected viewers out of 9,871 with at least one later favourite. The global mean gives every movie the same score, so it has no ranking result.

![Training rating distribution and movie popularity](training_profile.png)

## Experiment design

- **Data** — Scan all 24,053,764 ratings in the first file. Keep complete within-file histories for viewers whose decimal ID bytes have CRC32 modulo 100 below 5. This yields 1,205,127 ratings from 23,623 viewers.
- **Time split** — Fit on 558,919 ratings before January 2005. Score 253,733 ratings from 2005 where both IDs appeared in training. This covers only 39.3% of future ratings. Cold-start performance remains unknown.
- **Ranking** — Exclude previously rated movies. Score every remaining training movie for each sampled viewer. A later rating of four or five counts as a match.
- **Checks** — The notebook checks sampled scores, missing data, duplicate pairs, time ordering, unseen recommendations and agreement with Surprise predictions.

## Run locally

Use 64-bit Python 3.12. Extract the repository, open a terminal in the project folder and create a virtual environment.

```sh
python -m venv .venv
```

Activate with `.venv\\Scripts\\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS/Linux. Then run

```sh
python -m pip install -r requirements.txt
python -m jupyterlab netflix_recommender.ipynb
```

Create a local `data/` directory and place the extracted `combined_data_1.txt` there before running all cells. Add `data/movie_titles.csv` for movie names and years. Without this optional file the example displays movie IDs. Use your own authorized dataset copy. Raw ratings and title metadata are excluded from this repository.

The sampler still reads the entire file. Increasing `SAMPLE_PERCENT` increases memory usage during parsing and training. The saved findings refer to the default configuration only. No GPU is required.

## Limitations

This is one historical split of explicit ratings from one file. The experiment cannot measure viewing satisfaction, exposure or performance for new viewers. A useful follow-up would repeat the comparison over several cutoffs and report performance by training popularity.

## References

- [Surprise matrix factorization documentation](https://surprise.readthedocs.io/en/stable/matrix_factorization.html)
- [Koren, Bell and Volinsky (2009), Matrix Factorization Techniques for Recommender Systems](https://doi.org/10.1109/MC.2009.263)
