# Movie Recommendation System

Can latent factors improve both star predictions and the five movies a viewer sees? This Python capstone compares a global mean, a viewer–movie bias model and biased matrix factorization (Surprise SVD).

[Read the executed notebook](movie_recommender.ipynb) · [Netflix Prize dataset on Kaggle](https://www.kaggle.com/datasets/netflix-inc/netflix-prize-data)

## Findings

SVD recommended at least one later favourite to **71 of 500 viewers**. The bias model did so for **29 of 500**. That puts SVD ahead by 8.4 percentage points in hit rate. Its rating RMSE was 1.71% lower than the bias model’s.

For 429 viewers, none of the five SVD recommendations matched a later recorded favourite. A viewer may never have seen a recommended movie, so a miss alone tells us little about whether they would like it.

| Model | RMSE ↓ | MAE ↓ | Hit rate@5 ↑ | Recall@5 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Global mean | 1.0608 | 0.8974 | — | — |
| Viewer + movie bias | 0.9747 | 0.7568 | 5.8% | 0.30% |
| SVD | 0.9580 | 0.7415 | 14.2% | 1.15% |

Rating errors use all warm test ratings. Ranking metrics average over 500 randomly selected viewers out of 39,806 with at least one later favourite. The global mean gives every movie the same score, so it has no ranking result.

![Training rating distribution and movie popularity](training_profile.png)

## Experiment design

- **Sample** — Scan 24,053,764 ratings in `combined_data_1.txt`. Select about 20% of viewers using a stable hash of each viewer ID (CRC32 modulo 100 below 20). Keep their full histories in this file. That gives 4,818,911 ratings (20.03%) from 94,442 viewers across 4,499 movies.
- **Training** — Fit the models on 2,280,582 ratings recorded before 1 January 2005. The training set contains 51,245 viewers and 3,895 movies.
- **Testing** — Of 2,538,329 later ratings, 1,035,187 (40.8%) have both a viewer and a movie seen in training. Evaluate on these ratings only. The other 1,503,142 fall outside this warm-start test.
- **Ranking** — Exclude previously rated movies. Score every remaining training movie for each sampled viewer. A later rating of four or five counts as a match.
- **Checks** — The notebook checks sampled scores, missing data, duplicate pairs, time ordering, unseen recommendations and agreement with Surprise predictions.

## Run locally

Use 64-bit Python 3.12. Extract the repository, open a terminal in the project folder and create a virtual environment.

```sh
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS/Linux. Then run

```sh
python -m pip install -r requirements.txt
python -m jupyterlab movie_recommender.ipynb
```

Create a local `data/` directory and place the extracted `combined_data_1.txt` there before running all cells. Add `data/movie_titles.csv` for movie names and years. Without this optional file the example displays movie IDs. Use your own authorized dataset copy. Raw ratings and title metadata are excluded from this repository.

The sampler still reads the entire file. Increasing `SAMPLE_PERCENT` increases memory usage during parsing and training. The saved findings refer to the default configuration only. No GPU is required.

## Limitations

This is one historical split of explicit ratings from one file. The experiment cannot measure viewing satisfaction, exposure or performance for new viewers. A useful follow-up would repeat the comparison over several cutoffs and report performance by training popularity.

## References

- [Surprise matrix factorization documentation](https://surprise.readthedocs.io/en/stable/matrix_factorization.html)
- [Koren, Bell and Volinsky (2009), Matrix Factorization Techniques for Recommender Systems](https://doi.org/10.1109/MC.2009.263)
