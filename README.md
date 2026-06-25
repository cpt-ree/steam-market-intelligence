# Steam Market Intelligence Platform

A small, deployable ML product that predicts a game's likely Steam owner
tier (Niche / Modest / Established / Hit) and likely review reception
(% positive reviews) from its metadata, with a SHAP explanation for both
predictions.

Trained on the [Steam Games Dataset](https://www.kaggle.com/datasets/artermiloff/steam-games-dataset)
(~90,000 games), filtered to games with at least 10 total reviews
(~53,000 games) so both targets are statistically reliable.

## Architecture

A single FastAPI app serves both the prediction API and the built React
frontend as static files — one process, one Docker image, no
microservices. SQLite logs every prediction made (inputs + outputs) for
auditability; it is not exposed in the UI.