# Avalanche Risk Forecasting

A physics-informed neural network (PINN) that estimates the risk of wet-snow avalanches
from weather, terrain and satellite data. Every input is something an app can look up for
any point on a map.

**Live demo:** [apps.leonzhao.dev/avalanche](https://apps.leonzhao.dev/avalanche/) (always on, no cold start)

Featured in context at [leonzhao.dev/ai/avalanche](https://leonzhao.dev/ai/avalanche/).

![Avalanche Risk Assessment](docs/screenshot.png)

## The approach

PyTorch training using data from Swiss weather stations. Training code can be found in [`notebooks/training.ipynb`](notebooks/training.ipynb) including its outputs.

### Inputs

| Source | Inputs | What they describe |
|---|---|---|
| Open-Meteo (ECMWF) | 25 | Temperature, melting degree days, precipitation, fresh snowfall, snow depth, radiation, clouds and winds |
| Copernicus elevation model | 6 | Topography parameters like altitude, gradient, relief and orientation |
| NASA MODIS | 11 | Snow extent, albedo and skin temperature |
| ESA Sentinel-1 radar | 3 | Presence of wet snow at the location of the weather station |

### Labels

Avalanche information is taken from WSL/SLF wet snow avalanches dataset available on EnviDat. The dataset consists of 314 days during 14 winters with 90 of them being avalanche days.

### Physics

While training additional 41 variables for the snowpack (water content, snow height, heat fluxes ...) are predicted from the same dataset which are used only as target and not as input for the final model.

The physics loss enforces the following rules on these predictions:

- **Outgoing longwave radiation** needs to be consistent with the snow surface temperature (Stefan-Boltzmann law)
- **Energy balance** on the surface. For cold snow this value should be near zero. For snow at melting point it may be positive but not negative.

The overall loss function is: `L = L_avalanche + 0.3 * L_snowpack + 0.1 * L_physics`

### Some design decisions

- **Better to have a false alert than to miss an avalanche**. Both avalanche and non avalanche cases have the same importance during training. Only synthetic avalanche cases are added through SMOTE to the training dataset.
- **Satellite images can be absent**. In 1 of 5 training samples either the MODIS or radar image is hidden on purpose. Two additional inputs indicate if an image is present.
- Five different small networks are trained and their output is averaged.

## Evaluation

- **Leave one winter out**. The training is done 14 times leaving out one winter at a time which will then be predicted by a model which did not see this winter.
- **Daily evaluation**. Since the label is given once per day for the entire area the station results are averaged for each day.
- **Using thresholds from other winters**. The notebook also shows the performance using a threshold selected on the other 13 winters.
- Three other models (decision tree, logistic regression and normal neural network) were also trained and tested similarly.

Results are shown in the notebook along with the corresponding code.

## Limits

- **Wet-snow avalanches only**. No dry slab avalanches.
- **Trained on Swiss stations**. The results in the notebook come from Swiss records. In the Lake Tahoe area the estimates were compared with ski patrollers' observations.
- **Historical weather data**. Weather data used for training includes the day itself. Forecast will be less accurate.
- **Small number of days**. 90 avalanche days is a small sample and results are therefore estimates.

## What's in this repo

```
notebooks/training.ipynb   training and testing of the model described above
data/                      the 4 EnviDat datasets (labels and snowpack values)
app.py                     Streamlit app
satmodel.py                the network and the lookups for its inputs
models/                    weights and preprocessing for the app
requirements.txt           Python dependencies for the app
.streamlit/config.toml     Streamlit server config
docs/                      README screenshot
```

Note: the notebook's first cell loads weather and satellite data from a local directory which is too big to be included in the repository. The three EnviDat files loaded by the notebook can be found in `data/`.

## Data source

- **Avalanche labels and snowpack values:** Hendrick et al., "Weather, snowpack and avalanche occurrence data for automated prediction of wet-snow avalanche activity", WSL Institute for Snow and Avalanche Research SLF, EnviDat, [doi:10.16904/envidat.384](https://doi.org/10.16904/envidat.384)

## License

The code is under the [MIT](LICENSE) license. The datasets belong to their sources.
