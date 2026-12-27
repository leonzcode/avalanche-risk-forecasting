# Avalanche Risk Forecasting

A physics-informed neural network (PINN) that estimates the risk of wet-snow avalanches
from weather, terrain and satellite data. Every input is something an app can look up for
any point on a map.

**Live demo:** [apps.leonzhao.dev/avalanche](https://apps.leonzhao.dev/avalanche/) (always on, no cold start)

Featured in context at [leonzhao.dev/ai/avalanche](https://leonzhao.dev/ai/avalanche/).

![Avalanche Risk Assessment](docs/screenshot.png)

## The approach

The model is trained in PyTorch on records from Swiss weather stations. The full training
run is in [`notebooks/training.ipynb`](notebooks/training.ipynb) with its outputs saved.

### Inputs

The network reads 45 inputs from four public sources.

| Source | Inputs | What they describe |
|---|---|---|
| Open-Meteo (ECMWF) | 25 | Air temperature, melting warmth, rain, new snow, snow depth, sunlight, cloud and wind |
| Copernicus elevation model | 6 | Elevation, slope, relief and aspect |
| NASA MODIS | 11 | Snow cover, snow brightness and surface temperature |
| ESA Sentinel-1 radar | 3 | Wet snow around the station |

### Labels

The avalanche label comes from the WSL/SLF wet-snow avalanche dataset on EnviDat. It marks
each day as a wet-snow avalanche day or not. The data covers 314 days over 14 winters and
90 of them are avalanche days.

### Physics

During the learning process the network also predicts 41 snowpack values from the same
dataset (water content, snow height, heat fluxes ...) which are used only as target and not as input for the final model.

The physics loss enforces the following rules on these predictions:

- **Outgoing longwave radiation** needs to be consistent with the snow surface temperature (Stefan-Boltzmann law with snow emissivity of 0.98)
- **Energy balance** on the surface. For cold snow this value should be near zero. For snow at melting point it may be positive (melting snow) but not negative.

The overall loss function is: `L = L_avalanche + 0.3 * L_snowpack + 0.1 * L_physics`

### Some design decisions

- **Better to have a false alert than to miss an avalanche**. Both avalanche and non avalanche cases have the same importance during training. Only synthetic avalanche cases are added through SMOTE to the training dataset. Note that the notebook gives both the recall biased threshold (Youden's J) and the best accuracy threshold.
- **Satellite images can be absent**. Due to clouds or orbital problems there might be some absence of satellite images. In 1 of 5 training samples either the MODIS or radar image is hidden on purpose. Two additional inputs indicate if an image is present.
- Five different small networks are trained and their output is averaged.

## Evaluation

- **Leave one winter out**. The training is done 14 times leaving out one winter at a time which will then be predicted by a model which did not see this winter.
- **Daily evaluation**. Since the label is given once per day for the entire area the station results are averaged for each day.
- **Using thresholds from other winters**. Using a threshold chosen on the very same results where it is evaluated tends to give slightly better results. The notebook also shows the performance using a threshold selected on the other 13 winters.
- Three other models (decision tree, logistic regression and normal neural network) were also trained and tested similarly.

Results are shown in the notebook along with the corresponding code.

## Limits

- **Wet-snow avalanches only**. No dry slab avalanches.
- **Only Swiss stations**. Model has not been tested elsewhere.
- **Historical weather data**. Weather data used for training includes the day itself. Forecast will be less accurate.
- **Small number of days**. 90 avalanche days is a small sample and results are therefore estimates.

## What's in this repo

```
notebooks/training.ipynb   training and testing of the model described above
data/                      the 4 EnviDat datasets (labels and snowpack values)
app.py                     Streamlit app
models/                    weights and preprocessing for the app
requirements.txt           Python dependencies for the app
Dockerfile                 image for the app
.streamlit/config.toml     Streamlit server config
docs/                      README screenshot
```

Important information before continuing:

- **Notebook is presented as it was executed**. First cell loads weather and satellite data from local directory which is too big to be included in the repository. The four EnviDat files loaded by the notebook can be found in `data/`.
- **`app.py` and `models/` contain the station based model**. It is a Keras model based on 38 station and snowpack values with KNN imputer for missing values. The live demo uses the model from the notebook and keeps the station based model as a backup in case the weather search fails.

## How to run the app locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

And then visit the URL printed by Streamlit (by default http://localhost:8501). This will run the station based model.

The notebook requires the following Python packages: PyTorch, pandas, NumPy, scikit-learn, matplotlib, seaborn and joblib.

## Data sources

- **Avalanche labels and snowpack values:** Hendrick et al., "Weather, snowpack and avalanche occurrence data for automated prediction of wet-snow avalanche activity", WSL Institute for Snow and Avalanche Research SLF, EnviDat, [doi:10.16904/envidat.384](https://doi.org/10.16904/envidat.384)
- **Weather data:** [Open-Meteo](https://open-meteo.com/) historical archive (ECMWF)
- **Terrain data:** Copernicus elevation model
- **Satellite data:** NASA MODIS and ESA Sentinel-1

## License

The code is under the [MIT](LICENSE) license. The datasets belong to their sources.
