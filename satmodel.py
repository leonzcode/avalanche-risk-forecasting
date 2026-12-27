"""The avalanche network that reads satellite pictures, and the lookups for its inputs."""
import json
import os
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timedelta, timezone
from pathlib import Path

for _k, _v in {'GDAL_DISABLE_READDIR_ON_OPEN': 'EMPTY_DIR', 'GDAL_HTTP_TIMEOUT': '20', 'GDAL_HTTP_CONNECTTIMEOUT': '8',
               'GDAL_HTTP_MAX_RETRY': '2', 'GDAL_HTTP_RETRY_DELAY': '1', 'GDAL_CACHEMAX': '64',
               'GDAL_INGESTED_BYTES_AT_OPEN': '32768'}.items():
    os.environ.setdefault(_k, _v)

import numpy as np
import requests

PC = 'https://planetarycomputer.microsoft.com/api'
WEATHER_VARS = ['temperature_2m', 'dew_point_2m', 'precipitation', 'rain', 'snowfall', 'snow_depth',
                'shortwave_radiation', 'cloud_cover', 'wind_speed_10m']
MODIS = {'snow': ('modis-10A1-061', 'NDSI_Snow_Cover'), 'albedo': ('modis-10A1-061', 'Snow_Albedo_Daily_Tile'),
         'day': ('modis-11A1-061', 'LST_Day_1km'), 'night': ('modis-11A1-061', 'LST_Night_1km')}
REACH = {'snow': 54, 'albedo': 54, 'day': 27, 'night': 27}  # pixels each way, about 25 km
MODIS_DAYS = 3
RADAR_PX = 50  # of 40 m
RADAR_DAYS = 12
LABELS = {
    'w_t': 'Air temperature, day mean (°C)', 'w_tmax': 'Air temperature, highest (°C)', 'w_tmin': 'Air temperature, lowest (°C)',
    'w_t_before': 'Air temperature, day before (°C)', 'w_t3': 'Air temperature, 3 days (°C)', 'w_t8': 'Air temperature, 8 days (°C)',
    'w_warm24': 'Hours above 0 °C, 24 h', 'w_warm72': 'Hours above 0 °C, 72 h', 'w_melt3': 'Melting warmth, 3 days (°C days)',
    'w_melt8': 'Melting warmth, 8 days (°C days)', 'w_change': 'Change of temperature since the day before (°C)', 'w_dew': 'Dew point (°C)',
    'w_rain24': 'Rain, 24 h (mm)', 'w_rain72': 'Rain, 72 h (mm)', 'w_snow24': 'New snow, 24 h (cm)', 'w_snow72': 'New snow, 72 h (cm)',
    'w_snow8': 'New snow, 8 days (cm)', 'w_depth': 'Snow depth (m)', 'w_depth1': 'Change of snow depth, 1 day (m)',
    'w_depth3': 'Change of snow depth, 3 days (m)', 'w_sun': 'Sunshine, day mean (W/m²)', 'w_sun3': 'Sunshine, 3 days (W/m²)',
    'w_cloud': 'Cloud cover (%)', 'w_wind': 'Wind, day mean (km/h)', 'w_wind3': 'Wind, highest in 3 days (km/h)',
    'station_elev': 'Elevation (m)', 'slope_mean': 'Mean slope within 2.4 km (°)', 'steep_share': 'Share of slopes of 30 to 50°',
    'relief': 'Relief within 2.4 km (m)', 'aspect_n': 'Facing north (1) or south (-1)', 'aspect_e': 'Facing east (1) or west (-1)',
    'm_snow': 'MODIS snow cover here (0 to 100)', 'm_snow_region': 'MODIS snow cover, 25 km around', 'm_albedo': 'MODIS snow brightness here (%)',
    'm_albedo_region': 'MODIS snow brightness, 25 km around (%)', 'm_day': 'MODIS surface temperature here, day (°C)',
    'm_day_region': 'MODIS surface temperature, 25 km around, day (°C)', 'm_night': 'MODIS surface temperature here, night (°C)',
    'm_night_region': 'MODIS surface temperature, 25 km around, night (°C)', 'm_wet_surface': 'MODIS share of the surface near melting, here',
    'm_wet_surface_region': 'MODIS share of the surface near melting, 25 km around', 'm_clear': 'MODIS cloud-free pixels here (of 25)',
    'r_wet': 'Radar: share of wet snow within 1 km', 'r_drop': 'Radar: change from a dry winter picture (dB)', 'r_age': 'Radar: age of the picture (days)',
}
SOURCES = {'w': 'Open-Meteo (ECMWF)', 'm': 'MODIS on Aqua (NASA)', 'r': 'Sentinel-1 (ESA)'}
_tokens, _token_lock = {}, threading.Lock()


def signed(href):
    account, folder = href.split('/')[2].split('.')[0], href.split('/')[3]
    key = f'{account}/{folder}'
    with _token_lock:
        if key not in _tokens or time.time() - _tokens[key][1] > 1500:
            for k in range(4):
                r = requests.get(f'{PC}/sas/v1/token/{key}', timeout=20)
                if r.ok:
                    break
                time.sleep(1.5 * (k + 1))
            r.raise_for_status()
            _tokens[key] = (r.json()['token'], time.time())
        return href + '?' + _tokens[key][0]


def search(collection, lat, lon, start, end, limit=100, query=None):
    body = {'collections': [collection], 'intersects': {'type': 'Point', 'coordinates': [lon, lat]},
            'datetime': f'{start}/{end}', 'limit': limit}
    if query:
        body['query'] = query
    for k in range(3):
        try:
            r = requests.post(f'{PC}/stac/v1/search', json=body, timeout=25)
            r.raise_for_status()
            return r.json()['features']
        except Exception:
            if k == 2:
                raise
            time.sleep(1.5 * (k + 1))


def _quiet(f, *a):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return f(*a)
    except Exception:
        return None


def sinusoidal(lat, lon):
    a, b = np.radians(lat), np.radians(lon)
    return 6371007.181 * b * np.cos(a), 6371007.181 * a


def modis_stats(kind, win):
    v = win.astype(float)
    if kind in ('snow', 'albedo'):
        ok = (v <= 100) & ((v > 0) | (kind == 'snow'))
    else:
        ok = (v > 7500) & (v < 65535)
        v = v * 0.02 - 273.15
    c = v.shape[0] // 2
    mid = (slice(c - 2, c + 3),) * 2
    mean = lambda x, m: float(x[m].mean()) if m.any() else np.nan
    melt = ((v >= -1.0) if kind == 'day' else np.zeros_like(v)).astype(float)
    return [mean(v[mid], ok[mid]), int(ok[mid].sum()), mean(v, ok), int(ok.sum()), mean(melt[mid], ok[mid]), mean(melt, ok)]


def modis_features(days):
    """days: modis_stats of up to three days for each kind. Where the point had cloud, its surroundings stand in."""
    out = {}
    enough = {'snow': 600, 'albedo': 600, 'day': 150, 'night': 150}
    avg = lambda x: float(np.mean([i for i in x if np.isfinite(i)])) if any(np.isfinite(i) for i in x) else np.nan
    for kind in MODIS:
        near, around, melt_near, melt_around = [], [], [], []
        for s in days.get(kind) or []:
            r, w = (s[2], s[5]) if s[3] >= enough[kind] else (np.nan, np.nan)
            near.append(s[0] if s[1] >= 5 else r)
            around.append(r)
            melt_near.append(s[4] if s[1] >= 5 else w)
            melt_around.append(w)
        out[f'm_{kind}'], out[f'm_{kind}_region'] = avg(near), avg(around)
        if kind == 'day':
            out['m_wet_surface'], out['m_wet_surface_region'] = avg(melt_near), avg(melt_around)
            out['m_clear'] = avg([float(s[1]) for s in days.get(kind) or []])
    return out


def fetch_modis(lat, lon, day):
    import rasterio
    from rasterio.windows import Window
    items, x, y = {}, *sinusoidal(lat, lon)
    for c in ('modis-10A1-061', 'modis-11A1-061'):
        for i in search(c, lat, lon, day - timedelta(days=11), day):
            p = i['id'].split('.')
            d = (datetime(int(p[1][1:5]), 1, 1) + timedelta(days=int(p[1][5:8]) - 1)).date()
            if p[0].startswith('MYD') and d < day:  # Aqua, as in training
                items.setdefault(c, {}).setdefault(d, []).append(i)

    def read(job):
        kind, d = job
        c, asset = MODIS[kind]
        n = REACH[kind]
        for i in items[c][d]:
            with rasterio.open(signed(i['assets'][asset]['href'])) as f:
                r, q = f.index(x, y)
                if 0 <= r < f.height and 0 <= q < f.width:
                    return modis_stats(kind, f.read(1, window=Window(q - n, r - n, 2 * n + 1, 2 * n + 1), boundless=True,
                                                    fill_value=255 if kind in ('snow', 'albedo') else 0))

    jobs = [(k, d) for k, (c, _) in MODIS.items() for d in sorted(items.get(c, {}), reverse=True)[:MODIS_DAYS]]
    with ThreadPoolExecutor(6) as ex:
        got = list(ex.map(lambda j: _quiet(read, j), jobs))
    days, dates = {}, set()
    for (k, d), s in zip(jobs, got):
        if s is not None:
            days.setdefault(k, []).append(s)
            dates.add(d)
    f = modis_features(days)
    return {'features': f, 'dates': sorted(dates)} if any(np.isfinite(f[k]) for k in ('m_snow', 'm_day', 'm_night')) else None


def radar_blocks(power):
    """VV and VH in dB in 200 m blocks."""
    if np.isfinite(power).mean() <= 0.5:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return 10 * np.log10(np.nanmean(power.reshape(2, 10, 5, 10, 5), axis=(2, 4)))


def radar_square(item, lat, lon):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import transform
    from rasterio.windows import Window
    out = []
    for p in ('vv', 'vh'):
        with rasterio.open(signed(item['assets'][p]['href'])) as f:
            (x,), (y,) = transform('EPSG:4326', f.crs, [lon], [lat])
            h = RADAR_PX * 40 / 2 / f.res[0]
            q, r = ~f.transform * (x, y)
            q, r, d = round(q - h), round(r - h), round(2 * h)
            if q < 0 or r < 0 or q + d > f.width or r + d > f.height:
                return None
            z = f.read(1, window=Window(q, r, d, d), out_shape=(RADAR_PX, RADAR_PX), resampling=Resampling.average)
            out.append(np.where((z > 0) & (z != f.nodata), z, np.nan))
    return radar_blocks(np.stack(out))


def radar_change(now, usual):
    """Share of the square at least 2 dB below its dry winter picture (wet snow), and the mean change."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        d = np.nanmean(now - usual, axis=0)
    d = d[np.isfinite(d)]
    return (float((d <= -2).mean()), float(d.mean())) if len(d) else (np.nan, np.nan)


def fetch_radar(lat, lon, day):
    newest_first = lambda items: sorted(items, key=lambda i: i['properties']['datetime'], reverse=True)
    recent = [i for i in search('sentinel-1-rtc', lat, lon, day - timedelta(days=RADAR_DAYS), day) if i['properties']['datetime'][:10] < str(day)]
    cold = (11, 12, 1, 2) if lat >= 0 else (5, 6, 7, 8)
    for i in newest_first(recent)[:3]:
        old = search('sentinel-1-rtc', lat, lon, day - timedelta(days=430), day - timedelta(days=1), limit=200,
                     query={'sat:relative_orbit': {'eq': i['properties']['sat:relative_orbit']}})
        old = newest_first(o for o in old if int(o['properties']['datetime'][5:7]) in cold and o['id'] != i['id'])[:12]
        with ThreadPoolExecutor(8) as ex:
            now, *usual = ex.map(lambda o: _quiet(radar_square, o, lat, lon), [i] + old)
        usual = [u for u in usual if u is not None]
        if now is None or len(usual) < 4:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            wet, change = radar_change(now, np.nanmedian(np.stack(usual), axis=0))
        t = datetime.fromisoformat(i['properties']['datetime'][:19])
        if np.isfinite(wet):
            age = (datetime(day.year, day.month, day.day) - t).total_seconds() / 86400
            return {'features': {'r_wet': wet, 'r_drop': change, 'r_age': age}, 'dates': [t.date()]}
    return None


def terrain_features(z, lat, res):
    z = np.where(z == 0, np.nan, z.astype(float))
    gy, gx = np.gradient(z, res[1] * 110574, res[0] * 111320 * np.cos(np.radians(lat)))
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    c = z.shape[0] // 2
    mid = (slice(c - 2, c + 3),) * 2
    e, s = np.nanmean(gx[mid]), np.nanmean(gy[mid])
    n = np.hypot(e, s) or 1.0
    return {'station_elev': float(z[c, c]), 'slope_mean': float(np.nanmean(slope)),
            'steep_share': float(np.nanmean((slope >= 30) & (slope <= 50))),
            'relief': float(np.nanpercentile(z, 95) - np.nanpercentile(z, 5)), 'aspect_n': float(s / n), 'aspect_e': float(-e / n)}


def fetch_terrain(lat, lon):
    import rasterio
    from rasterio.windows import Window
    for i in search('cop-dem-glo-30', lat, lon, '2000-01-01', '2030-01-01'):
        with rasterio.open(signed(i['assets']['data']['href'])) as f:
            r, q = f.index(lon, lat)
            if 0 <= r < f.height and 0 <= q < f.width:
                return terrain_features(f.read(1, window=Window(q - 80, r - 80, 161, 161), boundless=True, fill_value=0), lat, f.res)
    return None


def fetch_weather(lat, lon, elevation):
    # ecmwf_ifs is the model it was trained on; Open-Meteo's default differs by several degrees in the mountains
    r = requests.get('https://api.open-meteo.com/v1/forecast', timeout=20, params={
        'latitude': lat, 'longitude': lon, 'elevation': elevation, 'past_days': 9, 'forecast_days': 7,
        'hourly': ','.join(WEATHER_VARS), 'models': 'ecmwf_ifs', 'timezone': 'auto'})
    r.raise_for_status()
    return r.json()


def weather_features(hourly, day):
    start = f'{day}T00:00'
    if start not in hourly['time']:
        return None
    k = hourly['time'].index(start)
    v = {c: np.array([np.nan if x is None else x for x in hourly[c]], float) for c in WEATHER_VARS}
    t = v['temperature_2m']
    if k < 168 or k + 24 > len(t) or np.isnan(t[k - 168:k + 24]).mean() > 0.05:
        return None
    w = lambda c, days, end=1: v[c][k + 24 * (end - days):k + 24 * end]
    T, R, S, SUN, WIND = 'temperature_2m', 'rain', 'snowfall', 'shortwave_radiation', 'wind_speed_10m'
    depth = lambda ago: v['snow_depth'][k + 12 - 24 * ago]
    melt = lambda x: np.nansum(np.clip(x, 0, None)) / 24
    m, s = np.nanmean, np.nansum
    f = dict(w_t=m(w(T, 1)), w_tmax=np.nanmax(w(T, 1)), w_tmin=np.nanmin(w(T, 1)), w_t_before=m(w(T, 1, 0)), w_t3=m(w(T, 3)),
             w_t8=m(w(T, 8)), w_warm24=(w(T, 1) > 0).sum(), w_warm72=(w(T, 3) > 0).sum(), w_melt3=melt(w(T, 3)), w_melt8=melt(w(T, 8)),
             w_change=m(w(T, 1)) - m(w(T, 1, 0)), w_dew=m(w('dew_point_2m', 1)), w_rain24=s(w(R, 1)), w_rain72=s(w(R, 3)),
             w_snow24=s(w(S, 1)), w_snow72=s(w(S, 3)), w_snow8=s(w(S, 8)), w_depth=depth(0), w_depth1=depth(0) - depth(1),
             w_depth3=depth(0) - depth(3), w_sun=m(w(SUN, 1)), w_sun3=m(w(SUN, 3)), w_cloud=m(w('cloud_cover', 1)),
             w_wind=m(w(WIND, 1)), w_wind3=np.nanmax(w(WIND, 3)))
    return {a: float(b) for a, b in f.items()}


class Network:
    def __init__(self, folder):
        z = np.load(Path(folder) / 'satellite_model.npz')
        self.info = json.loads((Path(folder) / 'satellite_model.json').read_text(encoding='utf-8'))
        self.inputs, self.threshold = self.info['inputs'], self.info['threshold']
        self.m, self.s, self.am, self.as_ = z['m'], z['s'], z['am'], z['as_']
        self.nets = [[z[f'n{i}_{j}'] for j in range(6)] for i in range(self.info['starts'])]
        self.optional = [np.array([c in self.info['groups'][b] for c in self.inputs]) for b in self.info['optional']]

    def matrix(self, rows):
        X = (np.array([[np.nan if r.get(c) is None else r[c] for c in self.inputs] for r in rows], float) - self.m) / self.s
        there = [~np.isnan(X[:, b]).all(1) for b in self.optional]
        return np.column_stack([np.clip(np.where(np.isnan(X), 0, X), -6, 6), *[t.astype(float) for t in there]])

    def __call__(self, rows):
        X = self.matrix(rows)
        silu = lambda v: v / (1 + np.exp(-np.clip(v, -60, 60)))
        out = [silu(silu(X @ a.T + b) @ c.T + d) @ e.T + f for a, b, c, d, e, f in self.nets]
        score = np.clip(np.mean([1 / (1 + np.exp(-o[:, 0])) for o in out], 0), 1e-5, 1 - 1e-5)
        a, b = self.info['calibration']  # score to probability, fitted on winters left out of training
        p = 1 / (1 + np.exp(-(a * np.log(score / (1 - score)) + b)))
        snowpack = np.mean([o[:, 1:] for o in out], 0) * self.as_ + self.am
        return p, score, [dict(zip(self.info['extra_outputs'], map(float, s))) for s in snowpack]


def look_up(lat, lon, timeout=45):
    out = {'terrain': _quiet(fetch_terrain, lat, lon), 'missing': {}}
    weather = fetch_weather(lat, lon, (out['terrain'] or {}).get('station_elev', np.nan))
    out['weather'] = weather['hourly']
    out['day'] = day = (datetime.now(timezone.utc) + timedelta(seconds=weather['utc_offset_seconds'])).date()
    ex = ThreadPoolExecutor(2)
    jobs = {'modis': ex.submit(fetch_modis, lat, lon, day), 'radar': ex.submit(fetch_radar, lat, lon, day)}
    wait(jobs.values(), timeout=timeout)
    for k, j in jobs.items():
        out[k] = _quiet(j.result, 0)
        if out[k] is None:
            out['missing'][k] = 'nothing recent here' if j.done() and not j.exception() else 'no answer'
    ex.shutdown(wait=False, cancel_futures=True)
    return out


def assess(network, found, days=7):
    """Today and the days after. The pictures only speak for today, so later days go without them."""
    out = []
    for n in range(days):
        d = found['day'] + timedelta(days=n)
        row = weather_features(found['weather'], d)
        if row is None:
            break
        row.update(found.get('terrain') or {})
        if n == 0:
            for k in ('modis', 'radar'):
                row.update((found.get(k) or {}).get('features') or {})
        p, score, snowpack = network([row])
        out.append({'date': str(d), 'probability': float(p[0]), 'score': float(score[0]), 'inputs': row, 'snowpack': snowpack[0]})
    return out


def source(name):
    return SOURCES.get(name.split('_')[0], 'Copernicus elevation model')
