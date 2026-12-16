# Assessment and Prediction of Agricultural Water Stress in Winter Wheat and Summer Maize Using Multi-Source Remote Sensing and Explainable Machine Learning in Hebei Province

## Abstract

Crop water stress poses a persistent challenge to crop productivity and water resource management in water-scarce agricultural regions of northern China. Following a structured multi-source remote sensing and analytical workflow adapted from recent drought assessment frameworks (Qi et al., 2025), this study evaluates long-term evaporative stress patterns, temporal trends, and environmental drivers for **Winter Wheat** and **Summer Maize** across **Hebei Province** from **2003 to 2023**[cite: 4]. Evapotranspiration ($\text{ET}$) and potential evapotranspiration ($\text{PET}$) from `MOD16A2GF` were used to compute the Evaporative Stress Index ($\text{ESI} = 1 - \text{ET}/\text{PET}$), integrated with `MODIS` vegetation indices (`NDVI`, `EVI`) and land surface temperature (`LST`), `ERA5-Land` meteorological variables and root-zone soil moisture (`SM`), `ESA WorldCover` cropland masking, and `SRTM` elevation data.

Multi-year mean $\text{ESI}$ rasters (`2003–2023`) showed higher mean evaporative stress for Winter Wheat ($0.7817 \pm 0.0361$ across $39,474$ valid pixels) than for Summer Maize ($0.6274 \pm 0.0631$ across $102,000$ valid pixels). Across six verified $21$-year (`2003–2023`) point series per crop ($126$ rows each), Mann-Kendall and Sen's slope analysis identified statistically significant decreasing $\text{ESI}$ trends ($p < 0.05$) at four Winter Wheat points ($-0.0436$ to $-0.0241$ per decade) and two Summer Maize points ($-0.0406$ and $-0.0355$ per decade)[cite: 2, 3]. Under five-fold spatial cross-validation (`GroupKFold`), **CatBoost** achieved the strongest predictive accuracy for both Winter Wheat ($R^2 = 0.5518$, $\text{RMSE} = 0.0325$, $\text{MAE} = 0.0254$) and Summer Maize ($R^2 = 0.3587$, $\text{RMSE} = 0.0496$, $\text{MAE} = 0.0383$), outperforming Random Forest, XGBoost, and LightGBM[cite: 2]. `SHAP` attribution of the CatBoost models ranked lagged stress (`ESI_lag1`) first for both crops ($0.01944$ in Winter Wheat and $0.01949$ in Summer Maize), alongside `NDVI`, `EVI`, `Precip_lag1`, `VPD`, and `SRAD`, while dependence plots indicated rising `SHAP` contributions at higher `VPD` (above roughly $0.70$ in Winter Wheat) and higher `LST` (above roughly $32^\circ\text{C}$ in Summer Maize)[cite: 3, 5]. These findings provide quantitative baseline evidence for crop-specific water stress monitoring and explainable machine learning modeling in Hebei Province.

---

## 1. Introduction and Literature Review

Agricultural drought and water stress directly affect crop growth, irrigation demand, and food security across northern and eastern China, where seasonal climate variability and warming trends intensify hydroclimatic pressure on cropping systems (Qi et al., 2025)[cite: 4, 7]. Within the land–vegetation–atmosphere continuum, moisture deficits alter water and energy exchanges before severe canopy degradation becomes fully visible, making remote sensing indicators and data-driven modeling valuable tools for agricultural water assessment (Qi et al., 2025)[cite: 4, 7, 19, 20]. Because Winter Wheat and Summer Maize operate across distinct seasonal windows in Hebei Province, evaluating evaporative stress dynamics and environmental drivers separately for each crop is essential for informed water management.

Prior studies compiled in the drought literature highlight complementary roles for remote sensing drought/stress indices and explainable machine learning. Evapotranspiration-based stress metrics such as the Evaporative Stress Index ($\text{ESI}$) capture moisture and evaporative demand conditions across agricultural landscapes, as demonstrated by Anderson et al. (2016) for soybean and corn in Brazil[cite: 1, 20]. In northern China and the broader North China Plain / Huang-Huai-Hai context, Wang et al. (2026) analyzed agricultural drought using `SSMI` and `SPEI` with `ERA5-Land` root-zone soil moisture, reporting north–south differences in drivers and a significant downward `SSMI` trend ($-0.013$ per decade, $p < 0.001$), while Hou et al. (2025) examined Crop Water Stress Index (`CWSI`) dynamics (`2005–2020`) across the Huang-Huai-Hai Plain using Random Forest and spatial clustering (`LISA`), linking `CWSI` to vegetation (`NDVI`), `LST`, precipitation, and temperature/radiation factors[cite: 1]. Similarly, Qin et al. (2021) evaluated `CWSI` thresholds for winter wheat and summer maize irrigation in the North China Plain, and Laluet et al. (2026) compared global evapotranspiration products (`MOD16A2`, `ERA5-Land`, `PMLv2`, `SSEBop`, `FLUXCOM`) over irrigated areas, underscoring product-dependent stress representation[cite: 1].

At the same time, recent research increasingly combines tree-based or ensemble machine learning models with `SHAP` (`SHapley Additive exPlanations`) to interpret nonlinear relationships among climate, soil, and vegetation variables. Li et al. (2025) applied `XGBoost` and `SHAP` for hydrological drought prediction in the Huaihe River Basin ($79.9\%$ classification accuracy), identifying `SPI` alongside soil moisture, evapotranspiration, and climatic predictors across seasons[cite: 1]. Zhang et al. (2024) used a stacking ensemble (`XGBoost`, `RF`, `LightGBM`) with `SHAP` for $12$-month `SPEI` forecasting in Germany (mean $R^2 = 0.845$ in `2018`), highlighting sensitivity to antecedent drought conditions[cite: 1]. Argoubi et al. (2026) benchmarked multiple models (`XGBoost`, `LightGBM`, `CatBoost`, `RF`, `BPNN`, `LSTM`) with `TreeSHAP` in semi-arid Tunisia (`SSMI`), identifying soil moisture ($26.0\%$), temperature ($14.2\%$), sand content ($10.0\%$), and precipitation ($8.6\%$) as key contributors, while Zhang et al. (2023) applied `XGBoost` and `SHAP` to multidimensional drought impacts across the United States[cite: 1].

Following the multi-source evaluation workflow exemplified by Qi et al. (2025) and recent `SHAP`-based modeling benchmarks, this study addresses a specific regional gap by jointly analyzing `2003–2023` $\text{ESI}$ spatial patterns, non-parametric trends, spatial cross-validated prediction performance across four tree/boosting models (`Random Forest`, `XGBoost`, `LightGBM`, and `CatBoost`), and `SHAP` driver attribution for **Winter Wheat** and **Summer Maize** in **Hebei Province**[cite: 2, 4, 7, 10].

![Figure 1: Study Area, Elevation, and Cropping Systems](figuresFigure_1_Study_Area_Final.png)

---

## 2. Materials and Methods

The study was conducted across **Hebei Province** ($11$ prefecture-level cities: Shijiazhuang, Tangshan, Qinhuangdao, Handan, Xingtai, Baoding, Zhangjiakou, Cangzhou, Langfang, Hengshui, and Chengde) using `FAO/GAUL` administrative boundaries and `USGS SRTM` (`SRTMGL1_003`) elevation data[cite: 10, 24]. Base cropland extent was extracted from `ESA WorldCover v200` (class `40`) and combined with `MODIS` `NDVI` (`MOD13Q1`) growing-season criteria to delineate Winter Wheat and Summer Maize masks[cite: 9, 10].

For `2003–2023`, seasonal composites were constructed in Google Earth Engine for Winter Wheat (prior October through June) and Summer Maize (June through September) at a $1,000\text{ m}$ scale[cite: 9, 10, 25]. `MOD16A2GF` $\text{ET}$ and $\text{PET}$ (scaled by $0.1$) were used to compute $\text{ESI} = 1 - (\text{ET} / \max(\text{PET}, 0.01))$ constrained to $[0, 1]$, alongside `MOD13Q1` `NDVI` and `EVI` (scaled by $0.0001$), `MODIS` `LST` (converted to $^\circ\text{C}$ via $\text{LST} \times 0.02 - 273.15$), and `ERA5-Land` monthly variables (`total_precipitation_sum`, `temperature_2m_max`, `temperature_2m_min`, `surface_solar_radiation_downwards_sum`, `temperature_2m`, `dewpoint_temperature_2m`, and root-zone soil water layers `1–3` combined into a root-zone `SM` index and `VPD` in $\text{kPa}$) resampled via bilinear interpolation[cite: 9, 10].

Multi-year (`2003–2023`) mean $\text{ESI}$ rasters were summarized across valid cropland pixels into stress intervals ($< 0.20$, $0.20\text{–}0.40$, $0.40\text{–}0.60$, and $> 0.60$). Temporal trends across six verified $21$-year (`2003–2023`) point series per crop ($126$ rows each) were evaluated using the Mann-Kendall test ($p < 0.05$) and Sen's slope estimator (per decade)[cite: 2, 3]. For predictive modeling, lag features (`ESI_lag1`, `SM_lag1`, `Precip_lag1`) were created per `point_id` without cross-point leakage alongside `Precip`, `Tmax`, `Tmin`, `VPD`, `SM`, `LST`, `NDVI`, `EVI`, and `SRAD`, and evaluated via five-fold `GroupKFold` spatial cross-validation using `Random Forest`, `XGBoost`, `LightGBM`, and `CatBoost` ($R^2$, $\text{RMSE}$, $\text{MAE}$), followed by `TreeExplainer` `SHAP` summary and dependence analysis[cite: 2, 3, 5].

![Figure 2: Multi-Source Methodology Workflow](figuresFigure_2_Methodology_Framework.png)

---

## 3. Results

### 3.1 Multi-Year Mean ESI Spatial Patterns (2003–2023)

Across the `2003–2023` multi-year mean $\text{ESI}$ rasters, **Winter Wheat** showed a higher mean evaporative stress of $0.7817 \pm 0.0361$ across $39,474$ valid pixels, with $100.00\%$ of valid pixels in the $> 0.60$ class ($0.00\%$ in $< 0.20$, $0.20\text{–}0.40$, and $0.40\text{–}0.60$). **Summer Maize** showed a lower mean evaporative stress of $0.6274 \pm 0.0631$ across $102,000$ valid pixels, distributed across $> 0.60$ ($67.29\%$), $0.40\text{–}0.60$ ($32.62\%$), $0.20\text{–}0.40$ ($0.09\%$), and $< 0.20$ ($0.00\%$).

![Figure 5: Multi-Year Mean ESI (2003–2023) for Winter Wheat and Summer Maize](figuresFigure_5_ESI_Dynamics_2003_2023.png)

### 3.2 Mann-Kendall Trends and Sen's Slope (2003–2023 Multi-Point Series)

Across the six verified $21$-year (`2003–2023`) point series per crop, Mann-Kendall and Sen's slope analysis revealed statistically significant decreasing $\text{ESI}$ trends ($p < 0.05$) at four Winter Wheat points (`Pt_B`: $-0.0436$/decade, $p = 0.0060$; `Pt_C`: $-0.0408$/decade, $p = 0.0003$; `Pt_F`: $-0.0241$/decade, $p = 0.0144$; `Pt_G`: $-0.0430$/decade, $p = 0.0034$), while two points showed no significant trend (`Pt_A`: $-0.0168$/decade, $p = 0.0748$; `Pt_E`: $-0.0230$/decade, $p = 0.3812$)[cite: 2]. For Summer Maize, two points showed statistically significant decreasing trends (`Pt_A`: $-0.0355$/decade, $p = 0.0122$; `Pt_C`: $-0.0406$/decade, $p = 0.0041$), whereas four points showed no significant trend (`Pt_B`: $-0.0097$/decade, $p = 0.5260$; `Pt_D`: $-0.0325$/decade, $p = 0.1095$; `Pt_E`: $+0.0051$/decade, $p = 0.8326$; `Pt_F`: $-0.0147$/decade, $p = 0.6077$)[cite: 2].

![Figure 4: Mann-Kendall Trends and Sen's Slope (2003–2023)](figuresFigure_4_MK_Sens_Slope_BottomLegend.png)

### 3.3 Spatial Cross-Validation Model Comparison and SHAP Explainability

Under five-fold spatial cross-validation (`GroupKFold`), **CatBoost** achieved the highest $R^2$ and lowest prediction errors (`RMSE`, `MAE`) for both Winter Wheat ($R^2 = 0.5518$, $\text{RMSE} = 0.0325$, $\text{MAE} = 0.0254$) and Summer Maize ($R^2 = 0.3587$, $\text{RMSE} = 0.0496$, $\text{MAE} = 0.0383$), outperforming Random Forest, XGBoost, and LightGBM[cite: 2].

**Table 1. Five-fold spatial cross-validation (`GroupKFold`) performance across four machine learning models.**

| Crop | Model | Spatial CV Folds | $R^2$ | RMSE | MAE |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Winter Wheat | Random Forest | 5 | 0.4735 | 0.0352 | 0.0276 |
| Winter Wheat | XGBoost | 5 | 0.4984 | 0.0344 | 0.0270 |
| Winter Wheat | LightGBM | 5 | 0.4738 | 0.0352 | 0.0281 |
| Winter Wheat | CatBoost | 5 | 0.5518 | 0.0325 | 0.0254 |
| Summer Maize | Random Forest | 5 | 0.3215 | 0.0510 | 0.0396 |
| Summer Maize | XGBoost | 5 | 0.3412 | 0.0502 | 0.0386 |
| Summer Maize | LightGBM | 5 | 0.3586 | 0.0496 | 0.0386 |
| Summer Maize | CatBoost | 5 | 0.3587 | 0.0496 | 0.0383 |[cite: 2]

In the `SHAP` analysis of the fitted `CatBoost` models, mean absolute `SHAP` values (`mean(|SHAP|)`) ranked `ESI_lag1` first for both Winter Wheat ($0.01944$) and Summer Maize ($0.01949$)[cite: 5]. For Winter Wheat, the top five features were `ESI_lag1` ($0.01944$), `NDVI` ($0.00726$), `Precip_lag1` ($0.00672$), `SRAD` ($0.00661$), and `EVI` ($0.00634$), with `VPD` dependence showing rising positive `SHAP` values once `VPD` exceeded roughly $0.70$[cite: 3, 5]. For Summer Maize, the top five features were `ESI_lag1` ($0.01949$), `NDVI` ($0.01502$), `EVI` ($0.01243$), `VPD` ($0.00610$), and `SRAD` ($0.00585$), while `LST` dependence showed increasing positive `SHAP` values above roughly $32^\circ\text{C}$[cite: 4, 5].

![SHAP Summary: Winter Wheat](figuresSHAP_Summary_WinterWheat.png)

![SHAP Summary: Summer Maize](figuresSHAP_Summary_SummerMaize_Final.png)

![SHAP Dependence: CatBoost VPD and LST](figuresSHAP_Dependence_CatBoost_VPD_LST.png)

---

## 4. Discussion

The contrast between higher multi-year mean $\text{ESI}$ in Winter Wheat ($0.7817$) and lower mean $\text{ESI}$ in Summer Maize ($0.6274$) across Hebei Province (`2003–2023`) reflects seasonal differences in water supply and evaporative demand between the winter–spring period and the summer growing season (Qi et al., 2025)[cite: 2, 4, 7, 9]. Consistent with regional studies in northern and eastern China where seasonal precipitation, temperature, radiation, and vegetation dynamics interact across the land–atmosphere–vegetation system (Qi et al., 2025), statistically significant decreasing $\text{ESI}$ trends ($p < 0.05$) occurred at specific point locations in both Winter Wheat ($4/6$ points) and Summer Maize ($2/6$ points)[cite: 2, 4, 7, 9].

In spatial cross-validation (`GroupKFold`), **CatBoost** outperformed `Random Forest`, `XGBoost`, and `LightGBM` for both crops ($R^2 = 0.5518$ for Winter Wheat and $R^2 = 0.3587$ for Summer Maize), consistent with multi-model drought benchmarking literature (Argoubi et al., 2026) that evaluates `CatBoost` alongside gradient-boosted and tree ensembles[cite: 1, 2]. Furthermore, the leading `mean(|SHAP|)` importance of `ESI_lag1` ($0.01944$ and $0.01949$) aligns with prior drought modeling studies (Zhang et al., 2024) highlighting the influence of antecedent stress states, while `NDVI`, `EVI`, `Precip_lag1`, `VPD`, `SRAD`, and `LST` reflect canopy conditions and atmospheric/thermal demand emphasized in drought and `SHAP` studies (Hou et al., 2025; Li et al., 2025; Qi et al., 2025)[cite: 1, 4, 5, 7].

Several limitations should be noted when interpreting these findings and preparing the manuscript for journal submission. First, the point-based trend and machine learning analyses use six verified $21$-year point series per crop ($126$ rows each) at an annual/seasonal composite scale; expanding spatial sampling density and incorporating finer sub-seasonal or phenological windows would strengthen generalization[cite: 2, 3]. Second, as highlighted in related studies (Argoubi et al., 2026; Laluet et al., 2026; Wang et al., 2026), groundwater irrigation extraction, soil properties, and differences among remote sensing/reanalysis evapotranspiration and moisture products can influence regional water stress patterns and should be explored further in future work[cite: 1].

---

## References

* Anderson, M. C., Zolin, C. A., Sentelhas, P. C., Hain, C. R., Semmens, K., Yilmaz, M. T., Gao, F., Otkin, J. A., & Alfieri, J. G. (2016). The Evaporative Stress Index as an indicator of agricultural drought in Brazil: An assessment based on crop yield impacts. *Remote Sensing of Environment*, 174, 82–99[cite: 1].
* Argoubi, A., et al. (2026). Explainable AI for water stress (drought) prediction in semi-arid Tunisia: Spatiotemporal SHAP insights from a multi-model benchmark[cite: 1].
* Hou, Y., et al. (2025). Spatiotemporal dynamics and drivers of agricultural drought in the Huang-Huai-Hai Plain based on crop water stress index and spatial machine learning[cite: 1].
* Laluet, P., et al. (2026). Assessing the suitability of global evapotranspiration products over irrigated areas[cite: 1].
* Li, Z., et al. (2025). Hydrological drought prediction and its influencing features analysis based on a machine learning model[cite: 1].
* Qi, Z., Ye, Y., Sun, L., Yuan, C., Cai, Y., Xie, Y., Cheng, G., & Zhang, P. (2025). Development of an indicator system for solar-induced chlorophyll fluorescence monitoring to enhance early warning of flash drought. *Agricultural Water Management*, 312, 109397. https://doi.org/10.1016/j.agwat.2025.109397[cite: 4, 6].
* Qin, S., et al. (2021). Determining threshold values for a crop water stress index-based center pivot irrigation with optimum grain yield[cite: 1].
* Wang, H., et al. (2026). Evaluating the spatiotemporal evolution and divergent drivers of agricultural drought in the North China Plain using SSMI[cite: 1].
* Zhang, Y., et al. (2023). Explainable machine learning for the prediction and assessment of complex drought impacts[cite: 1].
* Zhang, L., et al. (2024). A novel fusion-based methodology for drought forecasting[cite: 1].
