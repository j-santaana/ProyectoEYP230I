################################################################################
## EYP2307 / EYP230i Análisis de Regresión - Proyecto final (2026-02)
## Consumo energético de electrodomésticos en una vivienda
## Datos: Appliances Energy Prediction, UCI (archive.ics.uci.edu/dataset/374)
## Integrantes: Sebastián Jiménez, José Santa-Ana, María Paz Ugarte, Antonia Painen
##
## Los resultados quedan guardados en objetos (tablas y listas) para revisarlos
################################################################################

suppressPackageStartupMessages({
  library(nlme)    # gls(): mínimos cuadrados generalizados
  library(car)     # vif(), powerTransform(), ncvTest(), outlierTest() 
  library(lmtest)  # dwtest(): test de Durbin-Watson 
})

ruta_datos <- "../Parte 1 - j-santaana/Base de datos procesada/energydata_limpio.csv"
dir.create("figuras", showWarnings = FALSE)


################################################################################
## 0. DATOS
################################################################################

## 0.1 Lectura y limpieza -------------------------------------------------------
## Base limpia de la Parte 1: fecha en formato temporal

datos <- read.csv(ruta_datos)
datos$date <- as.POSIXct(datos$date, format = "%Y-%m-%d %H:%M:%S", tz = "UTC")
datos <- datos[order(datos$date), ]

## Controles de calidad. Si alguno no se cumple, el script se
## detiene. Resultado: no hay faltantes, duplicados ni huecos en la serie, y no
## fue necesario eliminar registros.
##  - sin datos faltantes ni marcas de tiempo repetidas;
##  - serie regular: un registro cada 10 minutos (600 s), sin huecos;
##  - consumo positivo (mínimo 10 Wh) y humedades dentro de [0, 100] %.
humedades <- as.matrix(datos[grep("^RH_", names(datos))])
stopifnot(!anyNA(datos),
          !anyDuplicated(datos$date),
          all(diff(as.numeric(datos$date)) == 600),
          all(datos$Appliances > 0),
          all(humedades >= 0 & humedades <= 100))

## Decisiones de limpieza:
##  - lights: se excluye. Es otro consumo eléctrico (luminarias), no una
##    condición ambiental, y el 77 % de sus valores son cero.
##  - Visibility: se excluye del modelo. Vale exactamente 40 en el 33 % de los
##    registros (probable valor de relleno de la estación meteorológica).
##  - RH_6: el 12 % de sus lecturas está bajo 10 % de humedad (sensor exterior
##    poco confiable). No entra al modelo (sección 1.1).
##  - Peaks de consumo (10,8 % de los registros sobre Q3 + 1,5 RIC): se
##    mantienen, porque corresponden al uso real de electrodomésticos.
datos$lights <- NULL

## 0.2 Variables derivadas ------------------------------------------------------
## - log_App: respuesta transformada.
## - hora: hora del día (0 a 23).
## - franja: 5 franjas horarias definidas a partir del perfil diario del EDA
##   (Parte 2): madrugada 0-6 h, mañana 7-8 h, día 9-16 h, pico vespertino
##   17-21 h y noche 22-23 h. La madrugada es el nivel base.
ambientales <- setdiff(names(datos), c("date", "Appliances"))   # 24 predictores

datos$log_App <- log(datos$Appliances)
datos$hora    <- as.integer(format(datos$date, "%H"))
datos$franja  <- cut(datos$hora, breaks = c(-1, 6, 8, 16, 21, 23),
                     labels = c("Madrugada", "Mañana", "Día", "PicoVesp", "Noche"))

## 0.3 Partición temporal 80/20 (requisito 5) ----------------------------------
## Con datos en el tiempo, la validación es el tramo más reciente: entrenamiento
## del 11 de enero al 30 de abril (15.788 registros) y validación en mayo
## (3.947 registros). Todo el modelamiento usa solo el entrenamiento.
corte <- floor(0.8 * nrow(datos))
train <- datos[1:corte, ]
test  <- datos[(corte + 1):nrow(datos), ]


################################################################################
## 1. MODELO PRELIMINAR (AVANCE)
## Datos cada 10 minutos, respuesta log(Appliances), ajuste por MCO.
################################################################################

## 1.1 Colinealidad y selección de predictores
## VIF_j = 1 / (1 - R2_j). Umbrales: < 5 aceptable, > 10 severo.
## Con los 24 predictores ambientales, 19 tienen VIF > 5 (máximo T_out = 234):
## las temperaturas interiores forman un bloque (r = 0,88 a 0,94), igual que
## las humedades interiores; T6 es casi igual a T_out (r = 0,97) y Tdewpoint
## es función de T_out y RH_out (VIF = 165, colinealidad múltiple).
vif_todos <- sort(vif(lm(reformulate(ambientales, "log_App"), data = train)),
                  decreasing = TRUE)

## Selección: un representante por bloque colineal.
##  - T1, RH_1: temperatura y humedad de la cocina, donde se usa buena parte de
##    los electrodomésticos; representan los bloques interiores.
##  - T_out, RH_out, Press_mm_hg, Windspeed: estación meteorológica.
## Con este conjunto todos los VIF son <= 2,5. Se descartó la eliminación
## iterativa automática porque elimina primero a T_out (la medición de la
## estación) y conserva Tdewpoint, que es una variable derivada.
PRED <- c("T1", "RH_1", "T_out", "RH_out", "Press_mm_hg", "Windspeed")
vif_seleccion <- sort(vif(lm(reformulate(PRED, "log_App"), data = train)),
                      decreasing = TRUE)

## 1.2 Modelos competidores y selección
## Tres modelos anidados, que difieren solo en cómo entra la hora:
##   m0       : sin hora
##   m_prelim : hora agrupada en 5 franjas (4 indicadoras)  <- modelo preliminar
##   m_hora10 : hora como factor de 24 niveles (23 indicadoras)
f_base   <- reformulate(PRED, "log_App")
f_franja <- update(f_base, . ~ . + franja)
f_hora   <- update(f_base, . ~ . + factor(hora))

m0       <- lm(f_base,   data = train)
m_prelim <- lm(f_franja, data = train)
m_hora10 <- lm(f_hora,   data = train)

modelos_avance <- list("Sin hora" = m0, "5 franjas" = m_prelim, "24 horas" = m_hora10)
comparacion_avance <- data.frame(
  modelo = names(modelos_avance),
  p      = sapply(modelos_avance, function(m) length(coef(m))),
  R2_aj  = sapply(modelos_avance, function(m) summary(m)$adj.r.squared),
  sigma  = sapply(modelos_avance, sigma),
  AIC    = sapply(modelos_avance, AIC),
  BIC    = sapply(modelos_avance, BIC),
  row.names = NULL)

## Pruebas F de modelos anidados:
##  - ¿Aporta la hora?        F = 1.010,6 (4 gl), p < 0,001: R2_aj de 0,09 a 0,28.
##  - ¿Bastan las 5 franjas?  F = 26,4 (19 gl), p < 0,001, y AIC/BIC prefieren las
##    24 horas, pero la ganancia es pequeña: las franjas logran el 89 % de la
##    reducción de la RSS con 4 parámetros en vez de 23.
pruebas_F_avance <- list(aporta_hora    = anova(m0, m_prelim),
                         franjas_vs_24h = anova(m_prelim, m_hora10))

## Proporción de la reducción de la RSS (respecto del modelo sin hora) que
## logran las franjas frente a las 24 horas.
rss <- sapply(modelos_avance, deviance)
prop_rss_franjas <- unname((rss["Sin hora"] - rss["5 franjas"]) /
                           (rss["Sin hora"] - rss["24 horas"]))

## Decisión del avance: 5 franjas, por parsimonia e interpretabilidad. Además,
## las pruebas F y el BIC suponen errores independientes y el diagnóstico
## muestra autocorrelación fuerte: la ventaja de las 24 horas
## podía estar sobreestimada. Esta decisión se revisa en la sección 2.

## Coeficientes del modelo preliminar. Con respuesta en log, cada coeficiente
## se interpreta como cambio porcentual: 100 (exp(beta) - 1).
coef_avance <- data.frame(summary(m_prelim)$coefficients,
                          efecto_pct = 100 * (exp(coef(m_prelim)) - 1),
                          check.names = FALSE)

## 1.3 Evaluación de la transformación: Box-Cox
## Regla del logaritmo: el consumo es positivo y va de 10 a 1.080 Wh (dos
## órdenes de magnitud). Box-Cox sobre el modelo preliminar con la respuesta en
## escala original estima lambda = -0,52 (IC 95 %: -0,53 a -0,51). El log mejora
## mucho respecto de no transformar (lambda = 1), pero no corrige toda la cola
## derecha. Se mantiene el log por su interpretación porcentual.
boxcox_avance <- summary(powerTransform(update(m_prelim, Appliances ~ .)))

## 1.4 Diagnóstico del modelo preliminar
n_10 <- nobs(m_prelim)
p_10 <- length(coef(m_prelim))

## Función media: test de Tukey (se agrega el cuadrado de los ajustados y su
## estadístico se compara con la normal estándar). Resultado: t = 6,7, pero la
## curva suavizada de los residuos es casi plana; con n tan grande se atribuye
## a la cola de peaks y a la discretización del consumo (múltiplos de 10 Wh).
train$ajustado2 <- fitted(m_prelim)^2
t_tukey <- summary(update(m_prelim, . ~ . + ajustado2))$coefficients["ajustado2", "t value"]
train$ajustado2 <- NULL

## Varianza constante: score test con Z = indicadoras de hora.
## Resultado: S = 2.895 (23 gl), p < 0,001. La DE de los residuos va de 0,25 en
## la madrugada a 0,80 a media mañana.
score_hora <- ncvTest(m_prelim, ~ factor(hora))
de_residuos_hora <- tapply(residuals(m_prelim), train$hora, sd)

## Leverage, atípicos e influencia.
##  - Leverage: h_ii > 2p'/n. Máximo h = 0,005: sin puntos de alto leverage.
##  - Atípicos: residuo estudentizado con corrección de Bonferroni. Dos casos,
##    consecutivos del domingo 24 de enero (8:30 y 8:50; 850 y 800 Wh): un
##    episodio real de alto consumo, por lo que se mantienen.
##  - Influencia: distancia de Cook. Máximo D = 0,004, muy lejos de 1.
lev  <- hatvalues(m_prelim)
cook <- cooks.distance(m_prelim)
atipicos_bonf <- outlierTest(m_prelim)

## Sensibilidad: sin los 10 casos con mayor distancia de Cook, ningún
## coeficiente cambia más de 0,9 errores estándar.
top10_cook <- order(cook, decreasing = TRUE)[1:10]
m_sin_top10 <- update(m_prelim, data = train[-top10_cook, ])
cambio_coef_EE <- (coef(m_sin_top10) - coef(m_prelim)) / sqrt(diag(vcov(m_prelim)))

## Independencia: Durbin-Watson y Ljung-Box (144 retardos = 1 día).
## Resultado: DW = 0,48 y rho1 = 0,76: autocorrelación positiva fuerte. Los
## errores estándar de MCO quedan subestimados y las pruebas F son optimistas.
## Este es el problema que se debe resolverel modelo final.
e_prelim <- residuals(m_prelim)
dw_avance <- dwtest(m_prelim)
lb_avance <- Box.test(e_prelim, lag = 144, type = "Ljung-Box")

diagnostico_avance <- list(
  tukey_t        = t_tukey,
  tukey_p        = 2 * pnorm(-abs(t_tukey)),
  score_test     = score_hora,
  lev_max        = max(lev),
  lev_umbral     = 2 * p_10 / n_10,
  lev_sobre      = sum(lev > 2 * p_10 / n_10),
  atipicos       = atipicos_bonf,
  cook_max       = max(cook),
  cambio_coef_EE = cambio_coef_EE,
  durbin_watson  = dw_avance,
  rho1           = cor(e_prelim[-1], e_prelim[-n_10]),
  ljung_box      = lb_avance)


